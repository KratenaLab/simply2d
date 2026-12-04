"""Re-assign the NMRexp 13C peak lists with a trained model (SI S4.5, rounds 1 and 2).

assign_record() is the per-record assignment used by r1_reassign.py (the paper chain) and by
curation/detectors/misfit_residuals.py. main() runs the same assignment with PAGTN checkpoints loaded through
eval_setlevel_c13.load_models; the GraphGPS models of the paper are re-assigned with r1_reassign.py.

No gate is applied here: deviations and margins are recorded, the gate (build_c13_dataset.py) filters afterwards.

ALL THREE RECORD KINDS. scipy's `linear_sum_assignment` on a RECTANGULAR cost matrix
assigns min(n_env, n_peaks) pairs and leaves the surplus side unmatched,
which IS CSP5's zero-cost dummy convention -- the same rule
`nonsquare_match.py` implements for the training loss, so the assignment and
the loss agree about what a non-square record means.

Per-row metrics, all recorded and none filtered on:
  resid   |pred - obs| for THIS pair
  rec_resid   max |pred - obs| over the record's chosen assignment
  margin  best alternative peak cost - chosen cost, for this environment
          (>0 means the environment prefers its own peak)
  kind    0 square, 1 degenerate, 2 extra-peak

Usage:
  python training/reassign_with_model.py --ckpt <PAGTN checkpoint.pt> --records <records.csv> --out <assign.csv>
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
NMX = ROOT / "data/nmr13c/nmrexp"
SHIFT_LO, SHIFT_HI = -50.0, 300.0


def assign_record(pv, ranks, obs):
    """Rectangular Hungarian. Returns [(rank, shift, pred, resid, margin)]."""
    from scipy.optimize import linear_sum_assignment
    C = np.abs(pv[:, None] - obs[None, :])
    ri, ci = linear_sum_assignment(C)
    out = []
    for i, j in zip(ri, ci):
        row = C[i]
        if len(row) > 1:
            alt = np.partition(row, 1)[:2]
            best_other = alt[1] if row[j] == alt[0] else alt[0]
            margin = float(best_other - row[j])
        else:
            margin = float("inf")
        out.append((ranks[i], float(obs[j]), float(pv[i]),
                    float(C[i, j]), margin))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append",
                    default=None,
                    help="checkpoint(s); several = ensemble averaged")
    ap.add_argument("--records", type=Path,
                    default=NMX / "c13_records_curated.csv")
    ap.add_argument("--out", type=Path,
                    default=NMX / "c13_assignments_setmodel.csv")
    ap.add_argument("--chunk", type=int, default=40000,
                    help="molecules predicted per chunk; keeps the "
                         "prediction dict off the heap at 1.2M scale")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--device", default="auto",
                    choices=("auto", "cpu", "cuda"),
                    help="force cpu (e.g. while a training job owns the "
                         "GPU). CUDA_VISIBLE_DEVICES='' does NOT do this: "
                         "torch keeps is_available()==True while "
                         "device_count()==0, so the checkpoint load still "
                         "picks cuda and dies deserialising")
    ap.add_argument("--limit-records", type=int, default=0,
                    help="smoke runs: keep only the first N records")
    a = ap.parse_args()
    if not a.ckpt:
        a.ckpt = ["nmr13c/c13_set_s1.pt"]
    t0 = time.time()

    import torch
    from concurrent.futures import ProcessPoolExecutor
    from eval_setlevel_c13 import load_models, predict_molecules
    device = a.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available()
                  and torch.cuda.device_count() > 0 else "cpu")
    print(f"device: {device}", flush=True)

    recs = pd.read_csv(a.records)
    recs = recs.reset_index().rename(columns={"index": "rec_idx"})
    if a.limit_records:
        recs = recs.head(a.limit_records)
    print(f"records: {len(recs):,} over {recs['cansmi'].nunique():,} "
          f"molecules  ({time.time()-t0:.0f}s)", flush=True)

    peaks_of = {}
    for r in recs.itertuples(index=False):
        try:
            pk = np.array(sorted(float(x) for x in str(r.shifts).split(";")
                                 if x != ""), dtype=np.float64)
        except ValueError:
            continue
        pk = pk[(pk >= SHIFT_LO) & (pk <= SHIFT_HI)]
        if pk.size:
            peaks_of[r.rec_idx] = pk
    print(f"peak lists parsed: {len(peaks_of):,}  "
          f"({time.time()-t0:.0f}s)", flush=True)

    by_mol = {}
    for r in recs.itertuples(index=False):
        if r.rec_idx in peaks_of:
            by_mol.setdefault(r.cansmi, []).append(r.rec_idx)
    meta = recs.set_index("rec_idx")[["solvent", "freq_mhz", "doi"]]

    models, stats = load_models(a.ckpt, device)
    mols = sorted(by_mol)
    first, n_rows, n_fail = True, 0, 0
    counts = {0: 0, 1: 0, 2: 0}
    if a.out.exists():
        a.out.unlink()

    with ProcessPoolExecutor(a.procs) as pool:
        for c0 in range(0, len(mols), a.chunk):
            block = mols[c0:c0 + a.chunk]
            pred, nf = predict_molecules(block, models, stats, device)
            n_fail += nf
            jobs = []
            for smi in block:
                pm = pred.get(smi)
                if not pm:
                    continue
                ranks = sorted(pm)
                pv = np.array([pm[r] for r in ranks], dtype=np.float64)
                for ri in by_mol[smi]:
                    obs = peaks_of[ri]
                    k = 0 if len(pv) == len(obs) else (
                        1 if len(pv) > len(obs) else 2)
                    counts[k] += 1
                    jobs.append((ri, smi, ranks, pv, obs, k))
            rows = []
            for (ri, smi, ranks, pv, obs, k), res in zip(
                    jobs, pool.map(_run, jobs, chunksize=256)):
                rr = max((x[3] for x in res), default=0.0)
                for rank, shift, p, resid, margin in res:
                    rows.append((ri, smi, rank, shift, p, resid, rr,
                                 margin, k))
            df = pd.DataFrame(rows, columns=[
                "rec_idx", "cansmi", "rank", "shift", "pred", "resid",
                "rec_resid", "margin", "kind"])
            df = df.join(meta, on="rec_idx")
            df.to_csv(a.out, mode="w" if first else "a",
                      header=first, index=False)
            first = False
            n_rows += len(df)
            done = min(c0 + a.chunk, len(mols))
            rate = done / max(time.time() - t0, 1e-9)
            print(f"  {done:,}/{len(mols):,} molecules  {n_rows:,} pairs  "
                  f"~{(len(mols)-done)/max(rate,1e-9)/60:.1f} min left",
                  flush=True)

    print(f"\nwrote {a.out.name}: {n_rows:,} assigned pairs "
          f"({n_fail} featurize failures)")
    tot = sum(counts.values())
    for k, nm in ((0, "square"), (1, "degenerate"), (2, "extra-peak")):
        print(f"  kind {k} {nm:11s}: {counts[k]:,} records "
              f"({counts[k]/max(tot,1)*100:.1f}%)")
    print(f"[{(time.time()-t0)/60:.1f} min]")


def _run(job):
    ri, smi, ranks, pv, obs, k = job
    return assign_record(pv, ranks, obs)


if __name__ == "__main__":
    main()
