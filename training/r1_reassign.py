"""Relabelling (SI S4.5): a trained model re-assigns every record of the corpus.

Predictions run on the store the model was trained on (same features, encodings and collate); each record is assigned
with the prediction in its own reported solvent. Label space: the store's canonical ranks (symmetry-equivalent carbons
averaged). Assignment: reassign_with_model.assign_record (rectangular Hungarian, all record kinds). No gate is applied
here; the gate (r0_assign_gate.py gate, after renaming `margin` to `pair_margin`) follows in run_chain.sh.

  python r1_reassign.py --store <store> --ckpt <model.pt> --records <training corpus.csv> --out <assign.csv>
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(HERE))
from reassign_with_model import assign_record  # noqa: E402
from solvents import ID, normalize  # noqa: E402

SHIFT_LO, SHIFT_HI = -50.0, 300.0


def _ranks(smi):
    from build_store import _rdkit
    r = _rdkit(smi)
    return None if r is None else (r[0], r[1])


def _run(job):
    ri, smi, ranks, pv, obs, k = job
    return assign_record(pv, ranks, obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N records")
    a = ap.parse_args()
    t0 = time.time()

    def say(s):
        print(f"{s}  [{time.time()-t0:.0f}s]", flush=True)

    import torch
    from graphgps_het import GraphGPS, collate, load_pe
    from train_c13 import Store
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    dims = dict(ck["dims"])
    use_solv = bool(dims.pop("solvent", False))
    dims.pop("dist3d", None), dims.pop("topicity", None)
    assert use_solv, "the paper models take solvent"
    model = GraphGPS(**dims, solvent=True).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    # a checkpoint with a sigma head (hetero; e.g. the post-hoc uncertainty head of the sigma-margin control, SI S5)
    # also writes each environment's sigma (ppm, column `sigma`); the paper models have none
    hetero = bool(dims.get("hetero", False))
    say(f"{a.ckpt.name}: {ck['dims']}, epoch {ck.get('epoch')}, "
        f"best val {ck.get('best_val_mae', float('nan')):.4f}")

    smiles = (a.store / "smiles.txt").read_text(encoding="ascii").split("\n")
    gid_of = {s: i for i, s in enumerate(smiles)}

    recs = pd.read_csv(a.records).reset_index().rename(columns={"index": "rec_idx"})
    if a.limit:
        recs = recs.head(a.limit)
    peaks_of, sid_of, n_bad, n_nograph = {}, {}, 0, 0
    for r in recs.itertuples(index=False):
        try:
            pk = np.array(sorted(float(x) for x in str(r.shifts).split(";") if x != ""))
        except ValueError:
            n_bad += 1
            continue
        pk = pk[(pk >= SHIFT_LO) & (pk <= SHIFT_HI)]
        if not pk.size:
            n_bad += 1
            continue
        if r.cansmi not in gid_of:
            n_nograph += 1
            continue
        peaks_of[r.rec_idx] = pk
        sid_of[r.rec_idx] = ID[normalize(r.solvent if isinstance(r.solvent, str) else None)]
    say(f"records {len(recs):,}: assignable {len(peaks_of):,}, unparseable/empty {n_bad:,}, "
        f"molecule not in the store {n_nograph:,}")

    rec_mol = recs.set_index("rec_idx")["cansmi"]
    pairs = sorted({(gid_of[rec_mol[ri]], sid_of[ri]) for ri in peaks_of})
    gids_needed = sorted({g for g, _ in pairs})
    say(f"(graph, solvent) predictions to make: {len(pairs):,} over {len(gids_needed):,} graphs")

    with ProcessPoolExecutor(a.procs) as pool:
        rk = dict(zip(gids_needed, pool.map(_ranks, [smiles[g] for g in gids_needed],
                                            chunksize=500)))
    say("label ranks computed")

    st = Store(dev, str(a.store), "split.npy")
    pe = load_pe(str(a.store))
    # collate needs UNIQUE, SORTED gids (it remaps edges by searchsorted), so a
    # molecule reported in two solvents goes into two layers. Within a layer,
    # size-sorted chunks keep padding low; each chunk is then gid-sorted.
    layers, seen = [], {}
    for gg, s in pairs:
        k = seen.get(gg, 0)
        seen[gg] = k + 1
        if k == len(layers):
            layers.append([])
        layers[k].append((gg, s))
    chunks = []
    for lay in layers:
        lay.sort(key=lambda p: -int(st.n_nodes[p[0]]))
        chunks += [sorted(lay[i:i + a.batch]) for i in range(0, len(lay), a.batch)]
    say(f"solvent layers: {[len(x) for x in layers]}")
    pred = {}
    n_fail = 0
    with torch.no_grad():
        for ci, chunk in enumerate(chunks):
            i = ci * a.batch
            g = np.array([p[0] for p in chunk])
            b = collate(st, pe, g, dev)
            solv = torch.as_tensor([p[1] for p in chunk], dtype=torch.long, device=dev)
            p = model(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"],
                      b["batch"], b["spd_idx"], b["pad_mask"], b["B"], b["N"], solvent=solv,
                      return_sigma=hetero)
            if hetero:
                p, ls = p
                sg = (torch.exp(ls.float().clamp(-6.0, 4.0)) * ck["y_std"]).cpu().numpy()
            p = (p.float() * ck["y_std"] + ck["y_mean"]).cpu().numpy()
            off = 0
            for (gg, s) in chunk:
                n = int(st.n_nodes[gg])
                v = p[off:off + n]
                w = sg[off:off + n] if hetero else None
                off += n
                r = rk.get(gg)
                if r is None or len(r[0]) != n:
                    n_fail += 1
                    continue
                ranks, is_c = r
                ur = np.unique(ranks[is_c])
                sv = (dict(zip(ur.tolist(), (float(w[(ranks == x) & is_c].mean()) for x in ur)))
                      if hetero else None)
                pred[(gg, s)] = (ur, np.array([v[(ranks == x) & is_c].mean() for x in ur]), sv)
            if ci % 500 == 0:
                say(f"  predicted chunk {ci:,}/{len(chunks):,}")
    say(f"predicted {len(pred):,} (graph, solvent) pairs; rank/node mismatch {n_fail}")

    jobs, counts = [], {0: 0, 1: 0, 2: 0}
    for ri, obs in peaks_of.items():
        smi = rec_mol[ri]
        q = pred.get((gid_of[smi], sid_of[ri]))
        if q is None:
            continue
        ranks, pv, _ = q
        k = 0 if len(pv) == len(obs) else (1 if len(pv) > len(obs) else 2)
        counts[k] += 1
        jobs.append((ri, smi, ranks.tolist(), pv, obs, k))

    rows = []
    with ProcessPoolExecutor(a.procs) as pool:
        for (ri, smi, ranks, pv, obs, k), res in zip(jobs, pool.map(_run, jobs, chunksize=256)):
            rr = max((x[3] for x in res), default=0.0)
            sv = pred[(gid_of[smi], sid_of[ri])][2] if hetero else None
            for rank, shift, pp, resid, margin in res:
                rows.append((ri, smi, int(rank), shift, pp, resid, rr, margin, k)
                            + ((sv.get(int(rank), float("nan")),) if hetero else ()))
    meta = recs.set_index("rec_idx")[["solvent", "freq_mhz", "doi"]]
    df = pd.DataFrame(rows, columns=["rec_idx", "cansmi", "rank", "shift", "pred", "resid",
                                     "rec_resid", "margin", "kind"] + (["sigma"] if hetero else [])
                      ).join(meta, on="rec_idx")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    tot = sum(counts.values())
    say(f"wrote {a.out.name}: {len(df):,} assigned pairs over {tot:,} records")
    for k, nm in ((0, "square"), (1, "degenerate"), (2, "extra-peak")):
        m = df["kind"] == k
        print(f"  kind {k} {nm:11s}: {counts[k]:,} records ({counts[k]/max(tot,1)*100:.1f}%), "
              f"median |dev| {df.loc[m, 'resid'].median():.3f}")
    print(f"  pairs within the gate's dev<=2.0 ppm limit: {float((df['resid'] <= 2.0).mean())*100:.1f}%")


if __name__ == "__main__":
    main()
