"""Assign NMRexp 13C peaks to carbon environments using the SGNN 2022
predictions of round 0 (data/nmr13c/nmrexp/c13_preds.csv). Hungarian assignment
per record; NO gating applied here — every candidate record gets its resid
and margin recorded so gate sweeps are free afterwards.

Metrics per record:
  resid  = max |pred - obs| over the chosen assignment
  margin = min over envs of (best alternative peak cost - chosen cost)
           (local-swap margin; >0 means every env prefers its own peak)

Output: data/nmr13c/nmrexp/c13_assignments.csv  (one row per assigned env)
Prints a gate-yield sweep.

Usage: python training/nmrexp_assign_13c.py [--sweep-only]
       (the paper pipeline calls it through r0_assign_gate.py assign)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RECS = ROOT / "data/nmr13c/nmrexp/c13_records.csv"
PREDS = ROOT / "data/nmr13c/nmrexp/c13_preds.csv"
OUT = ROOT / "data/nmr13c/nmrexp/c13_assignments.csv"
SHIFT_LO, SHIFT_HI = -50.0, 300.0


def _assign_block(jobs):
    """jobs: list of (cansmi, {rank: pred}, [(rec_idx, peaks), ...]).
    Returns list of rows."""
    from scipy.optimize import linear_sum_assignment
    rows = []
    for cansmi, preds, recs in jobs:
        ranks = sorted(preds)
        pv = np.array([preds[r] for r in ranks])
        k = len(ranks)
        for rec_idx, peaks in recs:
            obs = np.array(peaks)
            if len(obs) != k:
                continue
            C = np.abs(pv[:, None] - obs[None, :])
            ri, ci = linear_sum_assignment(C)
            resid = float(C[ri, ci].max())
            # local-swap margin per env
            margins = []
            for i, j in zip(ri, ci):
                alt = np.delete(C[i], j).min() if k > 1 else np.inf
                margins.append(float(alt - C[i, j]))
            margin = min(margins)
            for i, j in zip(ri, ci):
                rows.append((rec_idx, cansmi, ranks[i], float(obs[j]),
                             float(pv[i]), resid, margin,
                             float(margins[list(ri).index(i)])))
    return rows


def main():
    t0 = time.time()
    sweep_only = "--sweep-only" in sys.argv
    if sweep_only and OUT.exists():
        a = pd.read_csv(OUT)
    else:
        preds = pd.read_csv(PREDS)
        lut = {s: dict(zip(g["rank"], g["pred_ppm"]))
               for s, g in preds.groupby("cansmi")}
        print(f"preds: {preds['cansmi'].nunique()} mols "
              f"[{time.time() - t0:.0f}s]")

        recs = pd.read_csv(RECS, usecols=["cansmi", "n_peaks", "n_c_envs",
                                          "shifts", "solvent", "freq_mhz",
                                          "doi"])
        recs = recs[recs["n_peaks"] == recs["n_c_envs"]]
        recs["peak_list"] = recs["shifts"].map(
            lambda s: [float(x) for x in s.split(";")])
        ok = recs["peak_list"].map(
            lambda ps: all(SHIFT_LO <= p <= SHIFT_HI for p in ps))
        recs = recs[ok]
        recs = recs[recs["cansmi"].isin(lut.keys())]
        recs = recs.reset_index()  # rec_idx = original row id
        print(f"candidate records: {len(recs)} [{time.time() - t0:.0f}s]")

        jobs = []
        for cansmi, g in recs.groupby("cansmi"):
            jobs.append((cansmi, lut[cansmi],
                         list(zip(g["index"], g["peak_list"]))))
        print(f"jobs: {len(jobs)} molecules [{time.time() - t0:.0f}s]",
              flush=True)

        all_rows = []
        blocks = [jobs[i:i + 2000] for i in range(0, len(jobs), 2000)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            for bi, rows in enumerate(pool.map(_assign_block, blocks)):
                all_rows.extend(rows)
                if bi % 40 == 0:
                    print(f"  ... block {bi}/{len(blocks)} "
                          f"[{time.time() - t0:.0f}s]", file=sys.stderr,
                          flush=True)
        a = pd.DataFrame(all_rows, columns=["rec_idx", "cansmi", "rank",
                                            "shift", "pred", "resid",
                                            "margin", "pair_margin"])
        meta = recs[["index", "solvent", "freq_mhz", "doi"]].rename(
            columns={"index": "rec_idx"})
        a = a.merge(meta, on="rec_idx", how="left")
        a.to_csv(OUT, index=False)
        print(f"wrote {len(a)} env assignments -> {OUT.name} "
              f"[{time.time() - t0:.0f}s]")

    # --- gate-yield sweep ----------------------------------------------------
    n_rec = a["rec_idx"].nunique()
    print(f"total assigned candidate records: {n_rec}, env rows: {len(a)}")

    print("\n--- per-RECORD gates (worst-pair resid + min margin) ---")
    rec = a.groupby("rec_idx").agg(resid=("resid", "first"),
                                   margin=("margin", "first"))
    for resid_gate in (2.0, 3.0, 5.0):
        line = []
        for margin_gate in (0.5, 1.0, 2.0):
            keep_rec = rec[(rec["resid"] <= resid_gate)
                           & (rec["margin"] >= margin_gate)].index
            envs = int(a["rec_idx"].isin(keep_rec).sum())
            line.append(f"m{margin_gate}: {envs / 1e6:.2f}M "
                        f"({len(keep_rec) / n_rec * 100:.0f}% rec)")
        print(f"  resid<={resid_gate:3.1f}: " + " | ".join(line))

    print("\n--- per-PAIR gates (|shift-pred| + pair swap margin) ---")
    dev = (a["shift"] - a["pred"]).abs()
    for dev_gate in (1.0, 1.5, 2.0, 3.0):
        line = []
        for pm_gate in (0.3, 0.5, 1.0):
            keep = a[(dev <= dev_gate) & (a["pair_margin"] >= pm_gate)]
            line.append(f"pm{pm_gate}: {len(keep) / 1e6:.2f}M envs on "
                        f"{keep['cansmi'].nunique() / 1e3:.0f}k mols")
        print(f"  dev<={dev_gate:3.1f} ppm: " + " | ".join(line))

    # replicate consistency at the paper's per-pair gate
    keep = a[(dev <= 2.0) & (a["pair_margin"] >= 0.5)]
    agg = keep.groupby(["cansmi", "rank"])["shift"].agg(["size", "median"])
    rep = agg[agg["size"] >= 2]
    spreads = keep.groupby(["cansmi", "rank"])["shift"].agg(
        lambda s: s.max() - s.min())
    print(f"\npaper per-pair gate (dev<=2.0, pm>=0.5): {len(keep)} env rows, "
          f"{len(agg)} unique envs, {keep['cansmi'].nunique()} molecules")
    if len(rep):
        sp = spreads[agg["size"] >= 2]
        print(f"replicate envs: {len(rep)}, median spread "
              f"{sp.median():.3f} ppm, p99 {sp.quantile(.99):.2f}")
    d = (keep["shift"] - keep["pred"]).abs()
    print(f"SGNN 2022 residual distribution (kept): median {d.median():.3f}, "
          f"mean {d.mean():.3f}, p90 {d.quantile(.9):.3f} ppm")


if __name__ == "__main__":
    main()
