"""Labels without the confidence gate (SI S5.2, ablation arm "no gate"): every assigned environment is kept.

The round-0 assignment (r0_assign_gate.py assign) is collapsed per molecule and environment to the median shift; the
only filter is model-free: an environment whose replicate records disagree by more than --max-spread ppm is dropped
(--max-spread 0 disables it). No residual filter is applied.

  python collapse_ungated.py --assign <c13_assignments_r0 with a kind column> --out <labels.csv> [--max-spread 5]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", type=Path,
                    required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-spread", type=float, default=5.0,
                    help="drop an environment whose replicate values span "
                         "more than this; 0 disables. MODEL-FREE: it "
                         "compares measurements to each other, never to a "
                         "prediction")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    cols = ["cansmi", "rank", "shift", "resid", "kind"]
    df = pd.read_csv(a.assign, usecols=cols)
    print(f"assigned pairs: {len(df):,} over {df['cansmi'].nunique():,} "
          f"molecules  ({time.time()-t0:.0f}s)", flush=True)
    for k, nm in ((0, "square"), (1, "degenerate"), (2, "extra-peak")):
        m = df["kind"] == k
        print(f"  kind {k} {nm:11s}: {int(m.sum()):>10,} pairs  "
              f"median |dev| {df.loc[m, 'resid'].median():.3f}")
    print(f"  within the gate's dev<=2.0 ppm limit: "
          f"{float((df['resid'] <= 2.0).mean())*100:.1f}%")

    # named aggregations only: a lambda would run once per group (~12M groups)
    g = df.groupby(["cansmi", "rank"], sort=False)["shift"]
    env = g.agg(delta_ppm="median", n="size", hi="max", lo="min").reset_index()
    env["spread"] = env["hi"] - env["lo"]
    env.drop(columns=["hi", "lo"], inplace=True)
    print(f"\nenvironments after collapsing repeats: {len(env):,}",
          flush=True)
    rep = env[env["n"] > 1]
    print(f"  replicated environments: {len(rep):,} "
          f"({len(rep)/max(len(env),1)*100:.1f}%), median spread "
          f"{rep['spread'].median():.3f} ppm, p99 "
          f"{rep['spread'].quantile(.99):.2f}")
    print("\n  replicate-spread distribution (the ONLY filter available "
          "that consults no model):")
    for thr in (1.0, 2.0, 5.0, 10.0, 20.0):
        n = int((rep["spread"] > thr).sum())
        print(f"    spread > {thr:5.1f} ppm: {n:>8,} environments "
              f"({n/max(len(env),1)*100:.3f}% of all)")

    if a.report_only:
        return

    keep = env if a.max_spread <= 0 else env[env["spread"] <= a.max_spread]
    n_drop = len(env) - len(keep)
    out = keep.rename(columns={"cansmi": "smiles",
                               "rank": "canonical_rank"})
    out = out[["smiles", "canonical_rank", "delta_ppm", "n", "spread"]]
    out.to_csv(a.out, index=False)
    print(f"\ndropped {n_drop:,} contradictory environments "
          f"(spread > {a.max_spread} ppm)")
    print(f"wrote {a.out.name}: {len(out):,} environments over "
          f"{out['smiles'].nunique():,} molecules  "
          f"[{(time.time()-t0)/60:.1f} min]")

    rpt = a.out.with_name(a.out.stem + "_report.txt")
    rpt.write_text(
        f"ungated labels: {len(out):,} environments / "
        f"{out['smiles'].nunique():,} molecules\n"
        f"no confidence gate applied\n"
        f"contradictory environments dropped: {n_drop:,} "
        f"(replicate spread > {a.max_spread} ppm)\n"
        f"pairs within the gate's dev<=2.0 ppm limit: "
        f"{float((df['resid'] <= 2.0).mean())*100:.1f}%\n")


if __name__ == "__main__":
    main()
