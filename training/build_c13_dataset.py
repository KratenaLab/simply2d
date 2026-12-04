"""Gate the ungated 13C assignments of round 0 (SGNN 2022) and emit the labels (SI S4.5).

Input:  data/nmr13c/nmrexp/c13_assignments.csv   (one row per assigned carbon
        environment, NO gates applied — see nmrexp_assign_13c.py)
Output: data/nmr13c/c13_dataset_v1.csv           (one row per environment)
        data/nmr13c/c13_gate_report.txt          (the numbers this run measured)
(r0_assign_gate.py gate points both at its --dir.)

THE GATE IS PER PAIR, NOT PER RECORD. Per-record gating (worst pair in the
spectrum) keeps 1-4% of records for 13C because a ~14-environment spectrum
nearly always has one environment the assigner misses. Per-pair gating keeps the
environments the assigner got right and discards the rest of the same spectrum.

  dev  = |observed - assigner prediction|   (this pair)
  pm   = pair_margin, the local-swap margin for this pair: how much worse the
         next-best peak would be. <=0 means another peak fits this environment
         at least as well, i.e. the assignment is ambiguous.

The paper gate is dev<=2.0 ppm, pm>=0.5 ppm (eq S10). Both are recorded per row
in the input so a different gate costs one re-run, not a re-assignment.

Repeats of the same environment collapse to the MEDIAN (one wild value drags a
mean and then makes its own siblings look like the outliers), and an
environment whose repeats disagree by more than --spread-drop is discarded
outright: the corpus cannot say which of two contradictory values is right.

Usage: python training/build_c13_dataset.py [--dev 2.0] [--pm 0.5]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/nmr13c/nmrexp/c13_assignments.csv"
OUTDIR = ROOT / "data/nmr13c"
COLS = ["cansmi", "rank", "shift", "pred", "pair_margin", "solvent", "doi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=float, default=2.0,
                    help="max |observed - prediction| per pair, ppm")
    ap.add_argument("--pm", type=float, default=0.5,
                    help="min local-swap margin per pair, ppm")
    ap.add_argument("--spread-drop", type=float, default=5.0,
                    help="drop replicate envs whose values span more than this")
    ap.add_argument("--sweep", action="store_true",
                    help="print the gate sensitivity table and exit")
    a = ap.parse_args()
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print(f"reading {SRC.name} ...", flush=True)
    tbl = pacsv.read_csv(
        SRC,
        convert_options=pacsv.ConvertOptions(include_columns=COLS),
        read_options=pacsv.ReadOptions(block_size=1 << 26),
    )
    n_all = tbl.num_rows
    print(f"  {n_all:,} ungated pair rows  ({time.time() - t0:.0f}s)",
          flush=True)

    dev = pc.abs(pc.subtract(tbl["shift"], tbl["pred"]))
    tbl = tbl.append_column("dev", dev)

    if a.sweep:
        print("\ngate sensitivity (pair rows kept / % of ungated):")
        for d in (1.0, 1.5, 2.0, 3.0, 5.0):
            cells = []
            for m in (0.0, 0.5, 1.0):
                k = pc.sum(pc.and_(pc.less_equal(tbl["dev"], d),
                                   pc.greater_equal(tbl["pair_margin"], m)))
                k = k.as_py() or 0
                cells.append(f"pm>={m}: {k:>10,} ({100.0 * k / n_all:4.1f}%)")
            print(f"  dev<={d:<4}  " + "   ".join(cells))
        return

    keep = pc.and_(pc.less_equal(tbl["dev"], a.dev),
                   pc.greater_equal(tbl["pair_margin"], a.pm))
    tbl = tbl.filter(keep)
    print(f"gated (dev<={a.dev}, pm>={a.pm}): {tbl.num_rows:,} pair rows "
          f"({100.0 * tbl.num_rows / n_all:.1f}%)", flush=True)

    df = tbl.to_pandas(types_mapper=None)
    del tbl
    print(f"  in pandas ({time.time() - t0:.0f}s)", flush=True)

    # --- collapse repeats of the same environment ---------------------------
    g = df.groupby(["cansmi", "rank"], sort=False)
    agg = g.agg(n=("shift", "size"),
                delta_ppm=("shift", "median"),
                lo=("shift", "min"),
                hi=("shift", "max"),
                resid=("dev", "median")).reset_index()
    agg["spread"] = agg["hi"] - agg["lo"]
    # first solvent / doi per env is enough provenance for a training row
    first = g.agg(subset=("solvent", "first"), doi=("doi", "first")).reset_index()
    agg = agg.merge(first, on=["cansmi", "rank"], how="left")
    n0 = len(agg)
    rep = agg[agg["n"] >= 2]
    print(f"environments: {n0:,}  (replicated: {len(rep):,}, "
          f"median spread {rep['spread'].median():.3f} ppm, "
          f"p99 {rep['spread'].quantile(0.99):.2f})", flush=True)

    wild = agg[(agg["n"] >= 2) & (agg["spread"] > a.spread_drop)]
    agg = agg.drop(wild.index)
    print(f"dropped {len(wild):,} contradictory envs "
          f"(spread > {a.spread_drop} ppm) -> {len(agg):,} envs", flush=True)

    out = pd.DataFrame({
        "source": "exp_nmrexp_13c",
        "smiles": agg["cansmi"],
        "canonical_rank": agg["rank"].astype(np.int32),
        "delta_ppm": agg["delta_ppm"].round(3),
        "subset": agg["subset"],
        "mol_id": agg["doi"],
        "n": agg["n"].astype(np.int32),
    })
    out = out.sort_values(["smiles", "canonical_rank"], kind="stable")
    dst = OUTDIR / "c13_dataset_v1.csv"
    out.to_csv(dst, index=False)

    n_mol = out["smiles"].nunique()
    envs_per_mol = len(out) / n_mol
    lines = [
        f"c13_dataset_v1  built {time.strftime('%Y-%m-%d %H:%M')}",
        f"gate: dev<={a.dev} ppm, pair_margin>={a.pm} ppm, "
        f"replicate spread drop >{a.spread_drop} ppm",
        f"ungated pair rows: {n_all:,}",
        f"gated pair rows:   {len(df):,} ({100.0 * len(df) / n_all:.1f}%)",
        f"environments:      {len(out):,}",
        f"molecules:         {n_mol:,}  ({envs_per_mol:.2f} envs/molecule)",
        f"replicate envs:    {len(rep):,}, median spread "
        f"{rep['spread'].median():.3f} ppm, p99 {rep['spread'].quantile(0.99):.2f}",
        f"dropped contradictory envs: {len(wild):,}",
        f"assigner |residual| on kept pairs: median "
        f"{df['dev'].median():.3f} ppm, p90 {df['dev'].quantile(0.90):.3f}",
        f"shift median {out['delta_ppm'].median():.1f} "
        f"(p1 {out['delta_ppm'].quantile(0.01):.1f} .. "
        f"p99 {out['delta_ppm'].quantile(0.99):.1f})",
        "solvents: " + ", ".join(
            f"{k} {v}" for k, v in out['subset'].value_counts().head(6).items()),
    ]
    (OUTDIR / "c13_gate_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {dst}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
