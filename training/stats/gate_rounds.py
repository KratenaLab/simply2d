"""SI Table S4.6: gate statistics of the label rounds on the training corpus.

Input per round: the ungated assignment table the assigner wrote (one row per assigned carbon environment of a
literature list: cansmi, rank, shift, pred, pair_margin; nmrexp_assign_13c.py / r0_assign_gate.py /
reassign_with_model.py; its `margin` column is read as the pair margin), and the corpus records (cansmi, n_c_envs) for the denominators. The gate is the one of
build_c13_dataset.py: |shift - pred| <= 2 ppm and pair margin >= 0.5 ppm. nmrshiftdb2 anchors are not included.
  assigned pairs within 2 ppm of their line   share of all assigned pairs
  pairs passing the gate                      share of all assigned pairs
  labelled carbon environments                distinct (structure, environment) with >= 1 gated pair; share of all
                                              carbon environments of the corpus structures
  molecules with >= 1 labelled carbon         share of all corpus structures
  median share of a molecule's carbons labelled, molecules with every carbon labelled   over all corpus structures

  python gate_rounds.py <corpus records csv> <label>=<assignments.csv> [...]
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.csv as pacsv


def corpus_envs(records):
    d = pd.read_csv(records, usecols=["cansmi", "n_c_envs"], dtype={"cansmi": str})
    return d.dropna().drop_duplicates("cansmi").set_index("cansmi").n_c_envs.astype(int)


def round_stats(path, envs):
    # the re-assignment (reassign_with_model.py) writes the pair margin as `margin`, the round-0 assigner as `pair_margin`
    head = open(path, encoding="utf-8").readline().strip().split(",")
    mcol = "pair_margin" if "pair_margin" in head else "margin"
    t = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(include_columns=["cansmi", "rank", "shift", "pred", mcol]))
    if mcol != "pair_margin": t = t.rename_columns(["pair_margin" if c == mcol else c for c in t.column_names])
    dev = pc.abs(pc.subtract(t["shift"], t["pred"]))
    n = t.num_rows; within = pc.sum(pc.less_equal(dev, 2.0)).as_py()
    keep = pc.and_(pc.less_equal(dev, 2.0), pc.greater_equal(t["pair_margin"], 0.5))
    g = t.filter(keep).select(["cansmi", "rank"]).to_pandas().drop_duplicates()
    per = g.groupby("cansmi").size().reindex(envs.index, fill_value=0)
    share = (per / envs).clip(upper=1)
    return dict(records=None, pairs=n, within=within / n, gate=pc.sum(keep).as_py() / n, envs=len(g), env_share=len(g) / envs.sum(),
                mols=int((per > 0).sum()), mol_share=float((per > 0).mean()), median_share=float(np.median(share)),
                full=float((per >= envs).mean()))


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    envs = corpus_envs(argv[0])
    print(f"corpus: {len(envs):,} structures, {envs.sum():,} carbon environments\n")
    R = []
    for a in argv[1:]:
        label, f = a.split("=", 1); print("reading", label, "...", flush=True); R.append((label, round_stats(f, envs)))
    print("\n| | " + " | ".join(l for l, _ in R) + " |\n|---|" + "---:|" * len(R))
    rows = [("assigned pairs within 2 ppm of their line", lambda s: f"{s['within']:.1%}"),
            ("pairs passing the gate", lambda s: f"{s['gate']:.1%}"),
            ("labelled carbon environments", lambda s: f"{s['envs'] / 1e6:.2f} M ({s['env_share']:.1%})"),
            ("molecules with ≥ 1 labelled carbon", lambda s: f"{s['mol_share']:.1%}"),
            ("median share of a molecule's carbons labelled", lambda s: f"{s['median_share']:.0%}"),
            ("molecules with every carbon labelled", lambda s: f"{s['full']:.1%}")]
    for lab, f in rows:
        print(f"| {lab} | " + " | ".join(f(s) for _, s in R) + " |")
    print("\n" + "; ".join(f"{l}: {s['pairs']:,} pairs, {s['envs']:,} environments on {s['mols']:,} molecules" for l, s in R))


if __name__ == "__main__":
    main(sys.argv[1:])
