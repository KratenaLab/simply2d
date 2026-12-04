"""1H confidence gate and label table (SI S7.1, Table S7.1).

From one round's assignments (assign_1h.py) the gate keeps an environment-signal pair when
  dev <= 0.5 ppm          (assigner prediction vs assigned shift),
  span <= 0.5 ppm         (the shifts the environment drew from),
  pair_margin >= 0.10 ppm (the next-best order is worse by at least this much per proton).
Labels are the median per environment (molecule, canonical rank); an environment whose gated labels spread by more
than 0.5 ppm is dropped. nmrshiftdb2 anchors (make_anchors_h1.py) replace a gated label on the same environment or
add one. The printed lines are the Table S7.1 columns "assignments passing the gate", "molecules" and "labelled
environments (incl. anchors) on ... molecules".

Output: labels CSV (cansmi, rank, delta, n, n_h, exch, source), the --labels input of simply2d/build_store.py --nucleus h1.
usage: python gate_labels.py --assignments assignments.csv --anchors anchors_h1.csv --out labels.csv
                             [--source sgnn_round1|model_round2]
"""
import argparse
import time

import pandas as pd

DEV, SPAN, MARGIN = 0.5, 0.5, 0.10
SPREAD = 0.5
T0 = time.time()


def say(s):
    print(f"{s}  [{time.time() - T0:.0f}s]", flush=True)


def labels(assign_csv, anchors_csv, out_csv, source):
    A = pd.read_csv(assign_csv, usecols=["cansmi", "rank", "n_h", "label", "dev", "pair_margin", "span", "exch"],
                    engine="pyarrow")
    g = A[(A.dev <= DEV) & (A.span <= SPAN) & (A.pair_margin >= MARGIN)]
    say(f"assignment rows {len(A):,}; gated {len(g):,} ({len(g) / len(A):.1%}) on {g.cansmi.nunique():,} molecules")
    env = g.groupby(["cansmi", "rank"]).agg(delta=("label", "median"), n=("label", "size"), lo=("label", "min"),
                                             hi=("label", "max"), n_h=("n_h", "first"), exch=("exch", "first")).reset_index()
    wild = (env.n >= 2) & (env.hi - env.lo > SPREAD)
    say(f"environments {len(env):,}; dropped for replicate spread > {SPREAD} ppm: {int(wild.sum()):,}")
    env = env[~wild].drop(columns=["lo", "hi"])
    env["source"] = source
    an = pd.read_csv(anchors_csv).rename(columns={"smiles": "cansmi", "canonical_rank": "rank", "delta_ppm": "delta"})
    an["source"] = "nmrshiftdb2"
    k_env = env.cansmi + "|" + env["rank"].astype(str)
    k_an = set(an.cansmi + "|" + an["rank"].astype(str))
    replaced = int(k_env.isin(k_an).sum())
    env = pd.concat([env[~k_env.isin(k_an)], an[["cansmi", "rank", "delta", "n", "n_h", "exch", "source"]]],
                    ignore_index=True)
    env["delta"] = env.delta.round(3)
    env.to_csv(out_csv, index=False)
    say(f"anchors: {len(an):,} environments ({replaced:,} replace a model-derived label)")
    say(f"LABELS: {len(env):,} environments on {env.cansmi.nunique():,} molecules (exchangeable {int(env.exch.sum()):,}; "
        f"from nmrshiftdb2 {int((env.source == 'nmrshiftdb2').sum()):,}) -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assignments", required=True)
    ap.add_argument("--anchors", required=True, help="anchors_h1.csv from make_anchors_h1.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="model_round2")
    a = ap.parse_args()
    labels(a.assignments, a.anchors, a.out, a.source)


if __name__ == "__main__":
    main()
