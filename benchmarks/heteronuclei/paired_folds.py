"""Paired difference of two heteronucleus models on the held-out folds, with a molecule-level bootstrap (SI S7.5).

Reads prediction csvs (smiles, rank, fold, y, pred; environment = canonical rank of the nucleus in the store's SMILES).
The first --preds entry is the reference model, the second the comparator; further entries only restrict the
environments, so that a row of test_fold.py that is paired over more models is reproduced on exactly its environments.
Labels are the y of the reference file (our cleaned labels, as in test_fold.py); the number of paired environments
whose y in another file differs by more than 1e-3 ppm (a prediction file written against other labels) is reported.

Per fold: n environments and molecules, MAE and median absolute error of both models, and
Delta = MAE(reference) - MAE(comparator) with a 95 % percentile CI from a paired bootstrap over molecules (molecules
sorted by SMILES; 2,000 resamples; a fresh generator with seed 0 for every fold; a resample's Delta is its summed
error difference over its summed environment count).

Output: a markdown table (--out) and the paired per-environment errors next to it (<out stem>_envs.csv).

usage: python paired_folds.py --nuc 19F --folds 3 4 5 --preds ours=19F/ours.csv other=19F/other.csv --out f19_pair.md
       python paired_folds.py --nuc 31P --folds 3 --preds ours=31P/ours.csv nmrnetpp=31P/nmrnetpp.csv \
           sdgnn=31P/sdgnn.csv scratch=31P/scratch.csv sdgnn_released=31P/sdgnn_released.csv --out p31_pair.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = {2: "test fold", 3: "NMRNet++ test molecules", 4: "nmrshiftdb2 hold-out", 5: "Rao PFAS hash test"}


def paired(tabs, fold):
    """environments of this fold that every model predicts; columns smiles, rank, y, one column per model; and the
    number of those environments whose label differs in another file"""
    names = list(tabs)
    base = tabs[names[0]]
    base = base[base.fold == fold][["smiles", "rank", "y", "pred"]].rename(columns={"pred": names[0]})
    for m in names[1:]:
        d = tabs[m]
        d = d[d.fold == fold][["smiles", "rank", "y", "pred"]].rename(columns={"pred": m, "y": f"y_{m}"})
        base = base.merge(d, on=["smiles", "rank"], how="inner")
    ys = [c for c in base if c.startswith("y_")]
    relabelled = int(((base[ys].sub(base.y, axis=0)).abs() > 1e-3).any(axis=1).sum()) if ys else 0
    return base.drop(columns=ys).sort_values(["smiles", "rank"]).reset_index(drop=True), relabelled


def mol_boot(smiles, diff, n=2000, seed=0, chunk=100):
    """Delta and 95 % CI, resampling molecules (rows grouped by smiles, groups in sorted order)"""
    codes, _ = pd.factorize(pd.Series(smiles), sort=True)
    dsum = np.bincount(codes, weights=diff)
    cnt = np.bincount(codes).astype(float)
    rng = np.random.default_rng(seed)
    bs = []
    for i in range(0, n, chunk):
        idx = rng.integers(0, len(cnt), (min(chunk, n - i), len(cnt)))
        bs.append(dsum[idx].sum(1) / cnt[idx].sum(1))
    bs = np.concatenate(bs)
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuc", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--preds", nargs="+", required=True, help="name=csv; reference first, comparator second")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    tabs = {k: pd.read_csv(v) for k, v in (p.split("=", 1) for p in a.preds)}
    ref, cmp_ = list(tabs)[:2]
    md = [f"# {a.nuc}: {ref} vs {cmp_} on the held-out folds (MAE in ppm; paired within each fold)", "",
          f"Environments predicted by every one of: {', '.join(tabs)}. Delta = {ref} - {cmp_}, 95 % CI from a paired "
          "bootstrap over molecules (2,000 resamples, seed 0).", "",
          f"| fold | environments | molecules | {ref} MAE (median) | {cmp_} MAE (median) | Delta [95 % CI] | "
          "other label in another file |", "|---|---:|---:|---|---|---|---:|"]
    envs = []
    for f in a.folds:
        d, relabelled = paired(tabs, f)
        if not len(d):
            continue
        e0, e1 = (d[ref] - d.y).abs().to_numpy(), (d[cmp_] - d.y).abs().to_numpy()
        delta, lo, hi = mol_boot(d.smiles.to_numpy(), e0 - e1)
        md.append(f"| {f} {FOLDS.get(f, '')} | {len(d):,} | {d.smiles.nunique():,} | {e0.mean():.3f} "
                  f"({np.median(e0):.3f}) | {e1.mean():.3f} ({np.median(e1):.3f}) | {delta:+.3f} [{lo:+.3f}, {hi:+.3f}] | {relabelled} |")
        envs.append(d.assign(fold=f, ae_ref=e0, ae_cmp=e1))
        print(md[-1], flush=True)
    md.append("")
    a.out.write_text("\n".join(md), encoding="utf-8")
    pd.concat(envs).to_csv(a.out.with_name(a.out.stem + "_envs.csv"), index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
