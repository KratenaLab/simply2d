"""Sphere-code lookup baseline of one heteronucleus store, built from the store's own train fold (SI S7.5, Table S7.5).

Every labelled target atom of the train fold (split 0; cleaned labels, store y / mask) adds its shift to the table of
its sphere code at each radius 1..max_radius. A held-out environment is predicted by the median of the table at the
largest radius whose code is known (walking down from max_radius), else by the train-fold median; that radius is
written too (radius 0 = no match) and defines the novelty strata of test_fold.py (novel: radius <= 2, analogue >= 3).

Output csv (same format as every prediction file): smiles, rank, fold, y, pred, radius for every labelled environment
of the held-out folds 1-5.

usage: python lookup.py --store store_p31 --z 15 --out lookup.csv
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sphere_code import codes_at_radii  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--z", type=int, required=True)
    ap.add_argument("--max_radius", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    split = np.load(a.store / "split.npy")
    y = np.load(a.store / "y.npy"); msk = np.load(a.store / "mask.npy"); nptr = np.load(a.store / "node_ptr.npy")

    tables = {r: defaultdict(list) for r in range(1, a.max_radius + 1)}
    train_vals = []
    for g in np.nonzero(split == 0)[0]:
        m = Chem.MolFromSmiles(smiles[g])
        for i, at in enumerate(m.GetAtoms()):
            if at.GetAtomicNum() == a.z and msk[nptr[g] + i]:
                d = float(y[nptr[g] + i])
                train_vals.append(d)
                for rad, code in codes_at_radii(m, i, a.max_radius).items():
                    tables[rad][code].append(d)
    med = {r: {c: float(np.median(v)) for c, v in t.items()} for r, t in tables.items()}
    gmed = float(np.median(train_vals))
    print(f"train fold: {len(train_vals):,} labelled atoms; codes per radius "
          + ", ".join(f"r{r} {len(t):,}" for r, t in med.items()), flush=True)

    rows = []
    for g in np.nonzero(split > 0)[0]:
        m = Chem.MolFromSmiles(smiles[g])
        rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
        done = set()
        for i, at in enumerate(m.GetAtoms()):
            if at.GetAtomicNum() != a.z or not msk[nptr[g] + i] or rk[i] in done:
                continue
            done.add(rk[i])          # first atom of each symmetry class, as the paired tables read it
            c = codes_at_radii(m, i, a.max_radius)
            rad, lk = 0, gmed
            for rr in range(a.max_radius, 0, -1):
                if c[rr] in med[rr]:
                    rad, lk = rr, med[rr][c[rr]]
                    break
            rows.append((smiles[g], int(rk[i]), int(split[g]), float(y[nptr[g] + i]), lk, rad))
    out = pd.DataFrame(rows, columns=["smiles", "rank", "fold", "y", "pred", "radius"]).sort_values(["fold", "smiles", "rank"])
    out.to_csv(a.out, index=False)
    for f, d in out.groupby("fold"):
        print(f"fold {f}: {len(d):,} environments, lookup MAE {(d.pred - d.y).abs().mean():.3f}, "
              f"novel (radius <= 2) {(d.radius <= 2).mean() * 100:.0f} %", flush=True)


if __name__ == "__main__":
    main()
