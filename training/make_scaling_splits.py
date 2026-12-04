"""Data-scaling splits for SI S5.4 (Table S5.3): nested subsets of the literature papers, on the 90/5/5 stores.

Papers are drawn by a salted SHA-256 hash of the DOI; fraction f keeps the papers with u(doi) < f, so the subsets are
nested (1/64 inside 1/16 inside 1/4 inside 1/2) and identical for the curated and the as-mined store. nmrshiftdb2
anchors stay in full at every fraction. A train graph is kept when any of its records comes from a selected paper or it
carries an anchor; the other train graphs are marked 3 (unused). Validation and test folds are unchanged. A kept
molecule keeps the set-supervision spectra of all its papers (set supervision is per molecule). Two extra salts give
the split-seed repeats at 1/16 on the curated store. Writes split_scale_<f>[<seed>].npy into each store.

  python make_scaling_splits.py <curated store> <as-mined store>
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FRACS = {"f64": 1 / 64, "f16": 1 / 16, "f4": 1 / 4, "f2": 1 / 2}
SALTS = {"": "np-scaling-2026-11-04", "_s1": "np-scaling-2026-11-04-seed1", "_s2": "np-scaling-2026-11-04-seed2"}  # fixed salts


def u(doi, salt):
    return int(hashlib.sha256((salt + str(doi).lower()).encode()).hexdigest()[:12], 16) / 16 ** 12


def main(curated, asmined):
    for tag, S in (("curated", Path(curated)), ("asmined", Path(asmined))):
        smi = (S / "smiles.txt").read_text(encoding="ascii").split("\n")
        sp = np.load(S / "split.npy")
        gi = {s: i for i, s in enumerate(smi)}
        r = pd.read_csv(S / "records_train.csv", usecols=["doi", "cansmi"], dtype=str)
        r["g"] = r.cansmi.map(gi)
        r = r[r.g.notna()]
        r["g"] = r.g.astype(int)
        anchor = r.doi.str.startswith("nmrshiftdb")
        anc_g = set(r.loc[anchor, "g"])
        lit = r[~anchor]
        papers = lit.doi.unique()
        for sfx, salt in SALTS.items():
            if sfx and tag != "curated":
                continue
            uu = dict(zip(papers, (u(d, salt) for d in papers)))
            for ft, f in FRACS.items():
                if sfx and ft != "f16":
                    continue
                keep = set(lit.loc[lit.doi.map(uu) < f, "g"]) | anc_g
                s2 = sp.copy()
                tr = np.nonzero(sp == 0)[0]
                s2[np.array([g for g in tr if g not in keep], dtype=np.int64)] = 3
                np.save(S / f"split_scale_{ft}{sfx}.npy", s2)
                n_tr = int((s2 == 0).sum())
                print(f"{tag} {ft}{sfx}: train graphs {n_tr:,} of {len(tr):,} ({n_tr / len(tr) * 100:.1f} %), "
                      f"papers {sum(1 for d in papers if uu[d] < f):,} of {len(papers):,}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
