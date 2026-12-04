"""NP400 selection (SI S3.3.1, Table S3.3): cut the candidate draw from our natural-product database to 400 compounds,
model-free, and check the result against the released benchmark file.

The candidates are the stratified random draw from our natural-product database (records read, with the atom-level
13C assignment, from the table of the original isolation paper). Rules of that draw, applied before this script:
  unseen   connectivity key (InChIKey first block) neither in the training fold of our models nor in nmrshiftdb2
  gates    formula, locant set and carbon types match the paper; complete 13C list with one line per carbon
           environment and the expected number of lines above and below 100 ppm; elements C H N O S P F Cl Br I,
           8-100 heavy atoms, one component; an ETKDG conformer with MMFF parameters (the conformer route of CSP5
           and NMRNet); one compound per paper
  classes  twelve compound classes with target shares (alkaloids 16 %, diterpenoids 13 %, steroids and polyketides
           12 % each, sesquiterpenoids 11 %, triterpenoids/sesterterpenoids 9 %, meroterpenoids, glycosides, peptides,
           phenylpropanoids and flavonoids/xanthones 5 % each, monoterpenoids 2 %) of a target of 480, stratified by
           complexity tertile (heavy atoms + 3 x stereocentres) within each class, random order seed 7
The draw gave 429 compounds (classes short of candidates kept all they had); a further 52 candidates from external
shift collections, considered to fill the short classes, carry no atom-level assignment read from the paper and were
not used. The draw itself is not rerun here: it reads the full natural-product database, which is not part of this
release; its output is data/benchmarks_build/np400/candidates.csv (draw order).

Cut (this script): one compound per class per pass is removed until 400 remain; within a pass the classes go in
descending size (recomputed each pass; a class of one is never emptied); the compound removed within a class is random
(numpy default_rng(7)). No model result is used anywhere.

Structures. The structures in data/benchmarks/NP400.csv are as reviewed: after the cut, every NP400 structure was
checked against the original paper, and the configuration of 89 compounds whose stereocentres were undefined or
misdrawn was set from the paper's drawing (author-reviewed). Membership did not change.

  python np400_build.py <data folder>   -> printed: Table S3.3, membership check, S3.3.1 set statistics
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
NAMES = {"alkaloid": "alkaloids", "diterpenoid": "diterpenoids", "sesquiterpenoid": "sesquiterpenoids", "steroid": "steroids",
         "polyketide": "polyketides", "tri_sester": "triterpenoids and sesterterpenoids", "glycoside": "glycosides",
         "peptide": "peptides", "flavonoid_xanthone": "flavonoids and xanthones", "phenylpropanoid": "phenylpropanoids",
         "meroterpenoid": "meroterpenoids", "monoterpenoid": "monoterpenoids"}


def cut(pool, n=400, seed=7):
    """round-robin removal by class; pool rows in draw order, index 0..len-1"""
    pool = pool.copy(); rng = np.random.default_rng(seed); removed = []
    while len(pool) > n:
        for c in pool.cls.value_counts().index:              # descending class size, recomputed each pass
            if len(pool) == n:
                break
            ids = pool.index[pool.cls == c]
            if len(ids) <= 1:
                continue
            i = rng.choice(ids)
            removed.append((c, pool.at[i, "record_id"])); pool = pool.drop(i)
    return pool, removed


def main(data):
    sys.stdout.reconfigure(encoding="utf-8")
    C = pd.read_csv(data / "benchmarks_build/np400/candidates.csv", dtype={"label": str}).reset_index(drop=True)
    sel, removed = cut(C)
    before, after = C.cls.value_counts(), sel.cls.value_counts()
    print(f"Table S3.3. NP400 by compound class ({len(C)} candidates with assignment -> {len(sel)})\n")
    print("| class | with assignment | in NP400 |\n|---|---:|---:|")
    for c in before.index:
        print(f"| {NAMES[c]} | {before[c]} | {after.get(c, 0)} |")
    print(f"| total | {before.sum()} | {len(sel)} |\n")
    print("removed:", ", ".join(r for _, r in removed))

    N = pd.read_csv(data / "benchmarks/NP400.csv", dtype=str, keep_default_na=False)
    same = set(sel.record_id) == set(N.id)
    cls_ok = dict(zip(sel.record_id, sel.cls)) == dict(zip(N.id, N["class"]))
    print(f"\nmembership = data/benchmarks/NP400.csv: {same} ({len(set(sel.record_id) & set(N.id))} shared); classes equal: {cls_ok}")

    mols = [Chem.MolFromSmiles(s) for s in N.smiles]
    heavy = np.array([m.GetNumAtoms() for m in mols])
    st = np.array([len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)) for m in mols])
    nC = sum(len(json.loads(a)) for a in N.assigned)
    print(f"S3.3.1 (structures as reviewed): median {np.median(heavy):.0f} heavy atoms; stereocentres median "
          f"{np.median(st):.0f}, mean {st.mean():.1f}; {nC:,} assigned carbons")
    solv = N.solvent.replace({"": "not stated", "C5D5N": "pyridine-d5", "C₅D₅N": "pyridine-d5", "MeOH-d4": "CD3OD",
                              "CH3OH-d4": "CD3OD", "CD3COCD3": "acetone-d6", "acetic acid-d4": "CD3COOD"})
    print("solvents (as printed, synonyms merged):", solv.value_counts().to_dict())
    if not same:
        sys.exit("membership differs from the released NP400 file")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
