"""Assigned 19F labels from outside NMRexp, for training/heteronuclei/build_het_store.py --extra_labels (SI S2.3).

Sources
  nmrshiftdb2  extract_nmrshiftdb2_19f.py: every assigned F signal, all spectra. Its molecules follow the nmrshiftdb2
               split in the store builder (anchors train, hold-out = split code 4).
  rao          Rao et al., Environ. Sci. Technol. 2026, 60, 736-747, Supporting Information 3 (PFAS 19F set; columns
               0..70 = heavy-atom index of the SMILES as written). Not redistributed here: obtain the SI file from the
               publisher; rao_pfas_keys.csv (data/heteronuclei) lists the molecules and environments it must yield.
               In the store, molecules new to the corpus are hash-split (10 % test = split code 5).

Kept: every value of F on a heteroatom (O-F, N-F, X-F, F2; FOOF at +865 ppm is real). Dropped as impossible:
carbon-bound F above +100 ppm (acyl F, the most deshielded C-F type, tops out near +65 in NMRexp) and anything beyond
+-1000 ppm. Labels: median per (molecule, canonical rank, source).

Output csv: cansmi, rank, delta, solvent, source.
usage: python f19_external.py --nmrshiftdb2 nmrshiftdb2_19f.csv --rao <Rao SI 3 as csv> --out f19_extra_labels.csv
       python f19_external.py ... --out f19_extra_labels.csv --keys rao_pfas_keys.csv   (check against the keys)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def possible(m, i, d):
    if abs(d) > 1000:
        return False
    nb = m.GetAtomWithIdx(i).GetNeighbors()
    return not (nb and nb[0].GetAtomicNum() == 6 and d > 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmrshiftdb2", type=Path, required=True)
    ap.add_argument("--rao", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keys", type=Path, default=None, help="rao_pfas_keys.csv: report whether the Rao part matches")
    a = ap.parse_args()
    rows, bad = [], {"nmrshiftdb2": 0, "rao": 0}

    v = pd.read_csv(a.nmrshiftdb2)
    for smi, d in v.groupby("smiles"):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
        cs = Chem.MolToSmiles(m)
        if sorted(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(cs), breakTies=False)) != sorted(rk):
            continue
        solv = d.solvent.fillna("").mode().iloc[0]
        for r, g in d.groupby("canonical_rank"):
            i = next(j for j, x in enumerate(rk) if x == r and m.GetAtomWithIdx(j).GetAtomicNum() == 9)
            ok = [x for x in g["shift"] if possible(m, i, x)]
            bad["nmrshiftdb2"] += len(g) - len(ok)
            if ok:
                rows.append((cs, int(r), float(np.median(ok)), solv, "nmrshiftdb2"))

    rao = pd.read_csv(a.rao)
    idx_cols = [c for c in rao.columns if c.isdigit()]
    for smi, solv, rec in zip(rao.SMILES, rao.Solvent_used_for_NMR, rao[idx_cols].itertuples(index=False)):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
        cs = Chem.MolToSmiles(m)
        by = {}
        for c, x in zip(idx_cols, rec):
            if pd.isna(x):
                continue
            i = int(c)
            if i >= m.GetNumAtoms() or m.GetAtomWithIdx(i).GetAtomicNum() != 9:
                bad["rao"] += 1
                continue
            if not possible(m, i, float(x)):
                bad["rao"] += 1
                continue
            by.setdefault(rk[i], []).append(float(x))
        for r, xs in by.items():
            rows.append((cs, int(r), float(np.median(xs)), str(solv), "rao"))

    out = pd.DataFrame(rows, columns=["cansmi", "rank", "delta", "solvent", "source"])
    out = out.groupby(["cansmi", "rank", "source"], as_index=False).agg(delta=("delta", "median"),
                                                                       solvent=("solvent", "first"))
    out.to_csv(a.out, index=False)
    if a.keys is not None:
        k = pd.read_csv(a.keys)
        got = set(zip(out.loc[out.source == "rao", "cansmi"], out.loc[out.source == "rao", "rank"]))
        want = set(zip(k.cansmi, k["rank"]))
        print(f"Rao keys: {len(want & got):,} of {len(want):,} expected environments present, {len(got - want):,} extra")
    for s, d in out.groupby("source"):
        print(f"{s}: {d.cansmi.nunique():,} molecules, {len(d):,} F environments; values dropped as impossible / "
              f"not on F: {bad[s]}", flush=True)


if __name__ == "__main__":
    main()
