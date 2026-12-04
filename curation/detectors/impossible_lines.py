"""Detector: lines the drawn structure has no carbon to produce (SI S1.3.1, Table S1.3, "impossible lines"). No model.

A structure with N carbons able to resonate below 90 ppm cannot produce more than N lines there; one without a
carbonyl-type carbon cannot produce a line above 185 ppm. Both carbon counts are deliberate over-estimates, so the rule
under-fires:
  upfield slots    every sp3 carbon; two per alkyne; one per carbon bonded to I, Sn, Si, Hg, Pb, Ge, Tl, Se, Te, B, P,
                   As, Sb, Bi, Al, Ga, In, Li, Mg, Zn, Cd or a transition metal; one per enol / enamine beta carbon
  downfield slots  C=O, C=S, C=N (aromatic or not), nitrile carbons, and allene / cumulene central carbons
Only the excess is flagged. Structures holding a d- or f-block metal are skipped (their coordination is not encoded
reliably in the SMILES). Output: one row per flagged record with the excess and the offending lines.

  python detectors/impossible_lines.py <records.csv> <out.csv> [--floor 90 --ceiling 185 --min-excess 1]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SP3 = Chem.MolFromSmarts("[CX4]")
ALKYNE_C = Chem.MolFromSmarts("[CX2]#[CX2]")
HEAVY_C = Chem.MolFromSmarts(
    "[#6][I,Sn,Si,Hg,Pb,Ge,Tl,Se,Te,Fe,Ru,Os,Co,Rh,Ir,Ni,Pd,Pt,Cu,Ag,Au,"
    "Mn,Re,Cr,Mo,W,V,Nb,Ta,Ti,Zr,Hf,Sc,Y,Zn,Cd,Al,Ga,In,Li,Mg,B,P,As,Sb,Bi]")
ENOL_BETA = Chem.MolFromSmarts("[CX3]=[CX3]-[O,N,S]")
CARBONYL = Chem.MolFromSmarts("[#6X3]=[O,S,N]")       # #6, so aromatic-form quinones and thiones count too
NITRILE = Chem.MolFromSmarts("[CX2]#[NX1]")
CUMULENE_C = Chem.MolFromSmarts("[CX2](=[#6])=[#6]")  # allene centre, 200-215 ppm
METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(57, 81)) | set(range(89, 113))


def budgets(smi, cache={}):
    """(upfield slots, downfield slots), or None for an unreadable or metal-containing structure."""
    if smi not in cache:
        m = Chem.MolFromSmiles(smi)
        if m is None or any(a.GetAtomicNum() in METALS for a in m.GetAtoms()):
            cache[smi] = None
        else:
            n = lambda p: len(m.GetSubstructMatches(p))
            cache[smi] = (n(SP3) + 2 * n(ALKYNE_C) + n(HEAVY_C) + n(ENOL_BETA),
                          n(CARBONYL) + n(NITRILE) + n(CUMULENE_C))
    return cache[smi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--floor", type=float, default=90.0)
    ap.add_argument("--ceiling", type=float, default=185.0)
    ap.add_argument("--min-excess", type=int, default=1)
    a = ap.parse_args()
    df = pd.read_csv(a.records, usecols=["doi", "cansmi", "solvent", "shifts"])
    rows, skipped = [], 0
    for r in df.itertuples(index=False):
        b = budgets(r.cansmi)
        if b is None:
            skipped += 1
            continue
        pk = np.array([float(x) for x in str(r.shifts).split(";") if x != ""])
        lo, hi = pk[pk < a.floor], pk[pk > a.ceiling]
        ex_lo, ex_hi = max(0, lo.size - b[0]), max(0, hi.size - b[1])
        if ex_lo + ex_hi >= a.min_excess:
            rows.append(dict(doi=r.doi, cansmi=r.cansmi, solvent=r.solvent, excess=ex_lo + ex_hi,
                             excess_upfield=ex_lo, excess_downfield=ex_hi, up_slots=b[0], down_slots=b[1],
                             upfield_lines=";".join(f"{x:g}" for x in np.sort(lo)),
                             downfield_lines=";".join(f"{x:g}" for x in np.sort(hi)), shifts=r.shifts))
    out = pd.DataFrame(rows).sort_values("excess", ascending=False, kind="stable")
    out.to_csv(a.out, index=False)
    print(f"records {len(df):,} | skipped (unreadable or metal) {skipped:,} | flagged {len(out):,} "
          f"(upfield {int((out.excess_upfield > 0).sum()):,}, downfield {int((out.excess_downfield > 0).sum()):,}) "
          f"over {out.doi.nunique():,} papers")


if __name__ == "__main__":
    main()
