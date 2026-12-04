"""Stage 1: model-free rules on the 13C records extracted from NMRexp (SI S1.2, Table S1.2).

Six rules, after CSP5's published record filters (SI S2.1 of the CSP5 paper), each computable from the structure and
the parsed list:
  H1  CDCl3 triplet reported as lines: solvent CDCl3 and >= 2 of 76.9 / 77.2 / 77.5 ppm have a line within 0.25 ppm
  H2  more lines than carbon atoms by 3 or more
  H3  structure contains F or P and two lines >= 165 ppm lie <= 0.20 ppm apart
  H4  a line below -20 or above 250 ppm, or above 300 ppm
  H5  a line below -1.0 ppm without Si, Ge, Sn, I or Pb; or >= 4 lines at 110-165 ppm on a structure with no aromatic
      atom and no C=C
  H6  a 1H list mined as 13C: >= 6 lines, largest < 15 ppm, median < 10 ppm, smallest >= 0 ppm
Records hit by H4, H5 or H6 are removed. H1-H3 are reported only: such records can still hold a correct list (an
extra solvent or impurity line costs nothing in the set loss), and the later steps decide them individually.
--exclude names further records (by row number of extract_13c.py's output) that leave the corpus at this stage, each
with its reason (the released stage1_excluded_13c.csv: ferrocenes outside the curated scope, and further copies of an
identical record).

  python filter_13c.py <records.csv> <out.csv> [<report.txt>] [--exclude stage1_excluded_13c.csv]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HEAVY = {"Si", "Ge", "Sn", "I", "Pb"}
CDCL3_LINES = (76.9, 77.2, 77.5)
RULES = {"H1": ["SOLVENT_CDCL3_TRIPLET"], "H2": ["AMBIG_NPEAKS_EXCEEDS_CARBON"], "H3": ["AMBIG_HI_PPM_NEAR_DUP_NOJ"],
         "H4": ["GUARDRAIL_ONLY_13C_PPM_RANGE", "PARSE_ABSURD_SHIFT_MAGNITUDE"],
         "H5": ["STRUCT_NEGATIVE_SHIFT_NO_HEAVY", "STRUCT_SATURATED_BUT_SP2_PEAKS"], "H6": ["META_13C_BUT_1H_LIKE"]}
APPLIED = ("H4", "H5", "H6")


def struct_flags(smi):
    """(has_F_or_P, has_heavy_shielder, saturated_like) or None."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    syms = {a.GetSymbol() for a in m.GetAtoms()}
    arom = any(a.GetIsAromatic() for a in m.GetAtoms())
    cc = any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetBeginAtom().GetAtomicNum() == 6
             and b.GetEndAtom().GetAtomicNum() == 6 for b in m.GetBonds())
    return bool(syms & {"F", "P"}), bool(syms & HEAVY), (not arom) and (not cc)


def flags(df):
    n0 = len(df)
    shifts = [np.array([float(x) for x in str(s).split(";") if x != ""], dtype=np.float64) if pd.notna(s) else np.array([])
              for s in df["shifts"]]
    props = {s: p for s in df["cansmi"].unique() if (p := struct_flags(s)) is not None}
    r = {k: np.zeros(n0, bool) for v in RULES.values() for k in v}
    solv = df["solvent"].astype(str).str.upper().to_numpy(); n_c = df["n_c_atoms"].to_numpy()
    for i, pk in enumerate(shifts):
        if pk.size == 0:
            continue
        has_fp, has_heavy, saturated = props.get(df["cansmi"].iat[i]) or (False, False, False)
        if "CDCL3" in solv[i] and sum(int(np.any(np.abs(pk - line) <= 0.25)) for line in CDCL3_LINES) >= 2:
            r["SOLVENT_CDCL3_TRIPLET"][i] = True
        if pk.size > n_c[i] + 3:
            r["AMBIG_NPEAKS_EXCEEDS_CARBON"][i] = True
        if has_fp:
            hi = np.sort(pk[pk >= 165.0])
            if hi.size >= 2 and np.any(np.diff(hi) <= 0.20):
                r["AMBIG_HI_PPM_NEAR_DUP_NOJ"][i] = True
        if (not has_heavy) and np.any(pk < -1.0):
            r["STRUCT_NEGATIVE_SHIFT_NO_HEAVY"][i] = True
        if np.any(pk > 300.0):
            r["PARSE_ABSURD_SHIFT_MAGNITUDE"][i] = True
        if saturated and int(np.sum((pk >= 110.0) & (pk <= 165.0))) >= 4:
            r["STRUCT_SATURATED_BUT_SP2_PEAKS"][i] = True
        if pk.size >= 6 and pk.max() < 15.0 and np.median(pk) < 10.0 and pk.min() >= 0.0:
            r["META_13C_BUT_1H_LIKE"][i] = True
        if np.any(pk < -20.0) or np.any(pk > 250.0):
            r["GUARDRAIL_ONLY_13C_PPM_RANGE"][i] = True
    return {h: np.logical_or.reduce([r[k] for k in ks]) for h, ks in RULES.items()}


def main(src, out, report=None, exclude=None):
    t0 = time.time()
    df = pd.read_csv(src)
    H = flags(df)
    remove = np.logical_or.reduce([H[h] for h in APPLIED])
    n_ex = 0
    if exclude:
        ex = pd.read_csv(exclude)
        assert (df.loc[ex.row, "doi"].to_numpy() == ex.doi.to_numpy()).all(), "exclusion list does not match the records"
        n_ex = int((~remove[ex.row]).sum()); remove[ex.row.to_numpy()] = True
    lines = [f"records in: {len(df):,}", "", "rule  records hit  applied"]
    lines += [f"{h:4s}  {int(v.sum()):>11,}  {'yes' if h in APPLIED else 'reported only'}" for h, v in H.items()]
    lines += ["", f"records removed: {int(remove.sum()):,} (H4-H6 {int(remove.sum()) - n_ex:,}, listed exclusions {n_ex:,})",
              f"records kept: {int((~remove).sum()):,}"]
    df[~remove].to_csv(out, index=False)
    if report:
        Path(report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), f"\n[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    ex = None
    if "--exclude" in a:
        j = a.index("--exclude"); ex = a[j + 1]; del a[j:j + 2]
    main(*a[:3], exclude=ex)
