"""Detectors "name <-> drawing" and "formula <-> HRMS" (SI S1.3.1, Table S1.3). No model.

Input: the output of si_reading/block_match.py (each record with its best SI compound block, the block's name and the
HRMS neutral formula from si_reading/extract_si.py). For every record matched to a block (score >= 0.8) the block's
compound name is converted with OPSIN and compared with the mined structure after removing stereochemistry; the
OPSIN structure's composition is compared with the HRMS formula as well.

Flags (columns):
  name_flag      OPSIN gives a structure whose constitution differs from the mined one   ("name <-> drawing")
  hrms_flag      the composition of the mined structure differs from the HRMS formula   ("formula <-> HRMS")
Class (column `gc`), the order in which the reader route takes them:
  K  keep: SI name = drawn structure, and the HRMS does not contradict it (and, where the input carries a
     `flag_in_si` column, the flagged line is printed in the SI)
  S  correct: the SI name gives another structure and the HRMS agrees with it
  S? correct: the SI name differs and the drawn structure fails the HRMS, but the name structure is unverified
  F  the HRMS formula matches the drawing, no parsable name
  W  the drawing fails the HRMS, no usable name
  U  list not found in the SI / unresolved          X  no SI
Nothing is edited: S / S? / W records go to the readers (S1.3.3, S1.8).

    python name_hrms.py <block_match.csv> <out.csv> [--jar opsin-cli.jar]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from si_reading.block_match import MATCH_MIN, comp  # noqa: E402
from si_reading.opsin import opsin  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def flat(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def classify(c):
    """c: block_match rows with an `opsin` column (SMILES from the block name, '' when none)"""
    if "flag_in_si" not in c:
        c["flag_in_si"] = True
    c["opsin_flat"] = c.opsin.map(flat)
    c["drawn_flat"] = c.cansmi.map(flat)
    c["opsin_eq_drawn"] = np.where(c.opsin_flat.notna(), c.opsin_flat == c.drawn_flat, None)

    def ofc(r):
        if not r.opsin_flat or not isinstance(r.hrms_neutral, str):
            return None
        m = Chem.MolFromSmiles(r.opsin)
        return comp(CalcMolFormula(m)) == comp(r.hrms_neutral)

    c["opsin_eq_hrms"] = c.apply(ofc, axis=1)

    def cls(r):
        if not r.has_si:
            return "X no SI yet"
        if not (r.match >= MATCH_MIN):
            return "U list not found in SI"
        if r.opsin_eq_drawn is True and r.formula_drawn_eq_hrms is not False and r.flag_in_si:
            return "K keep: SI name = drawn structure, line printed"
        if r.opsin_eq_drawn is False and r.opsin_eq_hrms is True:
            return "S correct: SI name gives other structure, HRMS agrees"
        if r.opsin_eq_drawn is False and r.opsin_eq_hrms is None and r.formula_drawn_eq_hrms is False:
            return "S? correct: SI name differs, drawn fails HRMS, name unverified by HRMS"
        if r.formula_drawn_eq_hrms is True and r.opsin_flat is None:
            return "F formula matches drawn, no parsable name"
        if r.formula_drawn_eq_hrms is False:
            return "W drawn fails HRMS, no usable name"
        return "U unresolved"

    c["gc"] = c.apply(cls, axis=1)
    c["name_flag"] = c.opsin_eq_drawn == False  # noqa: E712
    c["hrms_flag"] = c.formula_drawn_eq_hrms == False  # noqa: E712
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matched", type=Path, help="block_match.py output")
    ap.add_argument("out", type=Path)
    ap.add_argument("--jar", help="OPSIN command-line jar (or $OPSIN_JAR)")
    a = ap.parse_args()
    c = pd.read_csv(a.matched)
    for k in ("match", "name", "hrms_neutral", "formula_drawn_eq_hrms"):
        if k not in c:
            c[k] = np.nan
    c["formula_drawn_eq_hrms"] = c.formula_drawn_eq_hrms.map({True: True, False: False, "True": True,
                                                              "False": False}).astype(object)
    c.loc[c.formula_drawn_eq_hrms.isna(), "formula_drawn_eq_hrms"] = None
    nm = c[(c.match >= MATCH_MIN) & c.name.notna()].name.map(lambda n: n.replace("\n", " ")).drop_duplicates().tolist()
    op = dict(zip(nm, opsin(nm, a.jar)))
    c["opsin"] = c.name.map(lambda n: op.get(str(n).replace("\n", " "), "") if isinstance(n, str) else "")
    c = classify(c)
    c.to_csv(a.out, index=False)
    print(f"records {len(c):,}; names sent to OPSIN {len(nm):,}")
    print(c.gc.value_counts().sort_index().to_string())
    print(f"flagged name <-> drawing: {int(c.name_flag.sum()):,}   formula <-> HRMS: {int(c.hrms_flag.sum()):,}")


if __name__ == "__main__":
    main()
