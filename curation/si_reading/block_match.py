"""Match corpus records to their SI compound blocks (SI S1.3.1 Table S1.3, "name <-> drawing" and "formula <-> HRMS").

For every record (doi, cansmi, shifts) whose paper has an extracted SI (extract_si.py JSON), the block whose 13C list
agrees best with the record's list is taken. Agreement of a block = min(fraction of record lines with a block line
within TOL, fraction of block lines with a record line within TOL); a record counts as matched at score >= 0.8
(`MATCH_MIN`, applied by detectors/name_hrms.py). The matched block gives the compound name, label, page and the
HRMS neutral formula, and the elemental composition of the drawn structure is compared with that formula.

`contained` is the stricter multiset test used where a list must be the printed one verbatim (every record line has
its own partner in the block within 0.06 ppm).

    python block_match.py <records.csv> <si_index.csv> <blocks_dir> <out.csv> [--tol 0.11]

records.csv: doi, cansmi, shifts (';'-separated). si_index.csv: doi, pdf (path or file name of each SI PDF; a paper
may have several). blocks_dir: the <pdf stem>.json files written by extract_si.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from molmass import Formula
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

TOL = 0.11          # ppm, line agreement for the block score
MATCH_MIN = 0.8     # a block with score >= this is the record's block
CONTAIN_TOL = 0.06  # ppm, verbatim containment


def lines(s):
    return np.array([float(x) for x in str(s).split(";") if x.strip()])


def comp(f):
    """element -> count of a formula string, None when it does not parse (charged formulas included)"""
    try:
        return {k: v.count for k, v in Formula(f).composition().items()}
    except Exception:
        return None


def drawn_comp(smi):
    m = Chem.MolFromSmiles(smi)
    return comp(CalcMolFormula(m)) if m else None


def score(rec, blk, tol=TOL):
    """min(fraction of rec within tol of blk, fraction of blk within tol of rec)"""
    a = (np.abs(rec[:, None] - blk[None, :]).min(1) <= tol).mean()
    b = (np.abs(blk[:, None] - rec[None, :]).min(1) <= tol).mean()
    return min(a, b)


def contained(rec, blk, tol=CONTAIN_TOL):
    """every record value has its own partner in the block (multiset, greedy on sorted values)"""
    rec, blk = np.sort(rec), np.sort(blk)
    if len(rec) > len(blk):
        return False
    used = np.zeros(len(blk), bool)
    for v in rec:
        k = np.where(~used & (np.abs(blk - v) <= tol))[0]
        if not len(k):
            return False
        used[k[0]] = True
    return True


def load_blocks(si_index, blocks_dir):
    """doi -> list of extracted blocks (each tagged with its SI file name)"""
    ix = pd.read_csv(si_index, dtype=str).dropna(subset=["doi", "pdf"])
    out = {}
    for doi, g in ix.groupby("doi"):
        B = []
        for p in g.pdf:
            j = Path(blocks_dir) / (Path(p).stem + ".json")
            if j.exists():
                B += [dict(b, _si=Path(p).name) for b in json.load(open(j, encoding="utf-8"))]
        out[doi] = B
    return out


def match_record(doi, cansmi, shifts, blocks, tol=TOL):
    o = dict(has_si=doi in blocks)
    S = lines(shifts)
    best = None
    for b in blocks.get(doi, []):
        pk = np.array([p["v"] for p in b.get("nmr", {}).get("13C", {}).get("peaks", [])])
        if not len(pk) or not len(S):
            continue
        sc = score(S, pk, tol)
        if best is None or sc > best[0]:
            best = (sc, b)
    if best:
        sc, b = best
        o.update(match=sc, si=b["_si"], page=b.get("page"), label=b.get("label"), name=b.get("name"))
        h = b.get("hrms") or {}
        o.update(hrms_neutral=h.get("neutral"), hrms_status=h.get("formula_status"),
                 hrms_raw=(h.get("raw") or "")[:160])
        dc = drawn_comp(cansmi)
        hc = comp(h["neutral"]) if h.get("neutral") else None
        o["drawn_formula"] = CalcMolFormula(Chem.MolFromSmiles(cansmi)) if dc else None
        o["formula_drawn_eq_hrms"] = (dc == hc) if (dc and hc) else None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("si_index", type=Path)
    ap.add_argument("blocks_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tol", type=float, default=TOL)
    a = ap.parse_args()
    rec = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"])
    blocks = load_blocks(a.si_index, a.blocks_dir)
    rows = [dict(doi=r.doi, cansmi=r.cansmi, shifts=r.shifts, **match_record(r.doi, r.cansmi, r.shifts, blocks, a.tol))
            for r in rec.itertuples()]
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    m = R.get("match", pd.Series(dtype=float))
    print(f"records {len(R):,}; with SI blocks {int(R.has_si.sum()):,}; block matched >= {MATCH_MIN} "
          f"{int((m >= MATCH_MIN).sum()):,}")
    if "formula_drawn_eq_hrms" in R:
        f = R.formula_drawn_eq_hrms
        print(f"HRMS formula = drawn: {int((f == True).sum()):,}   != drawn: {int((f == False).sum()):,}   "  # noqa: E712
              f"no HRMS formula (matched): {int(((m >= MATCH_MIN) & f.isna()).sum()):,}")


if __name__ == "__main__":
    main()
