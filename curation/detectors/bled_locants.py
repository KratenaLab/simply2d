"""Detector: the next compound's number mined as a final "line" (SI S1.3.1, Table S1.3, "bled locants").

A line is flagged when it is one of the last two entries of the list, printed without decimals, 0 < value < 10 ppm,
at least --min-orphan ppm from every predicted carbon of the structure (simply2d/predict.py output), and the structure
has no element or ring that makes a carbon below 10 ppm ordinary (Si, Ge, Sn, Pb, Hg, B, I, metals, cyclopropane).
The model is used only for this orphan test.

  python detectors/bled_locants.py <records.csv> <predictions.json> <out.csv> [--min-orphan 10]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_carbon_predictions, upfield_is_ordinary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("pred", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-orphan", type=float, default=10.0)
    a = ap.parse_args()
    df = pd.read_csv(a.records, usecols=["doi", "cansmi", "solvent", "shifts"])
    env = load_carbon_predictions(a.pred)
    rows = []
    for r in df.itertuples(index=False):
        e = env.get(r.cansmi)
        toks = [t for t in str(r.shifts).split(";") if t not in ("", "nan")]
        if e is None or e.size == 0 or not toks or upfield_is_ordinary(r.cansmi):
            continue
        for i in range(max(0, len(toks) - 2), len(toks)):
            tok = toks[i]
            p = float(tok)
            bare = "." not in tok or tok.endswith(".")
            if bare and "-" not in tok and 0 < p < 10 and float(np.min(np.abs(e - p))) >= a.min_orphan:
                rows.append(dict(doi=r.doi, cansmi=r.cansmi, solvent=r.solvent, line=p, position=i + 1,
                                 n_lines=len(toks), nearest_carbon=round(float(np.min(np.abs(e - p))), 1),
                                 shifts=r.shifts))
    out = pd.DataFrame(rows, columns=["doi", "cansmi", "solvent", "line", "position", "n_lines", "nearest_carbon",
                                      "shifts"])
    out.to_csv(a.out, index=False)
    print(f"records {len(df):,} | bled locants {len(out):,} in {out.doi.nunique():,} papers")


if __name__ == "__main__":
    main()
