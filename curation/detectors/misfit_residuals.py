"""Per-carbon residuals of records under a model, for the misfit flag of complex_scan.py (SI S1.3.1, Table S1.3).

Each record's printed lines are assigned to the predicted carbon environments (RDKit canonical ranks without
tie-breaking; symmetry-equivalent carbons averaged) by the rectangular Hungarian assignment used in relabelling
(training/reassign_with_model.assign_record). Output: one row per assigned pair (doi, cansmi, rank, shift, pred, resid).

  python detectors/misfit_residuals.py <records.csv> <predictions.json> <out.csv> [--only <records subset.csv>]
predictions.json = simply2d/predict.py output for the structures; --only restricts to the (doi, cansmi) of a csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from reassign_with_model import assign_record  # noqa: E402

from common import lines  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def environments(smi, pred):
    m = Chem.MolFromSmiles(smi)
    p = pred.get(smi, {}).get("13C")
    if m is None or not p:
        return None
    rk = Chem.CanonicalRankAtoms(m, breakTies=False)
    g = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 6 and str(a.GetIdx()) in p:
            g.setdefault(rk[a.GetIdx()], []).append(p[str(a.GetIdx())])
    if not g:
        return None
    ranks = sorted(g)
    return np.array([np.mean(g[r]) for r in ranks]), ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("pred", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", type=Path, default=None)
    a = ap.parse_args()
    import json
    pred = json.load(open(a.pred))
    df = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"])
    if a.only:
        df = df.merge(pd.read_csv(a.only, usecols=["doi", "cansmi"]).drop_duplicates(), on=["doi", "cansmi"])
    cache, rows = {}, []
    for r in df.itertuples(index=False):
        if r.cansmi not in cache:
            cache[r.cansmi] = environments(r.cansmi, pred)
        e = cache[r.cansmi]
        obs = lines(r.shifts)
        if e is None or obs.size == 0:
            continue
        for rank, shift, pv, resid, _ in assign_record(e[0], e[1], obs):
            rows.append((r.doi, r.cansmi, rank, shift, round(pv, 3), round(resid, 3)))
    out = pd.DataFrame(rows, columns=["doi", "cansmi", "rank", "shift", "pred", "resid"])
    out.to_csv(a.out, index=False)
    print(f"records {len(df):,} | assigned pairs {len(out):,} | records scored {out[['doi', 'cansmi']].drop_duplicates().shape[0]:,}")


if __name__ == "__main__":
    main()
