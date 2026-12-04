"""Detector: a record that disagrees with independent records of the same molecule (SI S1.3.1, Table S1.3, "replicates").
No model.

Records of one canonical SMILES with >= --min-peaks lines are compared pairwise (at most --max-k records sampled per
molecule, seed 0). Distance = mean of both directions of the mean nearest-line distance, so a missing line costs
nothing. With >= 3 records, a record is an "outlier" when its median distance to the others is >= --differ ppm while
the others agree among themselves within --agree ppm (median pairwise distance); with 2 records a large distance is
only "pair_disagrees". On a molecule without sp3 or alkyne carbons (and without an upfield exemption), a line below
--sp2-floor that a sibling does not have marks the record "chemistry_decided". Each row records the number of siblings
in the same solvent and from other papers, which the review selection uses.

  python detectors/replicates.py <records.csv> <out.csv> [--min-peaks 4 --max-k 12 --agree 0.5 --differ 3.0]
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from common import lines, one_way, upfield_is_ordinary

SP3 = Chem.MolFromSmarts("[CX4]")
ALKYNE = Chem.MolFromSmarts("[CX2]#[CX2]")


def sp2_only(smi, cache={}):
    if smi not in cache:
        m = Chem.MolFromSmiles(smi)
        cache[smi] = bool(m is not None and not m.HasSubstructMatch(SP3) and not m.HasSubstructMatch(ALKYNE)
                          and any(a.GetSymbol() == "C" for a in m.GetAtoms()) and not upfield_is_ordinary(smi))
    return cache[smi]


def disagree(a, b):
    return np.nan if a.size == 0 or b.size == 0 else 0.5 * (one_way(a, b) + one_way(b, a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-peaks", type=int, default=4)
    ap.add_argument("--max-k", type=int, default=12)
    ap.add_argument("--agree", type=float, default=0.5)
    ap.add_argument("--differ", type=float, default=3.0)
    ap.add_argument("--sp2-floor", type=float, default=90.0)
    a = ap.parse_args()
    df = pd.read_csv(a.records, usecols=["doi", "cansmi", "solvent", "shifts"])
    df["doi"], df["solvent"] = df.doi.astype(str), df.solvent.astype(str)
    df = df[df.groupby("cansmi")["doi"].transform("size") >= 2]
    rng = np.random.default_rng(0)
    rows = []
    for smi, g in df.groupby("cansmi", sort=False):
        if len(g) > a.max_k:
            g = g.iloc[rng.choice(len(g), a.max_k, replace=False)]
        rec = [(r.doi, r.solvent, lines(r.shifts)) for r in g.itertuples(index=False)]
        rec = [r for r in rec if r[2].size >= a.min_peaks]
        k = len(rec)
        if k < 2:
            continue
        forb = sp2_only(smi)
        n_imp = [int((r[2] < a.sp2_floor).sum()) if forb else 0 for r in rec]
        D = np.full((k, k), np.nan)
        for i, j in combinations(range(k), 2):
            D[i, j] = D[j, i] = disagree(rec[i][2], rec[j][2])
        for i in range(k):
            others = [j for j in range(k) if j != i]
            d_i = float(np.nanmedian(D[i, others]))
            sib = float(np.nanmedian(D[np.ix_(others, others)][np.triu_indices(len(others), 1)])) if k >= 3 else np.nan
            verdict = ("chemistry_decided" if n_imp[i] > 0 and any(n_imp[j] == 0 for j in others)
                       else "outlier" if k >= 3 and d_i >= a.differ and sib <= a.agree
                       else "pair_disagrees" if k == 2 and d_i >= a.differ else "consistent")
            rows.append(dict(cansmi=smi, doi=rec[i][0], solvent=rec[i][1], k=k, d_to_siblings=round(d_i, 3),
                             sibling_agreement=round(sib, 3) if k >= 3 else np.nan,
                             n_same_solvent=sum(rec[j][1] == rec[i][1] for j in others),
                             n_other_papers=len({rec[j][0] for j in others} - {rec[i][0]}),
                             n_impossible=n_imp[i], verdict=verdict,
                             shifts=";".join(f"{x:g}" for x in rec[i][2])))
    out = pd.DataFrame(rows).sort_values("d_to_siblings", ascending=False, kind="stable")
    out.to_csv(a.out, index=False)
    print(f"molecules with >= 2 records {out.cansmi.nunique():,} | records compared {len(out):,} | verdicts",
          out.verdict.value_counts().to_dict())


if __name__ == "__main__":
    main()
