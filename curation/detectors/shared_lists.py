"""Detector: one printed 13C list attached to two or more structures of the same paper (SI S1.3.1, Table S1.3,
"shared list"). Model-free; a model only ranks the candidates.

Lists are compared as sorted multisets at 0.01 ppm. A group = records of one DOI with the same list (>= --min-peaks
lines) but different structures. Groups whose structures differ in molecular formula are mis-pairings (at most one
structure owns the list); same-formula groups (tautomers, salts, stereo written on one copy only) are reported but never
proposed for removal. The coincidence rate is measured on every run by permuting the DOI labels (--perm draws): at
>= 8 lines it is zero.
With --pred (simply2d/predict.py output for the structures involved), each candidate gets the fit of the list (mean
distance of every printed line to the nearest predicted carbon). A group is "decided" when the best structure fits
within --fit-good and the runner-up is worse by at least --fit-gap, "neither_fits" when both exceed --fit-good, else
"ambiguous" (a human decides). `loser_has_replicate` says whether the losing molecule has a record in another paper.

  python detectors/shared_lists.py <records.csv> <out.csv> [--pred predictions.json] [--min-peaks 8 --perm 5]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")


def norm_list(s, dp=2):
    try:
        v = sorted(round(float(x), dp) for x in str(s).split(";") if x != "")
    except ValueError:
        return None
    return ";".join(f"{x:g}" for x in v) if v else None


def formula(smi):
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else None


def carbon_shifts(pred, smi):
    m = Chem.MolFromSmiles(smi)
    p = pred.get(smi, {}).get("13C")
    if m is None or not p:
        return None
    return np.sort(np.array([p[str(a.GetIdx())] for a in m.GetAtoms() if a.GetAtomicNum() == 6 and str(a.GetIdx()) in p]))


def fit_to(obs, env):
    """Mean distance from each printed line to its nearest predicted carbon (a missing carbon costs nothing)."""
    if env is None or env.size == 0 or obs.size == 0:
        return float("nan")
    j = np.searchsorted(env, obs)
    lo, hi = env[np.clip(j - 1, 0, env.size - 1)], env[np.clip(j, 0, env.size - 1)]
    return float(np.minimum(np.abs(obs - lo), np.abs(obs - hi)).mean())


def n_groups(doi, key, smi):
    g = pd.DataFrame({"doi": doi, "key": key, "s": smi}).groupby(["doi", "key"])["s"].nunique()
    return int((g > 1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--min-peaks", type=int, default=8)
    ap.add_argument("--perm", type=int, default=5)
    ap.add_argument("--fit-good", type=float, default=2.5)
    ap.add_argument("--fit-gap", type=float, default=4.0)
    a = ap.parse_args()

    df = pd.read_csv(a.records, usecols=["doi", "cansmi", "n_peaks", "shifts"])
    df["key"] = [norm_list(s) for s in df.shifts]
    df = df[df.key.notna()].reset_index(drop=True)
    sub = df[df.n_peaks >= a.min_peaks]
    obs = n_groups(sub.doi.to_numpy(), sub.key.to_numpy(), sub.cansmi.to_numpy())
    rng = np.random.default_rng(0)
    nulls = [n_groups(rng.permutation(df.doi.to_numpy())[df.n_peaks.to_numpy() >= a.min_peaks],
                      sub.key.to_numpy(), sub.cansmi.to_numpy()) for _ in range(a.perm)]
    print(f"records {len(df):,} | shared-list groups (>= {a.min_peaks} lines) {obs:,} | "
          f"DOI-permuted null {nulls}")

    g = sub.groupby(["doi", "key"])["cansmi"].nunique()
    rows = sub.merge(g[g > 1].rename("k").reset_index(), on=["doi", "key"])
    form = {s: formula(s) for s in rows.cansmi.unique()}
    rows = rows.assign(formula=rows.cansmi.map(form))
    pred = json.load(open(a.pred)) if a.pred else {}
    dois_per_mol = df.groupby("cansmi")["doi"].nunique()

    out = []
    for (doi, key), mem in rows.groupby(["doi", "key"], sort=True):
        mem = mem.drop_duplicates("cansmi")
        lines = np.array([float(x) for x in key.split(";")])
        cand = sorted(((fit_to(lines, carbon_shifts(pred, s)), s, f) for s, f in zip(mem.cansmi, mem.formula)),
                      key=lambda c: (not np.isfinite(c[0]), c[0] if np.isfinite(c[0]) else 0.0))   # unscored last
        finite = [c for c in cand if np.isfinite(c[0])]
        verdict, best, second = "unscored", None, None
        if len(finite) >= 2:
            best, second = finite[0], finite[1]
            if best[0] > a.fit_good and second[0] > a.fit_good:
                verdict = "neither_fits"
            elif best[0] <= a.fit_good and second[0] - best[0] >= a.fit_gap:
                verdict = "decided"
            else:
                verdict = "ambiguous"
        loser = second if verdict == "decided" else None
        out.append(dict(doi=doi, shape="diff_formula" if mem.formula.nunique() > 1 else "same_formula",
                        verdict=verdict, n_struct=len(mem), n_peaks=len(lines),
                        best_fit=best[0] if best else np.nan, second_fit=second[0] if second else np.nan,
                        owner=best[1] if best else "", loser=loser[1] if loser else "",
                        loser_has_replicate=bool(loser and dois_per_mol.get(loser[1], 0) > 1),
                        structures="|".join(c[1] for c in cand), shifts=key))
    res = pd.DataFrame(out)
    res.to_csv(a.out, index=False)
    d = res[res["shape"] == "diff_formula"]
    print(f"groups {len(res):,} (diff_formula {len(d):,}, same_formula {len(res) - len(d):,}); "
          f"records in diff_formula groups {int(d.n_struct.sum()):,}")
    if a.pred:
        print("diff_formula verdicts:", d.verdict.value_counts().to_dict())


if __name__ == "__main__":
    main()
