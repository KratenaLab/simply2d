"""DP5 probabilities (DP5q quantile variant, dp5/analysis/dp5.py QuantileDP5ProbabilityCalculator) for published vs
proposed structure of each panel, from the per-conformer 99-quantile output saved by run_dp5q_cases.py.

Per conformer and carbon: normal (mu, sigma) fitted to the 99 quantiles (curve_fit of norm.cdf, as DP5), atom
probability p = |1 - 2 cdf(exp)|; Boltzmann-weighted; atom score 1 - p; molecule = geometric mean (1e-6 offset), no
rescaling -- exactly their QuantileDP5ProbabilityCalculator path. Experimental value per carbon: the pairing of
cases_assigned.panel_rows (P line on the carbon the P authors assign; on the proposed structure the carbon carrying the
rank-matched R line, panel F by locant). Where no assignment is published for the proposed compound (D, H), both
structures use the assignment-free Hungarian pairing of common.fit instead (flagged). Topologically equivalent carbons
get their class-mean probability. The DP5 workflow's own peak assignment step is NOT run.
Also the relative (DP4-style) share P_R / (P_P + P_R).

  python dp5_probs.py   (dp5q_env) -> dp5_probs.csv, dp5_probs.md
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm
from rdkit import Chem

HERE = Path.cwd()                                              # inputs and outputs: the working folder
REV = str(Path(__file__).resolve().parents[1])                    # benchmarks/revisions
DATA = Path(os.environ.get("SIMPLY2D_DATA", "data"))           # the data folder of the data record
sys.path.insert(0, REV)
from cases_assigned import panel_rows   # noqa: E402
from common import classes, fit, lines_of  # noqa: E402

Z = np.load(HERE / "dp5q_quantiles.npz")
SMIS = list(Z["smiles"]); QS = Z["quantiles"]


def atom_prob(smi, a, x):
    """1 - Boltzmann-weighted |1 - 2 cdf(x)| of carbon a"""
    i = SMIS.index(smi)
    q, pop, idx = Z[f"q{i}"], Z[f"pop{i}"], list(Z[f"idx{i}"])
    k = idx.index(a)
    d = len(QS)
    ps = []
    for c in range(q.shape[0]):
        qq = q[c, k]
        mu, sg = curve_fit(norm.cdf, qq, QS, p0=[qq[d // 2], (qq[d * 2 // 3] - qq[d // 3]) / 2])[0]
        ps.append(abs(1 - 2 * norm.cdf(x, mu, sg)))
    return 1 - float(np.dot(pop, ps))


def mol_prob(smi, exp):
    """exp [(carbons of one topological class, line)] -> geometric mean of the class-mean atom scores"""
    arr = np.array([np.mean([atom_prob(smi, a, x) for a in cl]) for cl, x in exp])
    return float(np.exp(np.log(arr + 1e-6).mean())), len(arr)


def assigned_exp(C, A, L, p):
    """[(class atoms, line)] for P and R from panel_rows' pairing, recovered by predicting each carbon's own index"""
    g = C[C.panel == p]
    P, R = g[g.role == "P"].iloc[0], g[g.role == "R"].iloc[0]
    pred = {}
    for s in (P.smiles, R.smiles):
        m = Chem.MolFromSmiles(s)
        pred[(P.solvent, s)] = np.arange(m.GetNumAtoms(), dtype=float) * 1000.0  # class mean -> mean index * 1000
    T = panel_rows(C, A, pred, L, p)

    def back(s, v):
        m = Chem.MolFromSmiles(s)
        for cl in classes(m).values():
            if abs(np.mean(cl) * 1000 - v) < 1e-6:
                return tuple(cl)
        raise KeyError(v)
    ep, er = [], []
    for r in T.itertuples():
        ep.append((back(P.smiles, r.pred_published), r.value))
        if r.pred_proposed == r.pred_proposed:
            er.append((back(R.smiles, r.pred_proposed), r.value))
    return ep, er, not np.isfinite(T.pred_proposed).any()


def af_exp(smi, lines, solv_pred):
    _, pairs = fit(smi, lines, solv_pred, merge=False, tiebreak=False)
    return [((a,), lines[i]) for i, a, _ in pairs]


def main():
    C = pd.read_csv(DATA / "revisions/cases.csv", dtype=str, keep_default_na=False)
    A = pd.read_csv(DATA / "revisions/case_assignments.csv", dtype=str, keep_default_na=False)
    L = pd.read_csv(DATA / "revisions/serratenediol_locants.csv", dtype=str, keep_default_na=False)
    import json
    med = {s: v["13C"] for s, v in json.load(open(HERE / "dp5q.json")).items()}

    def arr(s):
        m = Chem.MolFromSmiles(s); a = np.full(m.GetNumAtoms(), np.nan)
        for k, v in med[s].items():
            a[int(k)] = v
        return a
    rows = []
    for p in "ABCDEFGH":
        g = C[C.panel == p]
        P, R = g[g.role == "P"].iloc[0], g[g.role == "R"].iloc[0]
        ep, er, no_r = assigned_exp(C, A, L, p)
        mode = "authors' assignment"
        if no_r:
            lines = lines_of(P.c13)
            ep = af_exp(P.smiles, lines, arr(P.smiles)); er = af_exp(R.smiles, lines, arr(R.smiles))
            mode = "assignment-free pairing (no assignment for proposed)"
        pp, npn = mol_prob(P.smiles, ep)
        pr, nr = mol_prob(R.smiles, er)
        rows.append(dict(panel=p, dp5_published=pp, dp5_proposed=pr, share_proposed=pr / (pp + pr) if pp + pr > 0 else np.nan,
                         n_carbons_published=npn, n_carbons_proposed=nr, mode=mode))
    D = pd.DataFrame(rows)
    D.to_csv(HERE / "dp5_probs.csv", index=False)
    md = ["## DP5q probabilities (quantile DP5, absolute per structure; share = P_R / (P_P + P_R))", "",
          "| panel | DP5 published | DP5 proposed | share proposed | carbons P / R | pairing |", "|---|---:|---:|---:|---|---|"]
    for r in D.itertuples():
        md.append(f"| {r.panel} | {r.dp5_published:.3g} | {r.dp5_proposed:.3g} | {r.share_proposed:.3f} | "
                  f"{r.n_carbons_published} / {r.n_carbons_proposed} | {r.mode} |")
    (HERE / "dp5_probs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
