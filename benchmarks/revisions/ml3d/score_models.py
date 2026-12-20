"""Score other 13C predictors on the Figure 6 revision cases with the SAME scorers as Simply2D
(code-release/repo/benchmarks/revisions: cases_assigned.panel_rows = per-carbon MAE with the authors' assignments,
primary; cases.per_panel = assignment-free MAE, secondary). Nothing under code-release is modified; the scorer modules
are imported from there.

Each model's predictions are a json {smiles: {atom index: ppm}} (or DP5q's {smiles: {"13C": {...}}}) with atom indices of
Chem.MolFromSmiles(smiles). They are loaded into pred[(solvent, smiles)] -> per-heavy-atom array (NaN on non-carbons).
For a solvent-aware model a second json with solvent-specific predictions can be given; it is used for the keys whose
solvent it covers (mapping SOLV_OF below), the general file otherwise.

  python score_models.py <label> <general.json> [<solvent.json> <solvent,solvent,...>]
  -> scores_<label>.csv (per panel), rows_<label>.csv (per carbon)
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

REV = Path(__file__).resolve().parents[1]                     # benchmarks/revisions
DATA = Path(os.environ.get("SIMPLY2D_DATA", "data"))           # the data folder of the data record
sys.path.insert(0, str(REV))
from cases import PANELS, per_panel          # noqa: E402
from cases_assigned import panel_rows         # noqa: E402

HERE = Path.cwd()                                              # inputs and outputs: the working folder


def load(f):
    d = json.load(open(f))
    return {s: (v["13C"] if "13C" in v else v) for s, v in d.items()}


def arr(smi, d):
    m = Chem.MolFromSmiles(smi)
    a = np.full(m.GetNumAtoms(), np.nan)
    for k, v in d.items():
        a[int(k)] = float(v)
    miss = [x.GetIdx() for x in m.GetAtoms() if x.GetSymbol() == "C" and np.isnan(a[x.GetIdx()])]
    if miss:
        raise KeyError(f"{smi}: no prediction for carbons {miss}")
    return a


def build(C, gen, solv=None, solv_keys=()):
    pred, src = {}, {}
    keys = set()
    for p, g in C.groupby("panel"):
        ps = g[g.role == "P"].solvent.iloc[0]
        keys |= {(ps, s) for s in g.smiles}
        keys |= {(r.solvent, r.smiles) for r in g[(g.role == "R") & (g.c13 != "")].itertuples()}
    for sv, s in keys:
        use = solv if (solv is not None and sv in solv_keys and s in solv) else gen
        if s not in use:
            continue
        pred[(sv, s)] = arr(s, use[s]); src[(sv, s)] = "solvent" if use is solv else "general"
    return pred, src


def score(label, gen, solv=None, solv_keys=()):
    C = pd.read_csv(DATA / "revisions/cases.csv", dtype=str, keep_default_na=False)
    A = pd.read_csv(DATA / "revisions/case_assignments.csv", dtype=str, keep_default_na=False)
    L = pd.read_csv(DATA / "revisions/serratenediol_locants.csv", dtype=str, keep_default_na=False)
    pred, src = build(C, gen, solv, solv_keys)
    # per_panel needs every structure; drop panels with a missing structure and report them
    out, rows = [], []
    for p in PANELS:
        g = C[C.panel == p]
        P = g[g.role == "P"].iloc[0]
        need = [(P.solvent, s) for s in g[g.role.isin(["P", "R"])].smiles]
        if any(k not in pred for k in need):
            out.append(dict(panel=p, status="missing prediction"))
            continue
        gp = g[g.role.isin(["P", "R"]) | g.smiles.apply(lambda s: (P.solvent, s) in pred)]
        gp = gp[gp.apply(lambda r: r.role != "R" or not r.c13 or (r.solvent, r.smiles) in pred, axis=1)]
        S = per_panel(gp, pred)
        T = panel_rows(C, A, pred, L, p)
        rows.append(T.assign(model=label))
        ep, er = T.err_published.abs(), T.err_proposed.abs()
        fp = S[S.role == "P"].mae.iloc[0]; fr = S[S.role == "R"].mae.iloc[0]
        d = dict(panel=p, status="ok", published=P["name"], proposed=g[g.role == "R"].name.iloc[0],
                 solvent_scored=P.solvent, model_solvent=src[(P.solvent, P.smiles)],
                 pc_pub=ep.mean(), pc_prop=er.mean() if er.notna().any() else np.nan,
                 pc_prop_is_af=not er.notna().any(), max_pub=ep.max(), max_prop=er.max() if er.notna().any() else np.nan,
                 af_pub=fp, af_prop=fr)
        for r in S[S.role == "A"].itertuples():
            d[f"af_alt:{r.name}"] = r.mae
        out.append(d)
    S = pd.DataFrame(out)
    S.insert(0, "model", label)
    S.to_csv(HERE / f"scores_{label}.csv", index=False)
    if rows:
        pd.concat(rows).to_csv(HERE / f"rows_{label}.csv", index=False)
    return S


if __name__ == "__main__":
    a = sys.argv[1:]
    gen = load(a[1])
    solv = load(a[2]) if len(a) > 2 else None
    keys = tuple(a[3].split(",")) if len(a) > 3 else ()
    S = score(a[0], gen, solv, keys)
    pd.set_option("display.width", 250)
    print(S.to_string())
