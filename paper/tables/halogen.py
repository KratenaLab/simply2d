"""SI Tables S6.5 and S6.6: carbon bonded to iodine, bromine or chlorine in OL500 + NP400, every per-atom model.
Experimental shift of the carbon: NP400 = its assigned shift; OL500 (unassigned) = the printed line that the carbon's
environment receives when the consensus prediction (per atom, the median over all models that predict the compound) is
matched to the printed lines by the OL500 rule of benchmarks/score.py (Hungarian, printed ranges as intervals). Every
model is scored against the same line; no single model sets the reference. Error = prediction - experiment.

  python halogen.py <data folder> [<output folder>]   -> halogen.md, halogen_sites.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from score import environments, load_predictions, parse_lines  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

MODELS = ["simply2d", "csp5", "nmrnet", "nmrnetpp", "cascade2", "cascade2_nogp", "sgnn2022", "hose",
          "cascade1", "dp5q", "tlafe", "respredict", "magnet"]


def matched_line(lines, groups, pred, target):
    """line (or nearest end of a printed range) matched to the environment containing atom `target`"""
    lo = np.array([l for l, _ in lines]); hi = np.array([h for _, h in lines])
    pv = np.array([float(np.mean([pred[k] for k in g])) for g in groups])
    cost = np.maximum(0, np.maximum(lo[:, None] - pv[None, :], pv[None, :] - hi[:, None]))
    tb = 1e-9 * (((lo + hi) / 2)[:, None] - pv[None, :]) ** 2
    ri, ci = linear_sum_assignment(cost + tb)
    g = next(n for n, grp in enumerate(groups) if target in grp)
    hit = [r for r, c in zip(ri, ci) if c == g]
    if not hit:
        return None                                   # more environments than lines: this carbon got no line
    l, h = lines[hit[0]]
    return float(min(max(pv[g], l), h))               # inside a printed range: the point of the range nearest the consensus


def sites(data):
    rows = []
    B = pd.read_csv(data / "benchmarks/OL500_13C.csv", dtype=str, keep_default_na=False)
    for r in B.itertuples():
        m = Chem.MolFromSmiles(r.smiles)
        for a in m.GetAtoms():
            x = [n.GetSymbol() for n in a.GetNeighbors() if n.GetSymbol() in ("Cl", "Br", "I")]
            if a.GetSymbol() == "C" and x:
                rows.append(dict(set="OL500", id=r.id, atom=a.GetIdx(), site="C–" + x[0], exp=np.nan))
    N = pd.read_csv(data / "benchmarks/NP400.csv", dtype=str, keep_default_na=False)
    for r in N.itertuples():
        m = Chem.MolFromSmiles(r.smiles)
        for k, v in json.loads(r.assigned).items():
            x = [n.GetSymbol() for n in m.GetAtomWithIdx(int(k)).GetNeighbors() if n.GetSymbol() in ("Cl", "Br", "I")]
            if x: rows.append(dict(set="NP400", id=r.id, atom=int(k), site="C–" + x[0], exp=float(v)))
    X = pd.DataFrame(rows)
    P = {(st, mdl): load_predictions(f) for mdl in MODELS for st in ("OL500", "NP400")
         if (f := data / "predictions" / st / f"{mdl}.jsonl").exists()}
    for mdl in MODELS:
        X[mdl] = [P.get((st, mdl), {}).get(i, {}).get("c13", {}).get(str(a)) for st, i, a in zip(X.set, X.id, X.atom)]
    ol = B.set_index("id"); exp = {}
    for i in X[X.set == "OL500"].id.unique():
        r = ol.loc[i]; m = Chem.MolFromSmiles(r.smiles)
        carbons = [b.GetIdx() for b in m.GetAtoms() if b.GetSymbol() == "C"]
        preds = [P[("OL500", mdl)][i]["c13"] for mdl in MODELS if ("OL500", mdl) in P and i in P[("OL500", mdl)]]
        preds = [p for p in preds if all(p.get(str(c)) is not None for c in carbons)]
        cons = {c: float(np.median([float(p[str(c)]) for p in preds])) for c in carbons}
        split = {int(t) for t in str(r.split_atoms).split(",") if t.strip()}
        for a in X[(X.set == "OL500") & (X.id == i)].atom:
            exp[(i, a)] = matched_line(parse_lines(r.c13_list), environments(m, split), cons, a)
    X["exp"] = [e if st == "NP400" else (np.nan if exp.get((i, a)) is None else exp[(i, a)])
                for st, i, a, e in zip(X.set, X.id, X.atom, X.exp)]
    return X


def main(data, out):
    names = json.load(open(Path(__file__).resolve().parents[2] / "benchmarks/models.json", encoding="utf-8"))
    X = sites(data); X.to_csv(out / "halogen_sites.csv", index=False)
    L = ["# Carbon bonded to a halogen, OL500 + NP400 (MAE and median signed error, ppm)", ""]
    for site in ["C–I", "C–Br", "C–Cl"]:
        Y = X[X.site == site]
        L += [f"## {site}: {len(Y)} sites (OL500 {(Y.set == 'OL500').sum()}, NP400 {(Y.set == 'NP400').sum()})", "",
              "| model | n | MAE | median signed error |", "|---|---:|---:|---:|"]
        for mdl in MODELS:
            e = (pd.to_numeric(Y[mdl]) - Y.exp).dropna()
            L.append(f"| {names[mdl]} | {len(e)} | {e.abs().mean():.1f} | {e.median():+.1f} |" if len(e) else f"| {names[mdl]} | 0 | – | – |")
        L.append("")
    md = "\n".join(L); (out / "halogen.md").write_text(md, encoding="utf-8"); sys.stdout.reconfigure(encoding="utf-8"); print(md)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("."))
