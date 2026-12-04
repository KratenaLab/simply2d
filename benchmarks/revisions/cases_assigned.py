"""Simply2D on the Figure 6 cases with the authors' own carbon assignments (SI S8.2, Table S8.1 per-carbon columns).

data/revisions/case_assignments.csv gives, per panel, every carbon of the published structure (role P) with the line its
authors assign to it, and every carbon of the proposed structure (role R) with the line assigned in the paper on that
compound (atom = RDKit index in the cases.csv SMILES).
  per-carbon MAE, published   each P line against the Simply2D prediction of the carbon the P authors assign it to
  per-carbon MAE, proposed    each P line carried onto the carbon of the proposed structure that carries the matching R
                              line (P and R carbons paired by rank of their lines; panel F by locant,
                              data/revisions/serratenediol_locants.csv), against the prediction there
Predictions: the same checkpoint, solvent and prediction files as cases.py (the P list's solvent); carbons that are
topologically equivalent get their mean prediction, as in the assignment-free scorer.

  python cases_assigned.py <checkpoint.pt> <data folder> <work folder> [<output folder>]
  -> cases_assigned.md, cases_assigned.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from cases import PANELS, run, per_panel
from common import classes


def class_mean(smiles, pred):
    m = Chem.MolFromSmiles(smiles)
    out = {}
    for g in classes(m).values():
        v = float(np.mean([pred[i] for i in g]))
        for i in g:
            out[i] = v
    return out


def panel_rows(C, A, pred, L, p):
    g = C[C.panel == p]
    P, R = g[g.role == "P"].iloc[0], g[g.role == "R"].iloc[0]
    pp = class_mean(P.smiles, pred[(P.solvent, P.smiles)])
    pr = class_mean(R.smiles, pred[(P.solvent, R.smiles)])
    ap = A[(A.panel == p) & (A.role == "P")].copy()
    ar = A[(A.panel == p) & (A.role == "R")].copy()
    ap["v"] = ap.value.astype(float); ar["v"] = ar.value.astype(float)
    rows = []
    if p == "F":    # by locant: 1990 label of each line -> sophoradiol locant with the paired value
        m = L[(L.locant != "") & (L.value_1990 != "")]
        for r in m.itertuples():
            a = ap[(ap.v == float(r.value_1990)) & (ap.locant == r.label_1990)]
            b = ar[ar.locant == f"C-{r.locant}"]
            if len(a) != 1 or len(b) != 1:
                raise SystemExit(f"F: no unique row for {r.locant} / {r.label_1990} {r.value_1990}")
            rows.append((float(r.value_1990), a.locant.iloc[0], int(a.atom.iloc[0]), b.locant.iloc[0], int(b.atom.iloc[0]), float(r.sophoradiol_pyd5)))
    else:           # one row per carbon on both sides, paired by rank of their lines
        a = ap.sort_values("v", ascending=False, kind="stable")
        b = ar.sort_values("v", ascending=False, kind="stable") if len(ar) else None
        for k, r in enumerate(a.itertuples()):
            if b is not None and k < len(b):
                rb = b.iloc[k]; rows.append((r.v, r.locant, int(r.atom), rb.locant, int(rb.atom), rb.v))
            else:
                rows.append((r.v, r.locant, int(r.atom), "", None, np.nan))
    out = []
    for v, lp, at_p, lr, at_r, vr in rows:
        out.append(dict(panel=p, value=v, value_proposed=vr, locant_published=lp, pred_published=pp[at_p], err_published=v - pp[at_p],
                        locant_proposed=lr, pred_proposed=pr[at_r] if at_r is not None else np.nan,
                        err_proposed=v - pr[at_r] if at_r is not None else np.nan))
    return pd.DataFrame(out)


def main():
    ckpt, data, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    outdir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(".")
    C, pred = run(ckpt, data, work)
    A = pd.read_csv(data / "revisions/case_assignments.csv", dtype=str, keep_default_na=False)
    L = pd.read_csv(data / "revisions/serratenediol_locants.csv", dtype=str, keep_default_na=False)
    S = per_panel(C, pred)
    md = ["# Figure 6 cases: Simply2D with the authors' carbon assignments", "",
          "| panel | published | proposed | per-carbon MAE published / proposed | max error published / proposed | "
          "assignment-free (Table S8.1) |", "|---|---|---|---|---|---|"]
    allrows = []
    for p in PANELS:
        if not len(A[A.panel == p]):
            md.append(f"| {p} | | | no assignment file | | |"); continue
        T = panel_rows(C, A, pred, L, p)
        allrows.append(T)
        g = S[S.panel == p]
        fp, fr = g[g.role == "P"].mae.iloc[0], g[g.role == "R"].mae.iloc[0]
        ep, er = T.err_published.abs(), T.err_proposed.abs()
        if er.notna().any():
            rtxt, rmax = f"{er.mean():.2f}", f"{er.max():.1f}"
        else:       # no carbon assignment published for the proposed compound: its assignment-free value
            rtxt, rmax = f"{fr:.2f} (assignment-free; no assignment published)", "–"
        md.append(f"| {p} | {g[g.role == 'P'].name.iloc[0]} | {g[g.role == 'R'].name.iloc[0]} | {ep.mean():.2f} / "
                  f"{rtxt} | {ep.max():.1f} / {rmax} | {fp:.2f} / {fr:.2f} |")
    for T in allrows:
        p = T.panel.iloc[0]
        md += ["", f"## Panel {p}", "", "| line | carbon (published) | Simply2D | error | carbon (proposed) | Simply2D | error |",
               "|---:|---|---:|---:|---|---:|---:|"]
        for r in T.itertuples():
            rp = "| | |" if r.pred_proposed != r.pred_proposed else f"{r.pred_proposed:.1f} | {r.err_proposed:+.1f} |"
            md.append(f"| {r.value:.1f} | {r.locant_published} | {r.pred_published:.1f} | {r.err_published:+.1f} | "
                      f"{r.locant_proposed} | {rp}")
    pd.concat(allrows).to_csv(outdir / "cases_assigned.csv", index=False)
    (outdir / "cases_assigned.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print("\n".join(md[:14]))


if __name__ == "__main__":
    main()
