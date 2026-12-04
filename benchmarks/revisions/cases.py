"""Simply2D on the structure-revision cases of Figure 6: SI S8.2 (Table S8.1 overview;
the 13C tables of the dossiers, S8.2, S8.4, S8.6, S8.9, S8.11, S8.16 and S8.18, line by line; Table S8.13 serratenediol
by locant; the further structures of the dossiers).

Per panel, data/revisions/cases.csv holds the published structure (role P) with the list printed for it, the proposed
structure (R) with the list published for that compound, and further structures (A) scored on the P list.
  MAE published / proposed   P list on the P and R structures, both predicted in the solvent of the P list,
                             assignment-free (common.fit, the scorer of S8.1.2)
  twin MAE / max             P list against R list, lines paired by rank (panel F: by locant,
                             data/revisions/serratenediol_locants.csv)
  own fit of R               R list on the R structure in the solvent of the R list

  python cases.py <checkpoint.pt> <data folder> <work folder> [<output folder>]
  -> cases_table.md, cases_scores.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import fit, lines_of, predict_all, rank_paired

PANELS = "ABCDEFGH"


def run(ckpt, data, work):
    C = pd.read_csv(data / "revisions/cases.csv", dtype=str, keep_default_na=False)
    # every structure of a panel is predicted in the solvent of that panel's P list; R also in its own solvent
    want = {}
    for panel, g in C.groupby("panel"):
        ps = g[g.role == "P"].solvent.iloc[0]
        want.setdefault(ps, set()).update(g.smiles)
        for r in g[(g.role == "R") & (g.c13 != "")].itertuples():
            want.setdefault(r.solvent, set()).add(r.smiles)
    pred = predict_all(ckpt, want, work)
    return C, pred


def per_panel(C, pred):
    rows = []
    for panel, g in C.groupby("panel", sort=False):
        P = g[g.role == "P"].iloc[0]
        lines = lines_of(P.c13)
        for r in g.itertuples():
            mae, _ = fit(r.smiles, lines, pred[(P.solvent, r.smiles)])
            own = fit(r.smiles, lines_of(r.c13), pred[(r.solvent, r.smiles)])[0] if r.role == "R" and r.c13 else None
            rows.append(dict(panel=panel, role=r.role, name=r.name, solvent_scored=P.solvent, n_lines=len(lines),
                             mae=mae, own_list_mae=own))
    return pd.DataFrame(rows)


def locant_twin(data):
    L = pd.read_csv(data / "revisions/serratenediol_locants.csv", dtype=str, keep_default_na=False)
    m = L[(L.locant != "") & (L.value_1990 != "")]
    d = (m.value_1990.astype(float) - m.sophoradiol_pyd5.astype(float)).abs()
    return float(d.mean()), float(d.max()), len(m), len(L[L.label_1990 != ""]), L


def line_table(C, pred, panel):
    """sorted P list | R list by rank | delta | Simply2D at the matched carbon of P | of R"""
    g = C[C.panel == panel]
    P, R = g[g.role == "P"].iloc[0], g[g.role == "R"].iloc[0]
    lines = sorted(lines_of(P.c13), reverse=True)
    tw = sorted(lines_of(R.c13), reverse=True)
    pins = lambda r: {float(v): int(a) for v, a in (t.split(":") for t in r.pins.split(";") if t)}
    mp, ap = fit(P.smiles, lines, pred[(P.solvent, P.smiles)], merge=False, tiebreak=False, pins=pins(P))
    mr, ar = fit(R.smiles, lines, pred[(P.solvent, R.smiles)], merge=False, tiebreak=False, pins=pins(R))
    at_p = {i: p for i, _, p in ap}; at_r = {i: p for i, _, p in ar}
    out = [f"| {P['name']} | {R['name']} | Δ | Simply2D, published | Simply2D, proposed |", "|---:|---:|---:|---:|---:|"]
    for i, x in enumerate(lines):
        y = tw[i] if i < len(tw) else None
        f = lambda v: "–" if v is None else f"{v:.1f}"
        out.append(f"| {x:.1f} | {f(y)} | {'' if y is None else f'{x - y:+.1f}'} | {f(at_p.get(i))} | {f(at_r.get(i))} |")
    tm = rank_paired(lines, tw)[0]
    out.append(f"| MAE | | {tm:.2f} | {mp:.2f} | {mr:.2f} |")
    return out


def serratenediol_table(C, pred, L):
    """Table S8.13: per sophoradiol locant, the 1990 value with its own label and Simply2D for sophoradiol in C6D6"""
    from rdkit import Chem
    g = C[C.panel == "F"]
    P, R = g[g.role == "P"].iloc[0], g[g.role == "R"].iloc[0]
    # locants of sophoradiol by its own printed list: the Kinjo list is in locant order C-1..C-30 and is matched to
    # the structure through the locants of the oleanane template below
    tmpl = Chem.MolFromSmiles("[CH2:1]1[CH2:2][CH:3](O)[C:4]([CH3:23])([CH3:24])[CH:5]2[CH2:6][CH2:7][C:8]3([CH3:26])"
                              "[C:14]4([CH3:27])[CH2:15][CH2:16][C:17]5([CH3:28])[CH:22](O)[CH2:21][C:20]([CH3:29])"
                              "([CH3:30])[CH2:19][CH:18]5[C:13]4=[CH:12][CH2:11][CH:9]3[C:10]12[CH3:25]")
    m = Chem.MolFromSmiles(R.smiles)
    hit = m.GetSubstructMatch(tmpl)
    loc = {a.GetAtomMapNum(): hit[a.GetIdx()] for a in tmpl.GetAtoms() if a.GetSymbol() == "C"}
    pc = pred[(P.solvent, R.smiles)]
    out = ["| locant | type | sophoradiol (py-d₅) | 1990 (C₆D₆) | 1990 label | Δ (1990 − sophoradiol) | Simply2D, sophoradiol (C₆D₆) |",
           "|---|---|---:|---:|---|---:|---:|"]
    for r in L[L.locant != ""].itertuples():
        l = int(r.locant); v = float(r.value_1990) if r.value_1990 else None
        out.append(f"| C-{l} | {r.type} | {float(r.sophoradiol_pyd5):.1f} | {'–' if v is None else f'{v:.1f}'} | "
                   f"{r.label_1990}{(' ' + r.mult_1990) if r.mult_1990 else ''} | "
                   f"{'' if v is None else f'{v - float(r.sophoradiol_pyd5):+.1f}'} | {pc[loc[l]]:.1f} |")
    for r in L[L.locant == ""].itertuples():
        out.append(f"| – | | | {float(r.value_1990):.1f} | {r.label_1990} {r.mult_1990} | no partner | |")
    return out


def report(C, pred, data):
    S = per_panel(C, pred)
    get = lambda p, role, k=0: S[(S.panel == p) & (S.role == role)].iloc[k]
    tm_f, tx_f, n_f, n_all, L = locant_twin(data)
    out = ["# Structure revisions: Figure 6 cases (Simply2D, assignment-free)", "",
           "## Table S8.1", "", "| panel | published | proposed | solvent | MAE published / proposed | twin MAE / max |",
           "|---|---|---|---|---|---|"]
    for p in PANELS:
        a, b = get(p, "P"), get(p, "R")
        g = C[C.panel == p]
        if p == "F":
            tw = f"{tm_f:.2f} / {tx_f:.1f} ({n_f} of {n_all} lines, by locant)"
        else:
            m, x = rank_paired(lines_of(g[g.role == "P"].c13.iloc[0]), lines_of(g[g.role == "R"].c13.iloc[0]))
            tw = f"{m:.2f} / {x:.1f}"
            if p == "E":   # without the line printed as 159.9 (2 C), which the proposed compound's paper resolves
                l1 = lines_of(g[g.role == "P"].c13.iloc[0]); l2 = lines_of(g[g.role == "R"].c13.iloc[0])
                pr = list(zip(sorted(l1, reverse=True), sorted(l2, reverse=True)))
                d = sorted(abs(u - v) for u, v in pr)[:-1]
                tw += f" ({max(d):.1f} without one line)"
        out.append(f"| {p} | {a['name']} | {b['name']} | {a.solvent_scored} | {a.mae:.2f} / {b.mae:.2f} | {tw} |")
    out += ["", "## Further structures and lists of the dossiers", "",
            "| panel | structure | list scored | MAE |", "|---|---|---|---:|"]
    for r in S.itertuples():
        if r.role == "A":
            out.append(f"| {r.panel} | {r.name} | {r.panel} P list ({r.solvent_scored}) | {r.mae:.2f} |")
        if r.own_list_mae == r.own_list_mae and r.own_list_mae is not None:
            out.append(f"| {r.panel} | {r.name} | its own published list | {r.own_list_mae:.2f} |")
    for p, t in zip("BCDEGH", ("S8.4", "S8.6", "S8.9", "S8.11", "S8.16", "S8.18")):
        out += ["", f"## Table {t} (panel {p})", ""] + line_table(C, pred, p)
    out += ["", "## Table S8.2 (panel A)", ""] + line_table(C, pred, "A")
    out += ["", "## Table S8.13 (panel F, by locant)", ""] + serratenediol_table(C, pred, L)
    return S, "\n".join(out) + "\n"


if __name__ == "__main__":
    ckpt, data, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(".")
    C, pred = run(ckpt, data, work)
    S, md = report(C, pred, data)
    S.to_csv(out / "cases_scores.csv", index=False)
    (out / "cases_table.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(md)
