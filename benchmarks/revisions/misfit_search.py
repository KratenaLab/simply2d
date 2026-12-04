"""Misfit search over NAPROC-13 (SI S8.1.1, "Search statistics"): every NAPROC compound with at least 8 assigned
carbons is predicted with Simply2D in the solvent of its spectrum and scored against its own printed list.

Per compound:
  set_mae   assignment-free MAE (common.fit, the scorer of S8.1.2: every assigned line, one column per carbon, the
            carbons of a topologically equivalent group carry the group's mean prediction); the ranking key
  asg_mae   MAE against NAPROC's own per-atom assignment (Hungarian only inside groups of equivalent carbons)
  n_bad6    printed lines more than 6 ppm from their matched carbon
Misfits: >= 15 carbons and set_mae >= 2.0 ppm; "complex": >= 20 carbons and >= 3 stereocentres among them.
NAPROC records name the solvent with unicode subscripts; solvents outside the list below are predicted as CDCl3.

  python misfit_search.py <checkpoint.pt> <naproc13_full.jsonl> <work folder> [<output folder>]
  -> naproc_scored.csv, misfit_stats.md (prediction cache in <work folder>, reused by twins.py)
NAPROC-13 (https://c13.materia-medica.net) is not redistributed; the jsonl is a mirror of its compound pages
(fields id, trivial_name, solvent, molecular_formula, bibliography, smiles_numeration with atom-map numbers = locants,
signals [{num2: locant, shift_ppm}]).
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

from common import classes, fit, predict_all

SOLV = {"CDCl₃": "CDCl3", "C₅D₅N": "pyridine-d5", "CD₃OD": "CD3OD", "DMSO-d₆": "DMSO-d6", "(CD₃)₂CO": "acetone-d6",
        "C₆D₆": "C6D6", "D₂O": "D2O", "CD₂Cl₂": "CD2Cl2", "CD₃CN": "CD3CN"}
JOURNALS = [("J Nat Prod", r"(?<!Asian )(?<!Asian)J\.? ?Nat\.? ?Prod(?!\.? ?(?:Res|Commun|Lett|Sci))"), ("J Org Chem", r"J\.? ?Org\.? ?Chem"),
            ("Org Lett", r"Org\.? ?Lett"), ("JACS", r"J\.? ?Am\.? ?Chem\.? ?Soc"), ("Phytochemistry", r"Phytochem"),
            ("Tetrahedron", r"Tetrahedron"), ("Chem Pharm Bull", r"Chem\.? ?Pharm"), ("Planta Med", r"Planta"), ("Helv Chim Acta", r"Helv")]


def journal(b):
    for name, pat in JOURNALS:
        if re.search(pat, b or "", re.I):
            return name
    return "other"


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        m = Chem.MolFromSmiles(r.get("smiles_numeration") or "")
        if m is None:
            continue
        sig = r["signals"] if isinstance(r["signals"], list) else ast.literal_eval(r["signals"])
        bymap = {}
        for s in sig:
            try:
                bymap[int(s["num2"])] = float(s["shift_ppm"])
            except (TypeError, ValueError, KeyError):
                pass
        mh = Chem.RemoveHs(m)
        shifts = {}                                           # heavy-atom index -> assigned shift
        for a in mh.GetAtoms():
            if a.GetSymbol() == "C" and a.GetAtomMapNum() in bymap:
                shifts[a.GetIdx()] = bymap[a.GetAtomMapNum()]
            a.SetAtomMapNum(0)
        if len(shifts) < 8:
            continue
        smi = Chem.MolToSmiles(mh)
        order = list(map(int, mh.GetProp("_smilesAtomOutputOrder").strip("[],").split(",")))
        pos = {h: k for k, h in enumerate(order)}
        rows.append(dict(id=str(r["id"]), name=r.get("trivial_name", ""), solvent=SOLV.get(r.get("solvent", ""), "CDCl3"),
                         bib=r.get("bibliography", ""), formula=r.get("molecular_formula", ""), smiles=smi,
                         assign={pos[i]: v for i, v in shifts.items()},
                         n_c=sum(a.GetSymbol() == "C" for a in mh.GetAtoms()),
                         n_stereo=len(Chem.FindMolChiralCenters(mh, includeUnassigned=True, useLegacyImplementation=False))))
    return rows


def score(smi, assign, pred):
    m = Chem.MolFromSmiles(smi)
    cl = classes(m)
    of = {a: k for k, v in cl.items() for a in v}
    by = {}
    for a, v in assign.items():
        by.setdefault(of[a], []).append(v)
    err = []
    for k, vs in by.items():
        c = np.abs(np.array(vs)[:, None] - np.array([pred[a] for a in cl[k]])[None, :])
        r, cc = linear_sum_assignment(c)
        err += list(c[r, cc])
    lines = sorted(assign.values())
    mae, pairs = fit(smi, lines, pred)
    e = np.array([abs(lines[i] - p) for i, _, p in pairs])
    return float(np.mean(err)), mae, int((e > 6).sum()), float(e.max())


def main(argv):
    ckpt, naproc, work = argv[0], Path(argv[1]), Path(argv[2])
    out = Path(argv[3]) if len(argv) > 3 else Path(".")
    rows = load(naproc)
    print(f"{len(rows)} NAPROC compounds with >= 8 assigned carbons", flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["solvent"], []).append(r["smiles"])
    pred = predict_all(ckpt, by, work)
    res = []
    for k, r in enumerate(rows):
        if k % 5000 == 0:
            print(f"  scoring {k}/{len(rows)}", flush=True)
        p = pred.get((r["solvent"], r["smiles"]))
        if p is None:
            continue
        try:
            asg, st, nb, mx = score(r["smiles"], r["assign"], p)
        except Exception:
            continue
        res.append(dict(id=r["id"], name=r["name"], journal=journal(r["bib"]), bib=r["bib"], solvent=r["solvent"],
                        formula=r["formula"], n_c=r["n_c"], n_stereo=r["n_stereo"], set_mae=round(st, 3),
                        asg_mae=round(asg, 3), n_bad6=nb, max_err=round(mx, 2), smiles=r["smiles"],
                        lines=";".join(f"{v:g}" for v in sorted(r["assign"].values(), reverse=True))))
    d = pd.DataFrame(res).sort_values("set_mae", ascending=False)
    d.to_csv(out / "naproc_scored.csv", index=False)
    mis = d[(d.n_c >= 15) & (d.set_mae >= 2.0)]
    cx = mis[(mis.n_c >= 20) & (mis.n_stereo >= 3)]
    L = ["# NAPROC-13 misfit search (Simply2D, assignment-free)", "",
         f"- compounds scored (>= 8 assigned carbons): {len(d):,}",
         f"- MAE median {d.set_mae.median():.2f} ppm, 95th percentile {d.set_mae.quantile(.95):.2f} ppm",
         f"- misfits (>= 15 C, MAE >= 2.0 ppm): {len(mis):,}",
         f"- of these with >= 20 C and >= 3 stereocentres: {len(cx):,}"]
    (out / "misfit_stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
