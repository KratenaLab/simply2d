"""Twin search over the NAPROC-13 misfits (SI S8.1.1): for every misfit of misfit_search.py (>= 15 carbons,
assignment-free MAE >= 2.0 ppm), every other NAPROC structure with the same molecular formula is scored against the
misfit's printed list (common.fit, the scorer of S8.1.2). A twin is the best such structure when it fits the list at
<= 1.5 ppm and at least 1.0 ppm better than the published structure. Twins from the same bibliography entry are
counted apart (same-paper leads). The other structure is taken as predicted in the misfit's solvent when it was
predicted in that solvent, else in its own.

  python twins.py <misfit_search output folder> <work folder of misfit_search.py> [<output folder>] [--id <NAPROC id> ...]
  -> twins.csv, twins.md; --id prints the best same-formula structure for the given records whether or not it
     qualifies as a twin (e.g. the Figure 6 cases and the positive controls of S8.3)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import fit


def main(argv):
    src, work = Path(argv[0]), Path(argv[1])
    out = Path(argv[2]) if len(argv) > 2 and not argv[2].startswith("--") else Path(".")
    ids = [a for a in argv[argv.index("--id") + 1:] if not a.startswith("--")] if "--id" in argv else []
    d = pd.read_csv(src / "naproc_scored.csv", dtype={"id": str}, keep_default_na=False)
    tag = lambda solv: re.sub(r"\W", "", solv.lower()) or "unknown"
    pred = {}
    for pf in work.glob("pred_*.json"):
        t = pf.stem[len("pred_"):]
        for s, v in json.load(open(pf)).items():
            pred[(t, s)] = np.asarray(v)
    byf = {f: g for f, g in d.groupby("formula") if f}
    mis = d[(d.n_c >= 15) & (d.set_mae >= 2.0)]
    print(f"{len(d):,} scored; misfits (>= 15 C, MAE >= 2.0): {len(mis):,}", flush=True)

    def best_of(r):
        lines = [float(x) for x in r.lines.split(";")]
        best = None
        for o in byf.get(r.formula, pd.DataFrame()).itertuples():
            if o.id == r.id or o.smiles == r.smiles:
                continue
            p = pred.get((tag(r.solvent), o.smiles))
            if p is None:
                p = pred.get((tag(o.solvent), o.smiles))
            if p is None:
                continue
            try:
                m = fit(o.smiles, lines, p)[0]
            except Exception:
                continue
            if best is None or m < best[0]:
                best = (m, o)
        return best

    rows = []
    for k, r in enumerate(mis.itertuples()):
        if k % 500 == 0:
            print(f"  {k}/{len(mis)}", flush=True)
        best = best_of(r)
        if best and best[0] <= 1.5 and r.set_mae - best[0] >= 1.0:
            o = best[1]
            rows.append(dict(id=r.id, name=r.name, bib=r.bib, journal=r.journal, solvent=r.solvent, formula=r.formula,
                             n_c=r.n_c, set_mae=r.set_mae, twin_mae=round(best[0], 3), gain=round(r.set_mae - best[0], 3),
                             twin_id=o.id, twin_name=o.name, twin_bib=o.bib, twin_own_mae=o.set_mae,
                             same_paper=(o.bib == r.bib), smiles=r.smiles, twin_smiles=o.smiles))
    t = pd.DataFrame(rows).sort_values(["same_paper", "gain"], ascending=[True, False])
    t.to_csv(out / "twins.csv", index=False)
    x = t[~t.same_paper]
    L = [f"# Twin search: {len(mis):,} misfits, {len(x)} cross-paper leads, {int(t.same_paper.sum())} same-paper leads", "",
         "| id | name | journal | MAE | twin MAE | Δ | twin (id) | twin's own fit |", "|---|---|---|---:|---:|---:|---|---:|"]
    L += [f"| {r.id} | {r.name} | {r.journal} | {r.set_mae:.2f} | {r.twin_mae:.2f} | {r.gain:.2f} | {r.twin_name} ({r.twin_id}) | "
          f"{r.twin_own_mae:.2f} |" for r in x.itertuples()]
    if ids:
        L += ["", "## Requested records", "", "| id | name | MAE | misfit | best same-formula structure (id) | its MAE | twin |",
              "|---|---|---:|---|---|---:|---|"]
        for i in ids:
            r = next(d[d.id == i].itertuples(), None)
            if r is None:
                L.append(f"| {i} | not scored | | | | | |")
                continue
            b = best_of(r)
            ismis = r.n_c >= 15 and r.set_mae >= 2.0
            tw = bool(b and b[0] <= 1.5 and r.set_mae - b[0] >= 1.0)
            L.append(f"| {i} | {r.name} | {r.set_mae:.2f} | {'yes' if ismis else 'no'} | "
                     f"{(b[1].name + ' (' + b[1].id + ')') if b else '–'} | {b[0]:.2f} | {'yes' if tw and ismis else 'no'} |"
                     if b else f"| {i} | {r.name} | {r.set_mae:.2f} | {'yes' if ismis else 'no'} | – | | no |")
    md = "\n".join(L) + "\n"
    (out / "twins.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print("\n".join(L[:1] + L[-12:] if ids else L[:1]))


if __name__ == "__main__":
    main(sys.argv[1:])
