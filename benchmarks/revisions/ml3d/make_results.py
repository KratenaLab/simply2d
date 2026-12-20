"""Collect scores_<model>.csv into results.md (Simply2D from scores_simply2d_check.csv, which reproduces
the cases_assigned.md of benchmarks/revisions/cases_assigned.py exactly from the cached Simply2D predictions)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path.cwd()                                              # inputs and outputs: the working folder
ORDER = ["simply2d_check", "csp5_solvent", "csp5_general", "nmrnet", "dp5q"]
NAME = {"simply2d_check": "Simply2D (paper)", "csp5_solvent": "CSP5 (solvent model where available)",
        "csp5_general": "CSP5 (general model)", "nmrnet": "NMRNet", "dp5q": "DP5q"}


def f(x):
    return "–" if x != x else f"{x:.2f}"


def main(notes=""):
    S = {m: pd.read_csv(HERE / f"scores_{m}.csv") for m in ORDER if (HERE / f"scores_{m}.csv").exists()}
    tim = json.load(open(HERE / "timing.json")) if (HERE / "timing.json").exists() else {}
    md = ["# Figure 6 revision cases: independent 3D-aware 13C predictors, Simply2D scoring", "",
          "Scored with code-release/repo/benchmarks/revisions (cases_assigned.panel_rows = per-carbon MAE with the "
          "authors' assignments, primary; cases.per_panel = assignment-free MAE, secondary) via score_models.py. "
          "Every structure predicted for the panel's P-list solvent where the model takes solvent.", "",
          "## Per-carbon MAE (ppm), published / proposed (* = assignment-free, no assignment published for the proposed compound)", ""]
    hdr = "| panel | " + " | ".join(NAME[m] for m in S) + " |"
    md += [hdr, "|---|" + "---|" * len(S)]
    pref = {m: 0 for m in S}
    for p in "ABCDEFGH":
        cells = []
        for m, T in S.items():
            r = T[T.panel == p]
            if not len(r) or r.status.iloc[0] != "ok":
                cells.append("failed"); continue
            r = r.iloc[0]
            pr = r.af_prop if r.pc_prop_is_af else r.pc_prop
            star = "*" if r.pc_prop_is_af else ""
            ok = pr < r.pc_pub
            pref[m] += ok
            cells.append(f"{f(r.pc_pub)} / {f(pr)}{star} {'(R)' if ok else '(P!)'}")
        md.append(f"| {p} | " + " | ".join(cells) + " |")
    md.append("| prefers proposed | " + " | ".join(f"{pref[m]}/8" for m in S) + " |")
    md += ["", "(R) = lower MAE for the proposed structure; (P!) = lower for the published structure.", "",
           "## Assignment-free MAE (ppm), published / proposed (secondary)", "", hdr, "|---|" + "---|" * len(S)]
    pref = {m: 0 for m in S}
    for p in "ABCDEFGH":
        cells = []
        for m, T in S.items():
            r = T[T.panel == p]
            if not len(r) or r.status.iloc[0] != "ok":
                cells.append("failed"); continue
            r = r.iloc[0]
            pref[m] += r.af_prop < r.af_pub
            cells.append(f"{f(r.af_pub)} / {f(r.af_prop)}")
        md.append(f"| {p} | " + " | ".join(cells) + " |")
    md.append("| prefers proposed | " + " | ".join(f"{pref[m]}/8" for m in S) + " |")
    alts = [c for T in S.values() for c in T.columns if c.startswith("af_alt:")]
    if alts:
        md += ["", "## Further structures (role A), assignment-free MAE on the P list", "",
               "| structure | " + " | ".join(NAME[m] for m in S) + " |", "|---|" + "---|" * len(S)]
        for c in dict.fromkeys(alts):
            md.append(f"| {c[7:]} | " + " | ".join(f(T[c].dropna().iloc[0]) if c in T and T[c].notna().any() else "–"
                                                  for T in S.values()) + " |")
    if tim:
        md += ["", "## Wall time on the case set (20 structures, end to end incl. conformers and model load)", "",
               "| model | wall time | detail |", "|---|---|---|"]
        for k, v in tim.items():
            md.append(f"| {k} | {v['wall']} | {v.get('detail', '')} |")
    if (HERE / "dp5_probs.md").exists():
        md += ["", (HERE / "dp5_probs.md").read_text(encoding="utf-8")]
    if (HERE / "notes.md").exists():
        md += ["", (HERE / "notes.md").read_text(encoding="utf-8")]
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
