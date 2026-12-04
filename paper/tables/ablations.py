"""Main-text Table 1 and SI Tables S5.1-S5.6 (13C recipe ablations, ladder, data scaling, curation) and the 13C columns
of Table S7.3, from the per-compound scores written by benchmarks/ol500.py and benchmarks/np400.py.
Every Δ is paired over compounds (95 % CI, 2,000 bootstrap resamples, seed 0, one stream per comparison).
The nmrshiftdb2 hold-out column of these tables comes from the training-fold evaluation, not from this script.

  python ablations.py <scores folder>   -> ablations.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from score import fmt_delta, paired  # noqa: E402

CONTROL, GPS = "abl_control_pagtn", "abl_gps256"
FRACTIONS = [("1/2", "frac2"), ("1/4", "frac4"), ("1/16", "frac16"), ("1/64", "frac64")]
# training molecules per arm (train fold of each store): full, 1/2, 1/4, 1/16 (first seed), 1/64
N_CURATED = [1148886, 607433, 323751, 101066, 43022]
N_ASMINED = [1160231, 613370, 326636, 101801, 43207]


def main(folder):
    folder = Path(folder)
    S = {"OL": pd.read_csv(folder / "ol500_scores.csv", index_col=0), "PA": pd.read_csv(folder / "np400_per_atom.csv", index_col=0),
         "LM": pd.read_csv(folder / "np400_lines.csv", index_col=0)}
    m = lambda arm, k: S[k][arm].mean()
    d = lambda a, b, k: fmt_delta(paired(S[k][a], S[k][b]))
    L = ["# 13C ablation tables (OL500, NP400 per atom, NP400 lines matched)", "",
         "## S5.1 recipe ablations (Δ = arm − control)", "",
         f"control (PAGTN 256/5): OL500 {m(CONTROL, 'OL'):.3f} | NP400 per atom {m(CONTROL, 'PA'):.3f} | lines {m(CONTROL, 'LM'):.3f}", ""]
    for arm in ["abl_setloss", "abl_anchors_setloss", "abl_nogate", "abl_sort", "abl_lambda03", "abl_nosolvent", "abl_square",
                "abl_earlier_recipe", GPS, "abl_asmined_pagtn"]:
        L.append(f"* {arm}: OL500 {d(arm, CONTROL, 'OL')} | NP400 per atom {d(arm, CONTROL, 'PA')} | lines {d(arm, CONTROL, 'LM')}")
    L.append(f"* abl_asmined_gps256 (vs GraphGPS control): OL500 {d('abl_asmined_gps256', GPS, 'OL')} | NP400 per atom "
             f"{d('abl_asmined_gps256', GPS, 'PA')} | lines {d('abl_asmined_gps256', GPS, 'LM')}")
    L += ["", "## S5.2 ladder and Table 1 (Δ = rung − rung above)", ""]
    ladder = ["abl_setloss", "abl_anchors_setloss", "abl_nogate", CONTROL, GPS, "round0", "round1", "simply2d"]
    for i, arm in enumerate(ladder):
        s = f"* {arm}: OL500 {m(arm, 'OL'):.3f} | NP400 per atom {m(arm, 'PA'):.3f} | lines {m(arm, 'LM'):.3f}"
        if i:
            b = CONTROL if arm == GPS else ladder[i - 1]
            s += f" || Δ OL500 {d(arm, b, 'OL')} | Δ per atom {d(arm, b, 'PA')} | Δ lines {d(arm, b, 'LM')}"
        L.append(s)
    L.append(f"* Table 1, sort instead of Sinkhorn (vs control): OL500 {m('abl_sort', 'OL'):.3f} {d('abl_sort', CONTROL, 'OL')} | "
             f"NP400 per atom {m('abl_sort', 'PA'):.3f} {d('abl_sort', CONTROL, 'PA')}")
    L += ["", "## S5.3 / S5.4 data scaling", "",
          f"* full: OL500 {m(CONTROL, 'OL'):.3f} / {m('abl_asmined_pagtn', 'OL'):.3f} | lines {m(CONTROL, 'LM'):.3f} / "
          f"{m('abl_asmined_pagtn', 'LM'):.3f} | NP400 per atom {m(CONTROL, 'PA'):.3f}"]
    for lab, f in FRACTIONS:
        c, a = f"abl_{f}", f"abl_{f}_asmined"
        s = (f"* {lab}: OL500 {m(c, 'OL'):.3f} / {m(a, 'OL'):.3f} | lines {m(c, 'LM'):.3f} / {m(a, 'LM'):.3f} | "
             f"per atom Δ vs full {d(c, CONTROL, 'PA')} || S5.4: OL500 curated {d(c, CONTROL, 'OL')} | OL500 as-mined "
             f"{d(a, 'abl_asmined_pagtn', 'OL')} | per atom curated {d(c, CONTROL, 'PA')}")   # each arm against its own full-data control
        if f == "frac16":
            seeds = [c, c + "_seed2", c + "_seed3"]
            s += " || seeds: OL500 " + ", ".join(f"{m(x, 'OL'):.3f}" for x in seeds) + " | lines " + ", ".join(f"{m(x, 'LM'):.3f}" for x in seeds)
        L.append(s)
    L += ["", "## S5.5 slope of log MAE against log training molecules (five points; 1/16 = first seed)", ""]
    cur = [CONTROL] + [f"abl_{f}" for _, f in FRACTIONS]; asm = ["abl_asmined_pagtn"] + [f"abl_{f}_asmined" for _, f in FRACTIONS]

    def slope(ns, arms, k):
        x, y = np.log(ns), np.log([m(a, k) for a in arms]); b, a0 = np.polyfit(x, y, 1)
        r2 = 1 - ((y - (a0 + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return f"{b:.3f} ({r2:.3f})"
    for k, nm in [("OL", "OL500"), ("LM", "NP400 lines matched"), ("PA", "NP400 per atom")]:
        L.append(f"* {nm}: curated {slope(N_CURATED, cur, k)} | as-mined {slope(N_ASMINED, asm, k) if k != 'PA' else '–'}")
    L += ["", "## S5.6 as-mined − curated (positive = curated better)", ""]
    for lab, a, c in [("full, PAGTN 256/5", "abl_asmined_pagtn", CONTROL), ("full, GraphGPS 256/5", "abl_asmined_gps256", GPS)] + \
            [(f"{l} of papers", f"abl_{f}_asmined", f"abl_{f}") for l, f in FRACTIONS]:
        L.append(f"* {lab}: OL500 {d(a, c, 'OL')} | NP400 lines {d(a, c, 'LM')} | NP400 per atom {d(a, c, 'PA')}")
    L += ["", "## S7.3 13C columns (13C head of each 1H arm; Δ vs Simply2D)", ""]
    for arm in ["h1trunk_shared_r1", "h1trunk_noset", "h1trunk_noreplay", "h1trunk_asmined", "h1trunk_shared_r2"]:
        L.append(f"* {arm}: OL500 {m(arm, 'OL'):.3f} ({d(arm, 'simply2d', 'OL')}) | NP400 per atom {m(arm, 'PA'):.3f} ({d(arm, 'simply2d', 'PA')})")
    md = "\n".join(L) + "\n"
    (folder / "ablations.md").write_text(md, encoding="utf-8"); sys.stdout.reconfigure(encoding="utf-8"); print(md)


if __name__ == "__main__":
    main(sys.argv[1])
