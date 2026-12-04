"""OL500-1H benchmark: every model on every compound it predicts completely (C-H only, score.py).

  python ol500_h1.py <data folder> [<output folder>]
  -> ol500_h1_scores.csv (one column per model), ol500_h1_table.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

from score import fmt_delta, load_predictions, paired, score_h1

HERE = Path(__file__).resolve().parent
REF = "simply2d_1h"


def scores(data):
    B = pd.read_csv(data / "benchmarks/OL500_1H.csv", dtype=str, keep_default_na=False)
    out = {}
    for f in sorted((data / "predictions/OL500_1H").glob("*.jsonl")):
        P = load_predictions(f); s = {}
        for r in B.itertuples():
            p = P.get(r.id)
            if p is None: continue
            v = score_h1(r.smiles, json.loads(r.h1_signals), {int(k): x for k, x in p["h1"].items()})
            if v is not None: s[r.id] = v
        out[f.stem] = pd.Series(s, dtype=float)
    return pd.DataFrame(out).reindex(B.id)


def table(X, names):
    ref = X[REF].dropna()
    L = [f"# OL500-1H, MAE (ppm, C–H only), {len(X)} compounds", "",
         "| model | n | MAE | median | Simply2D-1H, same compounds | Δ (model − Simply2D-1H) [95 % CI] | Simply2D-1H better on |",
         "|---|---:|---:|---:|---:|---|---:|", f"| {names[REF]} | {len(ref)} | {ref.mean():.4f} | {ref.median():.4f} | – | – | – |"]
    for m in sorted([c for c in X if c != REF], key=lambda c: X[c].mean()):
        s = X[m].dropna(); p = paired(X[m], X[REF])
        L.append(f"| {names.get(m, m)} | {len(s)} | {s.mean():.4f} | {s.median():.4f} | {p['b']:.4f} | {fmt_delta(p, 4)} | {p['worse'] * 100:.0f} % |")
    L += ["", "Against CSP5 (Δ = model − CSP5):", ""]
    for m in ["simply2d_1h", "h1_dedicated_r1", "h1_shared_r2", "h1_shared_r1", "h1_shared_noreplay_r2"]:
        L.append(f"* {names[m]}: {fmt_delta(paired(X[m], X['csp5']), 4)}")
    L += ["", "Recipe controls (Δ = arm − shared trunk, round 1) and relabelling rounds:", ""]
    for a, b in [("h1_abl_noset", "h1_shared_r1"), ("h1_abl_noreplay", "h1_shared_r1"), ("h1_abl_asmined", "h1_shared_r1"),
                 ("h1_dedicated_r1", "h1_shared_r1"), ("simply2d_1h", "h1_dedicated_r1"), ("h1_shared_r2", "h1_shared_r1")]:
        L.append(f"* {names[a]} − {names[b]}: {fmt_delta(paired(X[a], X[b]), 4)}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    data = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    names = json.load(open(HERE / "models.json", encoding="utf-8"))
    X = scores(data); X.to_csv(out / "ol500_h1_scores.csv")
    md = table(X, names); (out / "ol500_h1_table.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(md)
