"""OL500 13C benchmark: every model on every compound it predicts completely, assignment-free (score.py).
Writes the per-compound scores and the table of SI S6.2 (OL500 columns) and S5 (OL500 columns of every arm).

  python ol500.py <data folder> [<output folder>]
  -> ol500_scores.csv (one column per model), ol500_table.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

from score import fmt_delta, load_predictions, paired, parse_lines, score_c13, score_peaks

HERE = Path(__file__).resolve().parent
REF = "simply2d"


def scores(data):
    B = pd.read_csv(data / "benchmarks/OL500_13C.csv", dtype=str, keep_default_na=False)
    out = {}
    for f in sorted((data / "predictions/OL500").glob("*.jsonl")):
        P = load_predictions(f); s = {}
        for r in B.itertuples():
            p = P.get(r.id)
            if p is None: continue
            lines = parse_lines(r.c13_list)
            if "peaks" in p:
                s[r.id] = score_peaks(lines, p["peaks"])
            else:
                v = score_c13(r.smiles, lines, {int(k): x for k, x in p["c13"].items()}, [int(a) for a in r.split_atoms.split(",") if a])
                if v is not None: s[r.id] = v
        out[f.stem] = pd.Series(s, dtype=float)
    return pd.DataFrame(out).reindex(B.id)


def table(X, names):
    ref = X[REF].dropna()
    L = [f"# OL500 13C, assignment-free MAE (ppm), {len(X)} compounds", "",
         "| model | n | MAE | median | Simply2D, same compounds | Δ (model − Simply2D) [95 % CI] | Simply2D better on |",
         "|---|---:|---:|---:|---:|---|---:|",
         f"| {names[REF]} | {len(ref)} | {ref.mean():.3f} | {ref.median():.3f} | – | – | – |"]
    for m in sorted([c for c in X if c != REF], key=lambda c: X[c].mean()):
        s = X[m].dropna(); p = paired(X[m], X[REF])
        L.append(f"| {names.get(m, m)} | {len(s)} | {s.mean():.3f} | {s.median():.3f} | {p['b']:.3f} | {fmt_delta(p)} | {p['worse'] * 100:.0f} % |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    data = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    names = json.load(open(HERE / "models.json", encoding="utf-8"))
    X = scores(data); X.to_csv(out / "ol500_scores.csv")
    md = table(X, names); (out / "ol500_table.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(md)
