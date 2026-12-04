"""NP400 13C benchmark: per atom (each carbon against its own assigned shift; the main-text metric) and lines matched
(assignment-free, as OL500) for every model on every compound it predicts completely (score.py).

  python np400.py <data folder> [<output folder>]
  -> np400_per_atom.csv, np400_lines.csv (one column per model), np400_table.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

from score import fmt_delta, load_predictions, paired, parse_lines, score_c13, score_peaks, score_per_atom

HERE = Path(__file__).resolve().parent
REF = "simply2d"


def scores(data):
    B = pd.read_csv(data / "benchmarks/NP400.csv", dtype=str, keep_default_na=False)
    atom, lines = {}, {}
    for f in sorted((data / "predictions/NP400").glob("*.jsonl")):
        P = load_predictions(f); a, l = {}, {}
        for r in B.itertuples():
            p = P.get(r.id)
            if p is None: continue
            printed = parse_lines(r.c13_list)
            if "peaks" in p:
                l[r.id] = score_peaks(printed, p["peaks"]); continue
            pred = {int(k): x for k, x in p["c13"].items()}
            v = score_per_atom({int(k): x for k, x in json.loads(r.assigned).items()}, pred)
            if v is not None: a[r.id] = v
            w = score_c13(r.smiles, printed, pred)
            if w is not None: l[r.id] = w
        if a: atom[f.stem] = pd.Series(a, dtype=float)
        lines[f.stem] = pd.Series(l, dtype=float)
    return pd.DataFrame(atom).reindex(B.id), pd.DataFrame(lines).reindex(B.id)


def table(A, L, names):
    ref = A[REF].dropna()
    T = [f"# NP400 13C, per-atom MAE (ppm), {len(A)} compounds; lines matched in the last column", "",
         "| model | n | per atom | median | Simply2D, same compounds | Δ (model − Simply2D) [95 % CI] | Simply2D better on | lines matched |",
         "|---|---:|---:|---:|---:|---|---:|---:|",
         f"| {names[REF]} | {len(ref)} | {ref.mean():.3f} | {ref.median():.3f} | – | – | – | {L[REF].mean():.3f} |"]
    for m in sorted([c for c in A if c != REF], key=lambda c: A[c].mean()):
        s = A[m].dropna(); p = paired(A[m], A[REF])
        T.append(f"| {names.get(m, m)} | {len(s)} | {s.mean():.3f} | {s.median():.3f} | {p['b']:.3f} | {fmt_delta(p)} | "
                 f"{p['worse'] * 100:.0f} % | {L[m].mean():.3f} |")
    for m in [c for c in L if c not in A]:
        T.append(f"| {names.get(m, m)} | {L[m].notna().sum()} | – (peak set, no atoms) | – | – | – | – | {L[m].mean():.3f} |")
    return "\n".join(T) + "\n"


if __name__ == "__main__":
    data = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    names = json.load(open(HERE / "models.json", encoding="utf-8"))
    A, L = scores(data); A.to_csv(out / "np400_per_atom.csv"); L.to_csv(out / "np400_lines.csv")
    md = table(A, L, names); (out / "np400_table.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(md)
