"""Simply2D without the solvent input on OL500 and NP400 (SI S6.3): the released checkpoint predicts every benchmark
structure with the solvent left empty (class 0, "unknown", the frozen zero embedding), and the predictions are scored
exactly as the released ones (ol500.py, np400.py) and paired against the competitors (score.paired).

  python solvent_blind.py <checkpoint.pt> <data folder> <work folder>
  -> <work>/solvent_blind.md, and a data copy with predictions/<set>/simply2d_nosolvent.jsonl
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import np400  # noqa: E402
import ol500  # noqa: E402
from score import fmt_delta, paired  # noqa: E402

MODELS = ["simply2d", "csp5", "nmrnet", "nmrnetpp", "cascade2"]


def main(ckpt, data, work):
    data, work = Path(data), Path(work)
    d = work / "data"
    for st in ("OL500", "NP400"):
        (d / "predictions" / st).mkdir(parents=True, exist_ok=True)
        for m in MODELS:
            shutil.copy(data / "predictions" / st / f"{m}.jsonl", d / "predictions" / st)
    (d / "benchmarks").mkdir(parents=True, exist_ok=True)
    for f in ("OL500_13C.csv", "NP400.csv"):
        shutil.copy(data / "benchmarks" / f, d / "benchmarks")
    B = {st: pd.read_csv(d / "benchmarks" / f, dtype=str, keep_default_na=False)
         for st, f in (("OL500", "OL500_13C.csv"), ("NP400", "NP400.csv"))}
    pd.DataFrame({"smiles": pd.concat([b.smiles for b in B.values()]).unique(), "solvent": ""}).to_csv(work / "in.csv", index=False)
    subprocess.run([sys.executable, str(HERE.parent / "simply2d/predict.py"), str(ckpt), str(work / "in.csv"),
                    str(work / "pred.json"), "--work", str(work / "store")], check=True)
    P = json.load(open(work / "pred.json"))
    for st, b in B.items():
        ref = {json.loads(l)["id"]: set(json.loads(l)["c13"]) for l in open(d / "predictions" / st / "simply2d.jsonl")}
        with open(d / "predictions" / st / "simply2d_nosolvent.jsonl", "w") as o:
            for r in b.itertuples():
                if r.id in ref and r.smiles in P:   # the atoms of the released prediction file
                    o.write(json.dumps({"id": r.id, "c13": {k: round(v, 6) for k, v in P[r.smiles]["13C"].items() if k in ref[r.id]}}) + "\n")
    X = {"OL500": ol500.scores(d)}
    A, L = np400.scores(d)
    X["NP400 per atom"], X["NP400 lines matched"] = A, L
    md = ["# Simply2D without the solvent input (MAE, ppm; Δ = model - Simply2D without solvent, paired bootstrap)", "",
          "| set | Simply2D | Simply2D, no solvent | Δ vs Simply2D | CSP5 | Δ CSP5 | NMRNet | Δ NMRNet | NMRNet++ | Δ NMRNet++ |",
          "|---|---:|---:|---|---:|---|---:|---|---:|---|"]
    for k, x in X.items():
        row = [k, f"{x['simply2d'].mean():.3f}", f"{x['simply2d_nosolvent'].mean():.3f}", fmt_delta(paired(x["simply2d"], x["simply2d_nosolvent"]))]
        for m in ("csp5", "nmrnet", "nmrnetpp"):
            row += [f"{x[m].mean():.3f}", fmt_delta(paired(x[m], x["simply2d_nosolvent"]))]
        md.append("| " + " | ".join(row) + " |")
    (work / "solvent_blind.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:4])
