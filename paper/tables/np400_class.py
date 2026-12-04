"""SI Table S3.4: NP400 per-atom 13C MAE by compound class for the five strongest models (np400_per_atom.csv of
benchmarks/np400.py; class of each compound from NP400.csv).

  python np400_class.py <data folder> <scores folder>   -> np400_class.md
"""
import sys
from pathlib import Path

import pandas as pd

MODELS = {"simply2d": "Simply2D", "csp5": "CSP5", "nmrnet": "NMRNet", "nmrnetpp": "NMRNet++", "cascade2": "CASCADE-2.0"}
NAME = {"alkaloid": "alkaloids", "diterpenoid": "diterpenoids", "sesquiterpenoid": "sesquiterpenoids", "steroid": "steroids",
        "polyketide": "polyketides", "tri_sester": "triterpenoids, sesterterpenoids", "glycoside": "glycosides", "peptide": "peptides",
        "flavonoid_xanthone": "flavonoids, xanthones", "phenylpropanoid": "phenylpropanoids", "meroterpenoid": "meroterpenoids",
        "monoterpenoid": "monoterpenoids"}


def main(data, scores):
    N = pd.read_csv(data / "benchmarks/NP400.csv", dtype=str, keep_default_na=False).set_index("id")
    X = pd.read_csv(scores / "np400_per_atom.csv", index_col=0)[list(MODELS)]
    X["class"] = N["class"].reindex(X.index)
    L = ["| class | n | " + " | ".join(MODELS.values()) + " |", "|---|---:|" + "---:|" * len(MODELS)]
    for c, g in sorted(X.groupby("class"), key=lambda kv: -len(kv[1])):
        L.append(f"| {NAME[c]} | {len(g)} | " + " | ".join(f"{g[m].mean():.2f}" + ("*" if g[m].isna().any() else "") for m in MODELS) + " |")
    L += [f"| all | {len(X)} | " + " | ".join(f"{X[m].mean():.3f}" for m in MODELS) + " |", "", "* = not every compound of the class scored"]
    md = "\n".join(L) + "\n"; (scores / "np400_class.md").write_text(md, encoding="utf-8"); print(md)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
