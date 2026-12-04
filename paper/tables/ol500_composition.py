"""SI Tables S3.1 and S3.2 (OL500 13C: outcome of the blind read of the first draw, composition), solvents and
publication years (S3.2), and the OL500-1H set counts (S7.4), from the released benchmark files.

  python ol500_composition.py <data folder>   -> printed
"""
import sys
from pathlib import Path

import pandas as pd


def main(data):
    F = pd.read_csv(data / "benchmarks/OL500_13C.csv", dtype=str, keep_default_na=False)
    H = pd.read_csv(data / "benchmarks/OL500_1H.csv", dtype=str, keep_default_na=False)
    first = F[F.origin == "first draw"]; repl = F[F.origin == "replacement"]
    print("Table S3.1 (first draw of 500): confirmed", (first.list == "confirmed").sum(), "| corrected", (first.list == "corrected").sum(),
          "| excluded", 500 - len(first))
    print("Table S3.2: first draw confirmed", (first.list == "confirmed").sum(), "| first draw corrected", (first.list == "corrected").sum(),
          "| replacement confirmed", (repl.list == "confirmed").sum(), "| replacement corrected", (repl.list == "corrected").sum(), "| total", len(F))
    print("solvents:", F.solvent.value_counts().to_dict())
    print("years:", F.doi.str.extract(r"orglett\.(\d)c")[0].map({"5": 2025, "6": 2026}).value_counts().sort_index().to_dict())
    print("split atoms (compounds):", (F.split_atoms != "").sum(), "| printed ranges (compounds):", F.c13_list.str.contains(r"\.\.").sum())
    print("OL500-1H: kept", len(H), "| confirmed", (H.list == "confirmed").sum(), "| corrected", (H.list == "corrected").sum(),
          "| excluded", len(F) - len(H))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
