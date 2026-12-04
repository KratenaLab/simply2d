"""SI S3.5: overlap of the benchmark compounds with training data. A compound overlaps a source when its connectivity
key (first block of the InChIKey, stereo-free) occurs among the structures of that source.

  python overlap.py <data folder> <source name>=<file.csv>[:<smiles column>] ...
e.g. python overlap.py data "as-mined NMRexp 13C=nmrexp_13c_asmined.csv:cansmi" "nmrshiftdb2=nmrshiftdb2_13c.csv:smiles"
-> per source: number of distinct structures, and the benchmark compounds whose key it contains
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
SETS = {"OL500": "benchmarks/OL500_13C.csv", "NP400": "benchmarks/NP400.csv"}


def key(smiles):
    try:
        m = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


def main(data, sources):
    bench = {}
    for name, f in SETS.items():
        B = pd.read_csv(Path(data) / f, dtype=str, keep_default_na=False)
        bench[name] = dict(zip(B.id, map(key, B.smiles)))
    with Pool() as pool:
        for spec in sources:
            name, rest = spec.split("=", 1)
            path, col = (rest.rsplit(":", 1) + ["smiles"])[:2] if ":" in rest[2:] else (rest, "smiles")
            smi = pd.read_csv(path, usecols=[col])[col].dropna().unique()
            keys = set(pool.imap_unordered(key, smi, chunksize=2000))
            print(f"{name}: {len(smi):,} distinct structures")
            for b, k in bench.items():
                hit = sorted(i for i, x in k.items() if x in keys)
                print(f"  {b}: {len(hit)} of {len(k)} compounds overlap" + (f" ({', '.join(hit[:10])})" if hit else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
