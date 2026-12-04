"""Connectivity keys of the NMRNet++ ShiftDB-Lit molecules of one nucleus (train.lmdb / valid.lmdb), for build_het_store.py.

NMRNet++ (Zenodo 18232165, data/ShiftDB-Lit/<B|F|P|Si>) ships its heteronucleus sets as lmdb pickles; valid.lmdb is its
test split. The store builder keeps those test molecules out of our training fold (split code 3), so that the
retrained NMRNet++ can be scored on molecules it has not seen, and vice versa. The lmdb rows are read with the safe
unpickler of benchmarks/competitors/nmrnetpp/nmrnetpp_seen.py (needs the lmdb package, or UNIMOL_VENDOR pointing to a
vendored copy).

Output csv: conn_key, set (train | test), one row per distinct key and set.
usage: python nmrnetpp_keys.py <ShiftDB-Lit/B> <nmrnetpp_keys_B.csv> [--procs 4]
"""
import argparse
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "simply2d"))
sys.path.insert(0, str(REPO / "benchmarks" / "competitors" / "nmrnetpp"))
from build_store import conn_key  # noqa: E402


def lmdb_smiles(path):
    from nmrnetpp_seen import SafeUnpickler, lmdb
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    with env.begin() as txn:
        return [SafeUnpickler(io.BytesIO(v)).load()["smiles"] for _, v in txn.cursor()]


def _key(smi):
    m = Chem.MolFromSmiles(smi)
    return conn_key(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npp_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    rows = []
    with Pool(a.procs) as pool:
        for name, tag in (("valid.lmdb", "test"), ("train.lmdb", "train")):
            keys = set(pool.map(_key, lmdb_smiles(a.npp_dir / name), chunksize=256)) - {None}
            rows += [(k, tag) for k in sorted(keys)]
            print(f"{a.npp_dir.name} {name}: {len(keys):,} keys", flush=True)
    pd.DataFrame(rows, columns=["conn_key", "set"]).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
