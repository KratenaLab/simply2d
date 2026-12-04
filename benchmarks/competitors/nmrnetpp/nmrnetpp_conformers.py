"""Conformers for NMRNet++ (Jin et al., ICML 2026, arXiv 2601.18524) inference, their protocol.

data_process/utils.py mol2coords(mode='fast') READS as: Chem.AddHs(MolFromSmiles) ->
EmbedMolecule(randomSeed=42) -> MMFFOptimizeMolecule; ONE conformer per molecule.

Their released training coordinates, however, are not MMFF-relaxed: C=C in their nmrshiftdb2 test lmdb is 1.31 A
(ETKDG; MMFF gives 1.35), and the model has learned that distance. With MMFF geometry
the prenyl =CH (~122 ppm) is predicted at ~25 ppm by all five folds; with ETKDG-only geometry it is
right (119.4 vs ref 119.5 on their own test molecule). So the default here is ETKDG only ('etkdg'),
which matches the data the model was trained and evaluated on; 'mmff' follows their code as written
and is kept for the comparison in SI S6.5.

Beyond their protocol, so that coverage is not lost to a seed: an embed failure is retried once with
useRandomCoords (flag 'random_coords'); UFFTYPER is recorded (flag 'ufftyper') but the conformer is kept.
600 s per-molecule cap (some embeddings of large natural products never return) -> 'TIMEOUT'.

usage: python -I nmrnetpp_conformers.py <anchors_13c.csv> <out.pkl> [workers=20] [etkdg|mmff]
out.pkl: {smiles: {"symbols": [...], "coords": float32 (n,3) | None, "flag": str}}
"""
import contextlib
import io
import pickle
import sys
import time
from functools import partial
from multiprocessing import Pool, TimeoutError

import numpy as np
import pandas as pd

import os
from pathlib import Path
CAP = float(os.environ.get("TIMING_CAP", 600))   # timing harness sets 60


def one(smi, mode="etkdg"):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.logger().setLevel(RDLogger.WARNING)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi, {"symbols": None, "coords": None, "flag": "bad_smiles"}
    m = Chem.AddHs(m)
    flag = "ok"
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        res = AllChem.EmbedMolecule(m, randomSeed=42)
    if "UFFTYPER" in buf.getvalue():
        flag = "ufftyper"
    if res != 0:
        res = AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True)
        flag = "random_coords"
        if res != 0:
            return smi, {"symbols": None, "coords": None, "flag": "embed_failed"}
    if mode == "mmff":
        try:
            AllChem.MMFFOptimizeMolecule(m)
        except Exception:
            flag += "+no_mmff"
    return smi, {"symbols": [a.GetSymbol() for a in m.GetAtoms()],
                 "coords": m.GetConformer().GetPositions().astype(np.float32), "flag": flag}


def main():
    src, out = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    mode = sys.argv[4] if len(sys.argv) > 4 else "etkdg"
    assert mode in ("etkdg", "mmff")
    smis = pd.read_csv(src).smiles.unique().tolist()
    t0 = time.time()
    res = {}
    # hard per-molecule cap: a molecule past CAP s has its worker killed and replaced
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from capped_map import capped_imap
    for k, (i, st, r) in enumerate(capped_imap(partial(one, mode=mode), smis, workers=nw, cap=CAP)):
        s = smis[i]
        res[s] = r[1] if st == "ok" else {"symbols": None, "coords": None, "flag": "TIMEOUT" if st == "CAPPED" else "ERROR"}
        if k % 200 == 0:
            print(k, len(smis), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(res, open(out, "wb"))
    fl = pd.Series([r["flag"] for r in res.values()]).value_counts()
    print(f"done {len(res)} ({mode}) in {time.time() - t0:.0f}s\n{fl.to_string()}")


if __name__ == "__main__":
    main()
