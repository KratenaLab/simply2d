"""Predict every labelled environment of a heteronucleus store (all folds) with a NMRNet++ model retrained by
nmrnetpp_het_train.py, e.g. the stores of the compounds of Table S7.7. Model construction and prediction as there.

usage: python predict_nmrnetpp_het.py --ckpt p31_nmrnetpp.pt --store store_recent_31P --conf conf_mmff.pkl \
           --dict weight/dict.txt --out nmrnetpp.csv
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "benchmarks" / "competitors" / "nmrnetpp"))
sys.path.insert(0, str(REPO / "simply2d"))
import run_nmrnetpp as R  # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--conf", type=Path, required=True)
    ap.add_argument("--dict", type=Path, required=True, help="NMRNet++ weight/dict.txt")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    elem, mu, sd = ck["elem"], ck["y_mean"], ck["y_std"]
    toks = [l.split()[0] for l in open(a.dict) if l.strip()]
    toks.append("[MASK]")
    TOK = {s: i for i, s in enumerate(toks)}
    V = len(TOK)
    n_layers = len({k.split(".")[2] for k in ck["model"] if k.startswith("encoder.layers.")})
    model = R.UniMat(V, TOK["[PAD]"], layers=n_layers)
    model.load_state_dict(ck["model"])
    model = model.to(DEV).eval()
    torch.set_grad_enabled(False)

    conf = pickle.load(open(a.conf, "rb"))
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    split = np.load(a.store / "split.npy")
    y_all, m_all, nptr = np.load(a.store / "y.npy"), np.load(a.store / "mask.npy"), np.load(a.store / "node_ptr.npy")
    items, meta, miss = [], [], 0
    for g, s in enumerate(smiles):
        c = conf.get(s)
        if c is None or c["coords"] is None:
            miss += 1
            continue
        sym = c["symbols"]
        items.append((sym, c["coords"].astype(np.float64), np.array([x == elem for x in sym])))
        meta.append(g)
    P = R.predict([model], items, TOK, V, mu, sd)
    out = []
    for g, (sym, _, sel), p in zip(meta, items, P):
        s = smiles[g]
        mol = Chem.MolFromSmiles(s)
        rk = np.array(list(Chem.CanonicalRankAtoms(mol, breakTies=False)))
        n = mol.GetNumAtoms()
        y, msk = y_all[nptr[g]:nptr[g + 1]], m_all[nptr[g]:nptr[g + 1]]
        tidx = [i for i, x in enumerate(sym) if x == elem]   # heavy atoms first in AddHs order
        pv = dict(zip(tidx, p[0]))
        for r in sorted(set(rk[msk[:n]].tolist())):
            atoms = [i for i in range(n) if rk[i] == r and msk[i]]
            out.append((s, int(r), int(split[g]), float(y[atoms[0]]), float(np.mean([pv[i] for i in atoms]))))
    pd.DataFrame(out, columns=["smiles", "rank", "fold", "y", "pred"]).to_csv(a.out, index=False)
    print(f"{a.ckpt.name}: {len(meta):,} of {len(smiles):,} molecules predicted ({miss} without a conformer) -> {a.out}")


if __name__ == "__main__":
    main()
