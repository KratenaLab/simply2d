"""NMRNet's released all-nucleus model (Xu et al., NMRNet, Zenodo 19142375, CC-BY-4.0: weights/finetune/liquid/
All_mol_pre_all_h_..._lr_1e-4_bs_8_0.06_50, selected_atom 'All', trained on nmrshiftdb2) on a heteronucleus store, for
the element of interest (19F in Tables S7.5 and S7.7; 11B in Table S7.7). One fold model (fold 0), scored as released.

Model: the UniMat model of benchmarks/competitors/nmrnetpp/run_nmrnetpp.py (same Uni-Mol large, Gaussian kernel, all-H
tokens). The checkpoint is loaded with weights_only=True; the target scaler is not unpickled: the mean_ and scale_ of
its StandardScaler are read as raw float64 from the joblib file. Conformers: ETKDG seed 42 + MMFF (NMRNet's pipeline),
benchmarks/competitors/nmrnetpp/nmrnetpp_conformers.py mode mmff.

Every molecule present in nmrshiftdb2 (its training source; --holdout lists every nmrshiftdb2 molecule) is skipped.
Output: preds csv (smiles, rank, fold, y, pred).

usage: python nmrnet_all_score.py --store store_f19 --z 9 --folds 2 3 --conf conf_f19_mmff.pkl --ckpt fold0.pt \
           --scaler target_scaler.ss --dict mol_dict.txt --holdout nmrshiftdb2_split.csv --out nmrnet_all.csv
"""
import argparse
import pickle
import struct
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
from build_store import conn_key  # noqa: E402


def scaler_raw(path):
    """mean_ and scale_ of a joblib-dumped 1-feature StandardScaler, read as raw float64 (no unpickling): the three
    1-element f8 arrays follow their NumpyArrayWrapper headers, padded with 0xff alignment bytes."""
    data = path.read_bytes()
    vals = []
    for off in range(len(data) - 7):
        if data[off - 4:off] == b"\xff\xff\xff\xff" or data[off - 2:off] == b"\xff\xff":
            v = struct.unpack("<d", data[off:off + 8])[0]
            if 1e-3 < abs(v) < 1e7:
                vals.append(v)
    mean, var, scale = vals[0], vals[1], vals[2]
    assert abs(np.sqrt(var) - scale) < 1e-6 * scale, (mean, var, scale)
    return mean, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--z", type=int, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--conf", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True, help="nmrshiftdb2 split (every nmrshiftdb2 molecule)")
    ap.add_argument("--ckpt", type=Path, required=True, help="NMRNet All fold0.pt")
    ap.add_argument("--scaler", type=Path, required=True, help="NMRNet All target_scaler.ss")
    ap.add_argument("--dict", type=Path, required=True, help="NMRNet mol_dict.txt")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    mu, sd = scaler_raw(a.scaler)
    toks = [l.split()[0] for l in open(a.dict) if l.strip()]
    toks.append("[MASK]")
    TOK = {s: i for i, s in enumerate(toks)}
    V = len(TOK)
    import argparse as _ap
    torch.serialization.add_safe_globals([_ap.Namespace])
    st = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = R.UniMat(V, TOK["[PAD]"], layers=st["args"].encoder_layers)
    sdict = {k.replace("classification_heads", "node_classification_heads") if k.startswith("classification_heads") else k: v
             for k, v in st["model"].items()
             if not k.startswith(("lm_head", "pair2coord", "dist_head", "encoder.final_head_layer_norm"))}
    missing, unexpected = model.load_state_dict(sdict, strict=False)
    assert not missing and not unexpected, (missing[:3], unexpected[:3])
    model = model.to(R.DEV).eval()
    print(f"NMRNet All fold 0: scaler mean {mu:.4f} scale {sd:.4f}; selected_atom {st['args'].selected_atom}", flush=True)
    sym = Chem.GetPeriodicTable().GetElementSymbol(a.z)
    db2 = set(pd.read_csv(a.holdout).conn_key)
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    split = np.load(a.store / "split.npy")
    y = np.load(a.store / "y.npy"); msk = np.load(a.store / "mask.npy"); nptr = np.load(a.store / "node_ptr.npy")
    conf = pickle.load(open(a.conf, "rb"))
    items, meta, n_db2 = [], [], 0
    for g in np.nonzero(np.isin(split, a.folds))[0]:
        s = smiles[g]
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        if conn_key(m) in db2:
            n_db2 += 1
            continue
        c = conf.get(s)
        if c is None or c["coords"] is None:
            continue
        items.append((c["symbols"], c["coords"].astype(np.float64), np.array([x == sym for x in c["symbols"]])))
        meta.append(g)
    print(f"molecules scored: {len(items):,}; skipped as nmrshiftdb2 molecules: {n_db2:,}", flush=True)
    with torch.no_grad():
        P = R.predict([model], items, TOK, V, mu, sd)
    rows = []
    for g, (syms, _, sel), p in zip(meta, items, P):
        mol = Chem.MolFromSmiles(smiles[g])
        n = mol.GetNumAtoms()
        rk = np.array(list(Chem.CanonicalRankAtoms(mol, breakTies=False)))
        mm = msk[nptr[g]:nptr[g + 1]]
        yy = y[nptr[g]:nptr[g + 1]]
        pv = dict(zip([i for i, x in enumerate(syms) if x == sym], p[0]))
        for r in sorted(set(rk[mm[:n]].tolist())):
            at = [i for i in range(n) if rk[i] == r and mm[i]]
            rows.append((smiles[g], int(r), int(split[g]), float(yy[at[0]]), float(np.mean([pv[i] for i in at]))))
    df = pd.DataFrame(rows, columns=["smiles", "rank", "fold", "y", "pred"])
    df.to_csv(a.out, index=False)
    for f in a.folds:
        d = df[df.fold == f]
        if len(d):
            e = (d.pred - d.y).abs()
            print(f"fold {f}: n={len(d)} MAE {e.mean():.3f} median {e.median():.3f}", flush=True)


if __name__ == "__main__":
    main()
