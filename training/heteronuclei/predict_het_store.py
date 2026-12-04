"""Predict every labelled environment of a heteronucleus store (any fold) with a train_het.py fine-tune checkpoint.

Used for external sets packed with build_het_store.py (e.g. the recent compounds of Table S7.7). Environments are
canonical ranks; the prediction is the mean over symmetry-equivalent atoms, as train_het.py
writes its own predictions. Output csv: smiles, rank, fold, y, pred.

usage: python predict_het_store.py --ckpt f19_finetune.pt --store store_recent_19F --out recent_19F_ours.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_het import GraphGPS, Store, collate, load_pe, make_head  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    device = "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    d = ck["dims"]
    model = GraphGPS(hid=d["hid"], heads=d["heads"], depth=d["depth"], pred_hid=d["pred_hid"],
                     hetero=d.get("hetero", False), solvent=d.get("solvent", False))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    head = make_head(d["hid"], d["pred_hid"]).to(device).eval()
    head.load_state_dict(ck["head"])
    y_mean, y_std = ck["head_y_mean"], ck["head_y_std"]
    use_solv = bool(d.get("solvent", False))

    store = Store(device, a.store)
    pe = load_pe(a.store)
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    ranks = [list(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(s), breakTies=False)) for s in smiles]
    split = np.load(a.store / "split.npy")
    rows = []
    g_all = np.arange(len(smiles))
    with torch.no_grad():
        for i in range(0, len(g_all), 128):
            gids = g_all[i:i + 128]
            b = collate(store, pe, gids, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"], b["batch"],
                                 b["spd_idx"], b["pad_mask"], b["B"], b["N"],
                                 solvent=b.get("solvent") if use_solv else None)
            pred = (head(z.float()).squeeze(-1) * y_std + y_mean).cpu().numpy()
            y, m = b["y"].cpu().numpy(), b["mask"].cpu().numpy()
            offs = np.zeros(len(gids), np.int64)
            np.cumsum(store.n_nodes[gids][:-1], out=offs[1:])
            for g, o in zip(gids, offs):
                n = store.n_nodes[g]
                rk = np.array(ranks[g])
                for r in sorted(set(rk[m[o:o + n]].tolist())):
                    sel = (rk == r) & m[o:o + n]
                    rows.append((smiles[g], int(r), int(split[g]), float(y[o:o + n][sel][0]),
                                 float(pred[o:o + n][sel].mean())))
    df = pd.DataFrame(rows, columns=["smiles", "rank", "fold", "y", "pred"])
    df.to_csv(a.out, index=False)
    e = (df.pred - df.y).abs()
    print(f"{a.ckpt.name} on {a.store.name}: n={len(df)} environments / {df.smiles.nunique()} molecules, "
          f"MAE {e.mean():.3f} median {e.median():.3f}", flush=True)


if __name__ == "__main__":
    main()
