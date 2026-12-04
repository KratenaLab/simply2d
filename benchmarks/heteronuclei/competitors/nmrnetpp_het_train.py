"""NMRNet++ heteronucleus model retrained with its published recipe (no heteronucleus checkpoint was released), on its
own training data minus every molecule of our held-out folds, so that it can be scored on our test fold (SI S7.5).

Recipe (NMRNetplusplus script/run_heteroatoms.sh, commit 3ba8b9c): Uni-Mol large (15 layers, 512, 64 heads, Gaussian
kernel, all H as tokens) initialised from weight/pretraining_molecular.pt; L1 on the standardised shift of the selected
atoms; Adam (0.9, 0.99), eps 1e-6, lr 1e-4, 3 % linear warm-up then linear decay, clip 1.0, batch 8, 50 epochs, last
checkpoint; target scaler fitted on the training targets. Their run is a 5-fold CV over train.lmdb; here one model on
all of train.lmdb after the exclusion. Model code: benchmarks/competitors/nmrnetpp/run_nmrnetpp.py (UniMat).

Training data: data/ShiftDB-Lit/<X>/train.lmdb (their coordinates), dropping molecules whose connectivity key is in any
held-out fold of our store (heldout.csv fold > 0), the validation and test molecules of our earlier single-nucleus
models (SI S2.6; --split) and our nmrshiftdb2 hold-out.

Prediction: our store's molecules of the held-out folds, conformers made like their ShiftDB-Lit data (ETKDG seed 42 +
MMFF: benchmarks/competitors/nmrnetpp/nmrnetpp_conformers.py <smiles.csv> <conf.pkl> 4 mmff), one prediction per
environment -> <out>_preds.csv (smiles, rank, fold, y, pred).

usage: python nmrnetpp_het_train.py --elem B --npp_train ShiftDB-Lit/B/train.lmdb --split b11_heldout_split.json \
           --holdout nmrshiftdb2_split.csv --store store_b11 --conf conf_b11_mmff.pkl \
           --weights weight/pretraining_molecular.pt --dict weight/dict.txt --out b11_nmrnetpp
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "benchmarks" / "competitors" / "nmrnetpp"))
sys.path.insert(0, str(REPO / "simply2d"))
import run_nmrnetpp as R  # noqa: E402  (lmdb and unimol_tools via UNIMOL_VENDOR)
from build_store import conn_key  # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elem", default="B")
    ap.add_argument("--npp_train", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=None,
                    help="held-out split json of our earlier single-nucleus model (SI S2.6; val_mols / test_mols, excluded too); "
                         "the store's heldout.csv folds > 0 are always excluded")
    ap.add_argument("--holdout", type=Path, required=True, help="nmrshiftdb2 split (conn_key, split)")
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--conf", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True, help="NMRNet++ weight/pretraining_molecular.pt")
    ap.add_argument("--dict", type=Path, required=True, help="NMRNet++ weight/dict.txt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_grad_enabled(True)

    # ---- exclusion: our held-out molecules -------------------------------------------------------
    excl = set()
    if a.split is not None:
        sp = json.loads(a.split.read_text())
        for name in ("val_mols", "test_mols"):
            for s in sp[name]:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    excl.add(conn_key(m))
    hk = pd.read_csv(a.store / "heldout.csv")
    excl |= set(hk.loc[hk.fold > 0, "conn_key"])
    ho = pd.read_csv(a.holdout)
    excl |= set(ho.loc[ho.split != "anchor", "conn_key"])

    # ---- their training rows ------------------------------------------------------------------------
    rows = R.read_rows(a.npp_train)
    data, n_ex = [], 0
    for d in rows:
        m = Chem.MolFromSmiles(d["smiles"])
        if m is None or conn_key(m) in excl:
            n_ex += 1
            continue
        msk = np.asarray(d["atoms_target_mask"]).ravel() == 1
        sel = np.array([s == a.elem for s in d["atoms"]]) & msk
        if not sel.any():
            continue
        data.append((list(d["atoms"]), np.asarray(d["coordinates"], dtype=np.float64), sel,
                     np.asarray(d["atoms_target"], dtype=np.float64).ravel()[sel]))
    t_all = np.concatenate([x[3] for x in data])
    mu, sd = float(t_all.mean()), float(t_all.std())
    print(f"their {a.elem} train rows {len(rows):,}; excluded (our held-out) {n_ex:,}; training on {len(data):,}; "
          f"target scaler mean {mu:.3f} std {sd:.3f}", flush=True)

    # ---- model: Uni-Mol large from their pretraining weights ------------------------------------------------
    toks = [l.split()[0] for l in open(a.dict) if l.strip()]
    toks.append("[MASK]")
    TOK = {s: i for i, s in enumerate(toks)}
    V = len(TOK)
    import argparse as _ap
    torch.serialization.add_safe_globals([_ap.Namespace])
    st = torch.load(a.weights, map_location="cpu", weights_only=True)["model"]
    n_layers = len({k.split(".")[2] for k in st if k.startswith("encoder.layers.")})
    model = R.UniMat(V, TOK["[PAD]"], layers=n_layers)
    sd_in = {k: v for k, v in st.items()
             if not k.startswith(("lm_head", "pair2coord", "dist_head", "encoder.final_head_layer_norm"))}
    missing, unexpected = model.load_state_dict(sd_in, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith("node_classification_heads") for k in missing), missing
    model = model.to(DEV)
    print(f"Uni-Mol {n_layers} layers from {a.weights.name}; fresh node head; "
          f"{sum(p.numel() for p in model.parameters()):,} params", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99), eps=1e-6)
    steps = a.epochs * int(np.ceil(len(data) / a.batch))
    wu = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / wu if s < wu else max(0.0, (steps - s) / max(1, steps - wu)))
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(data))
        tot, nb = 0.0, 0
        for i in range(0, len(order), a.batch):
            items = [data[j] for j in order[i:i + a.batch]]
            tok, dist, et, sel = R.make_batch([(x[0], x[1], x[2]) for x in items], TOK, V)
            y = torch.as_tensor(np.concatenate([x[3] for x in items]), device=DEV, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = model(tok, dist, et, sel).float()
            loss = F.l1_loss(p, (y - mu) / sd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()); nb += 1
        print(f"epoch {ep} L1 {tot / nb:.4f} (~{tot / nb * sd:.3f} ppm) lr {opt.param_groups[0]['lr']:.2e} "
              f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    torch.save({"model": model.state_dict(), "y_mean": mu, "y_std": sd, "elem": a.elem, "n_train": len(data),
                "excluded": n_ex, "recipe": "NMRNet++ run_heteroatoms.sh, single model"}, a.out.with_suffix(".pt"))

    # ---- predict our store's held-out folds (conformers like their lit data: ETKDG + MMFF) -------------------
    model.eval()
    torch.set_grad_enabled(False)
    conf = pickle.load(open(a.conf, "rb"))
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    split = np.load(a.store / "split.npy")
    y_all, m_all, nptr = np.load(a.store / "y.npy"), np.load(a.store / "mask.npy"), np.load(a.store / "node_ptr.npy")
    items, meta = [], []
    for g in np.nonzero(split > 0)[0]:
        s = smiles[g]
        c = conf.get(s)
        if c is None or c["coords"] is None:
            continue
        sym = c["symbols"]
        items.append((sym, c["coords"].astype(np.float64), np.array([x == a.elem for x in sym])))
        meta.append(g)
    P = R.predict([model], items, TOK, V, mu, sd)
    out = []
    for g, (sym, _, sel), p in zip(meta, items, P):
        s = smiles[g]
        mol = Chem.MolFromSmiles(s)
        rk = np.array(list(Chem.CanonicalRankAtoms(mol, breakTies=False)))
        n = mol.GetNumAtoms()
        y, msk = y_all[nptr[g]:nptr[g + 1]], m_all[nptr[g]:nptr[g + 1]]
        tidx = [i for i, x in enumerate(sym) if x == a.elem]   # heavy atoms first in AddHs order
        pv = dict(zip(tidx, p[0]))
        for r in sorted(set(rk[msk[:n]].tolist())):
            atoms = [i for i in range(n) if rk[i] == r and msk[i]]
            out.append((s, int(r), int(split[g]), float(y[atoms[0]]), float(np.mean([pv[i] for i in atoms]))))
    df = pd.DataFrame(out, columns=["smiles", "rank", "fold", "y", "pred"])
    df.to_csv(str(a.out) + "_preds.csv", index=False)
    for f in (1, 2, 3, 4):
        d = df[df.fold == f]
        if len(d):
            print(f"fold {f}: n={len(d)} MAE {(d.pred - d.y).abs().mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
