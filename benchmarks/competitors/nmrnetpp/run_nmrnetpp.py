"""NMRNet++ (Jin et al., ICML 2026, arXiv 2601.18524) 13C inference without Uni-Core, batched on GPU.

Model = their UniMatModel, arch unimol_large (15 layers, 512 dim, 64 heads, Gaussian kernel, no global
distance), rebuilt from uninmr/models/unimat.py (GaussianLayer, NonLinearHead, NodeClassificationHead
copied below) around unimol_tools' pure-torch TransformerEncoderWithPair (identical parameter names; set UNIMOL_VENDOR
to a copy of unimol_tools whose package __init__ imports are removed, to avoid its heavy optional dependencies).
Input pipeline as their uninmr task: atoms incl. H as tokens -> coords centred -> [CLS] ... [SEP],
pairwise distances (0 for CLS/SEP rows), edge type = ti * V + tj, node head on the selected C atoms.

Checkpoints load with torch.load(weights_only=True). The target scaler is NOT unpickled from their
target_scaler.ss: it is refitted exactly as their task fits it (StandardScaler over atoms_target where
atoms_target_mask == 1, nmrshiftdb2/All/train.lmdb rows with a selected C) from the lmdb, read with the
restricted unpickler of nmrnetpp_seen.py.

modes
  validate <C_run> <data_dir> <out.csv>
      their nmrshiftdb2 benchmark test (data/nmrshiftdb2/All/valid.lmdb, their own coordinates); prints
      per-fold MAE and the 5-fold mean MAE, to compare with C_run/result.log (0.9876 ... / mean 0.9270).
  bench <C_run> <data_dir> <conformers.pkl> <seen_folds.csv> <bench name> <out.json>
      every C of every molecule with a conformer; prediction = mean over the folds whose model never
      trained on the molecule (seen_folds.csv 'allowed'); molecules seen by every fold are written with
      all five folds and listed under "_seen_by_all" so the scorer can drop or stratify them.
      out.json: {smiles: {"13C": {heavy atom index: ppm}, "folds": "0|3", "flag": conformer flag}}
"""
import io
import os
import json
import pickle
import sys
from pathlib import Path

if os.environ.get("UNIMOL_VENDOR"):  # a trimmed copy of unimol_tools (package __init__ imports removed) and lmdb
    sys.path.insert(0, os.environ["UNIMOL_VENDOR"])
import lmdb  # noqa: E402
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from unimol_tools.models.transformers import TransformerEncoderWithPair  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nmrnetpp_seen import SafeUnpickler  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)


@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)

    def forward(self, x, edge_type):
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)


class NonLinearHead(nn.Module):
    def __init__(self, input_dim, out_dim, hidden=None):
        super().__init__()
        hidden = hidden or input_dim
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x)))


class NodeClassificationHead(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.dense = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, n)

    def forward(self, x):
        return self.out_proj(torch.tanh(self.dense(x)))  # pooler_activation_fn = tanh


class UniMat(nn.Module):
    def __init__(self, V, pad, layers=15, d=512, ffn=2048, heads=64, head_name="nmr_head"):
        super().__init__()
        self.pad = pad
        self.embed_tokens = nn.Embedding(V, d, pad)
        self.encoder = TransformerEncoderWithPair(encoder_layers=layers, embed_dim=d, ffn_embed_dim=ffn,
                                                  attention_heads=heads, emb_dropout=0.1, dropout=0.1,
                                                  attention_dropout=0.1, activation_dropout=0.0,
                                                  max_seq_len=1024, activation_fn="gelu",
                                                  no_final_head_layer_norm=True)
        self.gbf_proj = NonLinearHead(128, heads)
        self.gbf = GaussianLayer(128, V * V)
        self.node_classification_heads = nn.ModuleDict({head_name: NodeClassificationHead(d, 1)})
        self.head_name = head_name

    def forward(self, tokens, dist, et, select):
        n = tokens.size(1)
        pm = tokens.eq(self.pad)
        x = self.embed_tokens(tokens)
        g = self.gbf_proj(self.gbf(dist, et))
        bias = g.permute(0, 3, 1, 2).contiguous().view(-1, n, n)
        rep = self.encoder(x, padding_mask=pm if pm.any() else None, attn_mask=bias)[0]
        return self.node_classification_heads[self.head_name](rep[select]).view(-1)


def load_dict(c_run):
    # their run used --dict-name ../../../weight/dict.txt; the weight archive ships it
    p = Path(c_run).parents[0] / "weight" / "dict.txt"
    toks = [l.split()[0] for l in open(p) if l.strip()]
    toks.append("[MASK]")  # unicore Dictionary adds the mask symbol in the task
    return {s: i for i, s in enumerate(toks)}


def load_models(c_run, V, pad):
    import argparse
    torch.serialization.add_safe_globals([argparse.Namespace])
    models = []
    for f in range(5):
        st = torch.load(Path(c_run) / f"cv_seed_42_fold_{f}" / "checkpoint_last.pt", map_location="cpu",
                        weights_only=True)
        a = st["args"]
        head = getattr(a, "classification_head_name", "nmr_head")
        assert a.arch == "unimol_large" and a.gaussian_kernel and not a.global_distance, a
        assert not getattr(a, "remove_hydrogen", False) and getattr(a, "atom_descriptor", 0) == 0
        m = UniMat(V, pad, layers=a.encoder_layers, head_name=head)
        sd = {k: v for k, v in st["model"].items()
              if not k.startswith(("lm_head", "pair2coord", "dist_head", "glodist_head", "lattice_head",
                                   "classification_heads"))}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"fold {f}: missing {missing[:5]} unexpected {unexpected[:5]}")
        models.append(m.eval().to(DEV))
        print(f"loaded fold {f}: head {head}, selected_atom {a.selected_atom}, max_atoms {a.max_atoms}", flush=True)
    return models


def read_rows(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    with env.begin() as txn:
        return [SafeUnpickler(io.BytesIO(v)).load() for _, v in txn.cursor()]


def fit_scaler(data_dir):
    t = []
    for d in read_rows(Path(data_dir) / "nmrshiftdb2/All/train.lmdb"):
        msk = np.asarray(d["atoms_target_mask"]).ravel()
        sel = np.array([a == "C" for a in d["atoms"]]) & (msk == 1)
        if sel.any():
            t.append(np.asarray(d["atoms_target"], dtype=np.float64).ravel()[msk == 1])
    t = np.concatenate(t)
    mu, sd = float(t.mean()), float(t.std())
    print(f"target scaler (refit): mean {mu:.5f} std {sd:.5f} over {len(t):,} labels", flush=True)
    return mu, sd


def make_batch(items, TOK, V):
    """items: list of (symbols, coords, select_bool). Returns padded tensors on DEV."""
    pad, bos, eos, unk = TOK["[PAD]"], TOK["[CLS]"], TOK["[SEP]"], TOK["[UNK]"]
    n = max(len(s) for s, _, _ in items) + 2
    B = len(items)
    tok = np.full((B, n), pad, dtype=np.int64)
    dist = np.zeros((B, n, n), dtype=np.float32)
    sel = np.zeros((B, n), dtype=bool)
    for b, (syms, xyz, s) in enumerate(items):
        k = len(syms)
        tok[b, 0], tok[b, k + 1] = bos, eos
        tok[b, 1:k + 1] = [TOK.get(a, unk) for a in syms]
        c = xyz - xyz.mean(0)
        dist[b, 1:k + 1, 1:k + 1] = np.linalg.norm(c[:, None] - c[None], axis=-1)
        sel[b, 1:k + 1] = s
    et = tok[:, :, None] * V + tok[:, None, :]
    T = lambda a: torch.from_numpy(a).to(DEV)
    return T(tok), T(dist), T(et), T(sel)


def predict(models, items, TOK, V, mu, sd, bs=32):
    """-> list (per item) of arrays (n_models, n_selected) in ppm."""
    order = np.argsort([len(s) for s, _, _ in items])
    out = [None] * len(items)
    for i in range(0, len(items), bs):
        idx = order[i:i + bs]
        tok, dist, et, sel = make_batch([items[j] for j in idx], TOK, V)
        counts = sel.sum(1).tolist()
        preds = torch.stack([m(tok, dist, et, sel) for m in models]).float().cpu().numpy() * sd + mu
        off = 0
        for j, c in zip(idx, counts):
            out[j] = preds[:, off:off + c]
            off += c
    return out


def validate(c_run, data_dir, out_csv):
    TOK = load_dict(c_run)
    V = len(TOK)
    mu, sd = fit_scaler(data_dir)
    models = load_models(c_run, V, TOK["[PAD]"])
    rows = read_rows(Path(data_dir) / "nmrshiftdb2/All/valid.lmdb")
    items, tgt = [], []
    for d in rows:
        msk = np.asarray(d["atoms_target_mask"]).ravel() == 1
        s = np.array([a == "C" for a in d["atoms"]]) & msk
        if s.any():
            items.append((list(d["atoms"]), np.asarray(d["coordinates"], dtype=np.float64), s))
            tgt.append(np.asarray(d["atoms_target"], dtype=np.float64).ravel()[s])
    P = predict(models, items, TOK, V, mu, sd)
    y = np.concatenate(tgt)
    p = np.concatenate(P, axis=1)
    for f in range(5):
        print(f"fold {f}: MAE {np.abs(p[f] - y).mean():.4f}  RMSE {np.sqrt(((p[f] - y) ** 2).mean()):.4f}")
    m = p.mean(0)
    print(f"mean of 5: MAE {np.abs(m - y).mean():.4f}  RMSE {np.sqrt(((m - y) ** 2).mean()):.4f}  "
          f"({len(items):,} molecules, {len(y):,} carbons)")
    pd.DataFrame({"y": y, **{f"f{f}": p[f] for f in range(5)}}).to_csv(out_csv, index=False)


def bench(c_run, data_dir, conf_pkl, seen_csv, name, out_json):
    from rdkit import Chem
    TOK = load_dict(c_run)
    V = len(TOK)
    mu, sd = fit_scaler(data_dir)
    models = load_models(c_run, V, TOK["[PAD]"])
    conf = pickle.load(open(conf_pkl, "rb"))  # written by our own nmrnetpp_conformers.py
    seen = pd.read_csv(seen_csv, dtype={"allowed": str}).query("bench == @name").set_index("smiles")
    items, keys = [], []
    for s, r in conf.items():
        if r["coords"] is None:
            continue
        sym = r["symbols"]
        items.append((sym, r["coords"].astype(np.float64), np.array([a == "C" for a in sym])))
        keys.append(s)
    P = predict(models, items, TOK, V, mu, sd)
    res, seen_all = {}, []
    for s, (sym, _, sel), p in zip(keys, items, P):
        al = seen.allowed.get(s, "0|1|2|3|4")
        folds = [int(x) for x in str(al).split("|")] if isinstance(al, str) and al != "nan" else []
        if not folds:
            folds = list(range(5))
            seen_all.append(s)
        v = p[folds].mean(0)
        n_heavy = Chem.MolFromSmiles(s).GetNumAtoms()
        cidx = [i for i, a in enumerate(sym) if a == "C"]
        assert all(i < n_heavy for i in cidx)  # AddHs appends H after the heavy atoms
        res[s] = {"13C": {str(i): round(float(x), 3) for i, x in zip(cidx, v)},
                  "folds": "|".join(map(str, folds)), "flag": conf[s]["flag"]}
    res["_seen_by_all"] = seen_all
    json.dump(res, open(out_json, "w"), indent=0)
    print(f"{name}: {len(keys):,} molecules predicted ({len(conf) - len(keys)} without a conformer), "
          f"{len(seen_all)} seen by every fold")


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(*sys.argv[2:5])
    else:
        bench(*sys.argv[2:8])
