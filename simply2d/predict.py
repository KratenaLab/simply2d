"""Predict 13C (and, for a 1H checkpoint, 1H) shifts with a Simply2D checkpoint for a list of SMILES.

The molecules are featurised exactly as in training: build_store.py writes a graph store (RDKit CIP-labelled atom
and bond features, the molecule's solvent), build_pe_sidecar.py adds the random-walk and shortest-path encodings,
and the checkpoint runs on it in fp32. Atom order of every output = RDKit MolFromSmiles(smiles), no explicit H.
13C: one value per heavy atom (meaningful for carbons). 1H checkpoints carry a second head: per H-bearing heavy atom,
the mean shift of its protons.

  python predict.py <checkpoint.pt> <input.csv> <out.json> [--device cuda] [--work <folder>]
input.csv: columns smiles, solvent (as reported, e.g. CDCl3, DMSO-d6; empty = unknown)
out.json:  {smiles: {"13C": {atom: ppm}, "1H": {atom: ppm}}}
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graphgps_het import GraphGPS, collate, load_pe  # noqa: E402
from store import Store  # noqa: E402

REC_COLS = ["doi", "smiles_raw", "cansmi", "solvent", "freq_mhz", "n_peaks", "shifts", "n_c_atoms", "n_c_envs",
            "decl_atom_number", "decl_diff_env"]


def make_head(hid, pred_hid):
    """the 1H head of a 1H checkpoint"""
    return nn.Sequential(nn.Linear(hid, pred_hid), nn.GELU(), nn.Linear(pred_hid, pred_hid), nn.GELU(), nn.Linear(pred_hid, 1))


def build_store(smiles, solvent, work, procs=8):
    """graph store of the molecules (no labels); solvent: {smiles: reported solvent}"""
    st, src = work / "store", work / "src"
    key = hashlib.sha256(json.dumps([[s, solvent.get(s, "") or ""] for s in smiles]).encode()).hexdigest()
    if (st / "pe" / "rwse.npy").exists() and (work / "input.sha256").exists() and (work / "input.sha256").read_text() == key:
        return st                                   # the store of exactly these molecules and solvents
    shutil.rmtree(st, ignore_errors=True)
    src.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"smiles": smiles, "canonical_rank": 0, "delta_ppm": 0.0}).to_csv(src / "labels.csv", index=False)
    pd.DataFrame(columns=["smiles", "canonical_rank", "delta_ppm", "n", "solvent"]).to_csv(src / "anchors_13c.csv", index=False)
    pd.DataFrame(columns=REC_COLS).to_csv(src / "anchor_spectra_13c.csv", index=False)
    rec = pd.DataFrame({"doi": [f"input:{i}" for i in range(len(smiles))], "smiles_raw": smiles, "cansmi": smiles,
                        "solvent": [solvent.get(s, "") or "" for s in smiles], "shifts": "0", "n_peaks": 1})
    for c in REC_COLS:
        if c not in rec:
            rec[c] = ""
    rec[REC_COLS].to_csv(src / "records.csv", index=False)
    py = sys.executable
    subprocess.run([py, "-u", str(HERE / "build_store.py"), "--labels", str(src / "labels.csv"), "--records", str(src / "records.csv"),
                    "--anchors", str(src), "--store", str(st), "--exe", str(HERE / "rdkit_cip_dump_canonical.py"),
                    "--procs", str(procs), "--threads", str(procs)], check=True, cwd=str(HERE))
    subprocess.run([py, "-u", str(HERE / "build_pe_sidecar.py"), "--store", str(st), "--procs", str(procs)], check=True)
    (work / "input.sha256").write_text(key)
    return st


def load_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    dims = dict(ck["dims"])
    for k in ("solvent", "dist3d", "topicity"):
        dims.pop(k, None)
    solv = "solv_emb.weight" in ck["model"]          # checkpoints trained without the solvent input have no embedding
    if ck.get("arch") == "pagtn":
        from pagtn_solv import PagtnSolv
        dims.pop("hetero", None)
        m = PagtnSolv(**dims, solvent=solv)
    else:
        m = GraphGPS(**dims, solvent=solv)
    m.load_state_dict(ck["model"])
    head = None
    if "head" in ck and "head_y_mean" in ck:
        head = make_head(dims["hid"], dims["pred_hid"])
        head.load_state_dict(ck["head"])
    return m, head, solv, ck


def predict(ckpt, store, device="cpu", batch=64):
    m, head, solv, ck = load_model(ckpt)
    m.eval().to(device)
    if head is not None:
        head.eval().to(device)
    st = Store(device, str(store), "split.npy")
    pe = load_pe(str(store))
    smi = (store / "smiles.txt").read_text(encoding="ascii").split("\n")
    order = np.argsort(st.n_nodes, kind="stable")
    out = {}
    with torch.no_grad():
        for i in range(0, len(order), batch):
            g = np.sort(order[i:i + batch])
            b = collate(st, pe, g, device)
            a = (b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"], b["batch"], b["spd_idx"], b["pad_mask"], b["B"], b["N"])
            sv = b.get("solvent") if solv else None
            c = (m(*a, solvent=sv).float().reshape(-1) * ck["y_std"] + ck["y_mean"]).cpu().numpy()
            h = None
            if head is not None:
                h = (head(m.encode(*a, solvent=sv)).float().reshape(-1) * ck["head_y_std"] + ck["head_y_mean"]).cpu().numpy()
            off = 0
            for gg in g:
                n = int(st.n_nodes[gg])
                out[smi[gg]] = {"c13": c[off:off + n].astype(np.float32)}
                if h is not None:
                    out[smi[gg]]["h1"] = h[off:off + n].astype(np.float32)
                off += n
    return out


def main(argv):
    ckpt, inp, out_f = Path(argv[0]), argv[1], argv[2]
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    device = opt("--device", "cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(inp, dtype=str, keep_default_na=False)
    smiles = list(dict.fromkeys(df.smiles))
    solvent = dict(zip(df.smiles, df.solvent)) if "solvent" in df else {}
    work = Path(opt("--work", tempfile.mkdtemp(prefix="simply2d_")))
    P = predict(ckpt, build_store(smiles, solvent, work), device)
    res = {}
    for s, v in P.items():
        r = {"13C": {str(i): round(float(x), 6) for i, x in enumerate(v["c13"])}}
        if "h1" in v:
            r["1H"] = {str(i): round(float(x), 6) for i, x in enumerate(v["h1"])}
        res[s] = r
    json.dump(res, open(out_f, "w"))
    print(f"{len(res)} molecules -> {out_f}")


if __name__ == "__main__":
    main(sys.argv[1:])
