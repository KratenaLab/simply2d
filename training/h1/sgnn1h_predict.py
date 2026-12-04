"""Round-1 assigner of the 1H loop: SGNN 2022 1H predictions for every molecule of the 1H records (SI S7.1).

The published SGNN 1H checkpoint (AstraZeneca hsqc_structure_elucidation, nmr_sgnn/model/
1H_sparsified_proposed_proposed_set2set_1.pt, Apache-2.0) has the same PAGTN layout as the 13C one, so it is loaded
by training/sgnn13c_oracle.py with the 1H label normalisation below; the model's output per heavy atom is the mean
shift of its protons. Before anything is written, the batched model is checked on a small battery against the reference
implementation (simply2d/sgnn_reference.py RefModel).

Output: --out CSV, one row per H-bearing environment (canonical rank, breakTies=False):
cansmi, rank, pred_ppm (mean over equivalent atoms), n_h (proton count of the environment), exch (1 when the
protons sit on N, O or S). This is the --preds input of assign_1h.py. Resumable: molecules already in --out are skipped.
usage: python sgnn1h_predict.py --records <1H records csv> --ckpt 1H_sparsified_proposed_proposed_set2set_1.pt
                                --out preds.csv [--procs 4] [--device cuda]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "simply2d"))
sys.path.insert(0, str(HERE.parent))
import sgnn13c_oracle as so  # noqa: E402
from sgnn_reference import RefModel, featurize_smiles  # noqa: E402

# label normalisation of the SGNN 2022 1H checkpoint (mean, std of its 1H training labels, ppm)
NORM_1H = (4.630302356300675, 2.61975447603099)
EXCHANGEABLE = {7, 8, 16}
BATTERY = ["c1ccccc1", "Cc1ccccc1", "O=C(O)c1ccccc1", "CC(C)C", "C[C@H](O)CC", "CC(=O)Oc1ccccc1C(=O)O",
           "c1cc[nH]c1", "O=C1CC[C@@H](c2ccccc2)O1", "CCOC(=O)N1CCN(CC2CC2)CC1", "C[Si](C)(C)C",
           "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"]


def load_oracle(ckpt):
    so.CKPT, so.NORM = Path(ckpt), NORM_1H
    return so.Sgnn13COracle()


def validate(oracle, ckpt):
    ref = RefModel(str(ckpt))
    dev = 0.0
    for smi in BATTERY:
        node, src, dst, edge = featurize_smiles(smi)
        r = ref.forward(node, src, dst, edge) * oracle.y_std + oracle.y_mean
        dev = max(dev, float(np.max(np.abs(r - oracle.predict_nodes([smi])[smi][1]))))
    print(f"batched SGNN 2022 vs reference implementation: max dev {dev:.2e} ppm over {len(BATTERY)} molecules", flush=True)
    return dev < 1e-3


def _feat_one(smi):
    """worker: features + per-node canonical rank, H count and exchangeable flag"""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        node, src, dst, edge = featurize_smiles(smi)
        m = so.label_mol(smi)
        if m is None or m.GetNumAtoms() != node.shape[0]:
            raise ValueError("mismatch")
        ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
        nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()], dtype=np.int32)
        ex = np.array([a.GetAtomicNum() in EXCHANGEABLE for a in m.GetAtoms()], dtype=np.int32)
        return smi, node, np.asarray(src), np.asarray(dst), edge, np.asarray(ranks), nh, ex
    except Exception:
        return (smi,) + (None,) * 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs / spot checks")
    ap.add_argument("--molecules", type=Path, default=None, help="predict only the SMILES listed in this file")
    a = ap.parse_args()
    import torch
    oracle = load_oracle(a.ckpt)
    if not validate(oracle, a.ckpt):
        sys.exit("SGNN 2022 checkpoint check FAILED: not writing predictions")
    dev = a.device if torch.cuda.is_available() else "cpu"
    oracle.model.to(dev)
    if a.molecules:
        mols = sorted(set(a.molecules.read_text(encoding="utf-8").split()))
    else:
        mols = sorted(pd.read_csv(a.records, usecols=["cansmi"], engine="pyarrow").cansmi.dropna().unique())
    done = set(pd.read_csv(a.out, usecols=["cansmi"]).cansmi) if a.out.exists() else set()
    todo = [m for m in mols if m not in done][:a.limit or None]
    print(f"molecules {len(mols):,}; already predicted {len(done):,}; to predict {len(todo):,}", flush=True)
    t0 = time.time()
    hdr = not a.out.exists()
    written = failed = 0

    def flush(results):
        nonlocal written, failed, hdr
        good = [r for r in results if r[1] is not None]
        failed += len(results) - len(good)
        if not good:
            return
        nodes, edges, srcs, dsts, nb = [], [], [], [], []
        off = 0
        for gi, (smi, node, src, dst, edge, ranks, nh, ex) in enumerate(good):
            n = node.shape[0]
            nodes.append(torch.as_tensor(node, dtype=torch.float32))
            edges.append(torch.as_tensor(edge, dtype=torch.float32))
            srcs.append(torch.as_tensor(src, dtype=torch.long) + off)
            dsts.append(torch.as_tensor(dst, dtype=torch.long) + off)
            nb.append(torch.full((n,), gi, dtype=torch.long))
            off += n
        with torch.no_grad():
            pred = oracle.model(torch.cat(nodes).to(dev), torch.cat(srcs).to(dev), torch.cat(dsts).to(dev),
                                torch.cat(edges).to(dev), torch.cat(nb).to(dev), len(good))
        pred = (pred * oracle.y_std + oracle.y_mean).float().cpu().numpy()
        rows, pos = [], 0
        for smi, node, src, dst, edge, ranks, nh, ex in good:
            n = node.shape[0]
            p = pred[pos:pos + n]
            pos += n
            acc = {}
            for i in range(n):
                if nh[i] > 0:
                    vals, cnt, e = acc.get(int(ranks[i]), ([], 0, 0))
                    vals.append(float(p[i]))
                    acc[int(ranks[i])] = (vals, cnt + int(nh[i]), e | int(ex[i]))
            for rank, (vals, cnt, e) in acc.items():
                rows.append((smi, rank, round(float(np.mean(vals)), 4), cnt, e))
        pd.DataFrame(rows, columns=["cansmi", "rank", "pred_ppm", "n_h", "exch"]).to_csv(a.out, mode="a", index=False,
                                                                                       header=hdr)
        hdr = False
        written += len(rows)

    with ProcessPoolExecutor(max_workers=a.procs) as pool:
        step = a.batch * a.procs
        for b in range(0, len(todo), step):
            results = list(pool.map(_feat_one, todo[b:b + step], chunksize=64))
            for i in range(0, len(results), a.batch):
                flush(results[i:i + a.batch])
            n = b + min(step, len(todo) - b)
            rate = n / max(time.time() - t0, 1e-9)
            print(f"  ... {n:,}/{len(todo):,} ({rate:.0f} mol/s, eta {(len(todo) - n) / max(rate, 1) / 60:.0f} min)",
                  flush=True)
    print(f"done: {written:,} environment predictions, {failed:,} molecules not featurisable -> {a.out} "
          f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
