"""Round 0, step 1 (SI S4.5): SGNN 2022 predictions for every molecule of the training corpus.

The starting model is the published SGNN 13C checkpoint (trained on nmrshiftdb2 only, Apache-2.0), loaded unchanged
with its normalisation (sgnn13c_oracle.py); every molecule is predicted on the GPU.

  python r0_sgnn_predict.py --records <training corpus.csv> --ckpt <SGNN 13C checkpoint> --out <preds.csv>
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sgnn13c_oracle as so  # noqa: E402
from sgnn_reference import featurize_smiles  # noqa: E402

so.CKPT = None                 # checkpoint path, set from --ckpt in main()


def _feat_one(smi):
    """Worker: featurize + rank map."""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        node, src, dst, edge = featurize_smiles(smi)
        m = so.label_mol(smi)
        if m is None or m.GetNumAtoms() != node.shape[0]:
            raise ValueError("mismatch")
        ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
        is_c = np.array([a.GetAtomicNum() == 6 for a in m.GetAtoms()])
        return (smi, node, np.asarray(src), np.asarray(dst), edge,
                np.asarray(ranks), is_c)
    except Exception:
        return (smi, None, None, None, None, None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="smoke runs")
    ap.add_argument("--ckpt", type=Path, required=True,
                    help="SGNN 2022 13C checkpoint 13C_sparsified_proposed_proposed_set2set_1.pt")
    a = ap.parse_args()
    so.CKPT = a.ckpt
    t0 = time.time()

    import torch
    print(f"checkpoint: {so.CKPT}")
    if not so.validate():
        sys.exit("SGNN 2022 checkpoint check FAILED — not writing predictions")
    oracle = so.Sgnn13COracle()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    oracle.model.to(dev)
    print(f"device: {dev}  y_mean {oracle.y_mean:.5f}  y_std {oracle.y_std:.5f}")

    mols = sorted(pd.read_csv(a.records, usecols=["cansmi"])["cansmi"]
                  .dropna().unique())
    print(f"unique molecules in {a.records.name}: {len(mols):,}")
    done = set()
    if a.out.exists():
        done = set(pd.read_csv(a.out, usecols=["cansmi"])["cansmi"])
        print(f"resume: {len(done):,} already predicted")
    todo = [m for m in mols if m not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"to predict: {len(todo):,}", flush=True)

    hdr = not a.out.exists()
    written, failed = 0, 0

    def flush(results):
        nonlocal written, failed, hdr
        good = [r for r in results if r[1] is not None]
        failed += len(results) - len(good)
        if not good:
            return
        nodes, edges, srcs, dsts, nb = [], [], [], [], []
        n_off = 0
        for gi, (smi, node, src, dst, edge, ranks, is_c) in enumerate(good):
            n = node.shape[0]
            nodes.append(torch.as_tensor(node, dtype=torch.float32))
            edges.append(torch.as_tensor(edge, dtype=torch.float32))
            srcs.append(torch.as_tensor(src, dtype=torch.long) + n_off)
            dsts.append(torch.as_tensor(dst, dtype=torch.long) + n_off)
            nb.append(torch.full((n,), gi, dtype=torch.long))
            n_off += n
        with torch.no_grad():
            pred = oracle.model(torch.cat(nodes).to(dev),
                                torch.cat(srcs).to(dev),
                                torch.cat(dsts).to(dev),
                                torch.cat(edges).to(dev),
                                torch.cat(nb).to(dev), len(good))
        pred = (pred * oracle.y_std + oracle.y_mean).float().cpu().numpy()
        rows = []
        pos = 0
        for (smi, node, src, dst, edge, ranks, is_c) in good:
            n = node.shape[0]
            p = pred[pos:pos + n]
            pos += n
            acc = {}
            for i in range(n):
                if is_c[i]:
                    acc.setdefault(int(ranks[i]), []).append(float(p[i]))
            for rank, vals in acc.items():
                rows.append((smi, rank, round(float(np.mean(vals)), 4)))
        part = pd.DataFrame(rows, columns=["cansmi", "rank", "pred_ppm"])
        part.to_csv(a.out, mode="a", index=False, header=hdr)
        hdr = False
        written += len(part)

    B = a.batch
    with ProcessPoolExecutor(max_workers=a.procs) as pool:
        step = B * a.procs
        for b in range(0, len(todo), step):
            block = todo[b:b + step]
            results = list(pool.map(_feat_one, block, chunksize=64))
            for i in range(0, len(results), B):
                flush(results[i:i + B])
            n = b + len(block)
            rate = n / max(time.time() - t0, 1e-9)
            print(f"  ... {n:,}/{len(todo):,} ({rate:.0f} mol/s, "
                  f"eta {(len(todo) - n) / max(rate, 1) / 60:.0f} min)",
                  flush=True)
    print(f"done: {written:,} env predictions, {failed:,} molecules not "
          f"featurizable -> {a.out}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
