"""Set-supervision side file of a store (SI S4.4): every training record's printed peak list aligned to its
graph, with the carbon-environment grouping the matching needs and the record kind (square: as many lines as
environments; more lines; fewer lines). Written to <store>/<--out-name>.npz.

  python prepare_set_supervision.py --store <store> --records <store>/records_train.csv --kinds all --out-name setsup_r0.npz
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "data/nmr13c/nmrexp/c13_records.csv"
CARBON = 6


def env_groups(arg):
    """(carbon node indices, group id per carbon) in store node order.
    `arg` = smiles, or (smiles, per-node topicity flags): with flags, a
    diastereotopic twin pair (flags 1 = pro-R, 2 = pro-S) becomes TWO
    environments, so a record that reports both peaks is SQUARE and the set
    term supervises the split (optional; not used by the paper models)."""
    smi, flags = (arg if isinstance(arg, tuple) else (arg, None))
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    m = Chem.RemoveHs(m)
    ranks = [int(x) for x in Chem.CanonicalRankAtoms(m, breakTies=False)]
    idx = [i for i, a in enumerate(m.GetAtoms())
           if a.GetAtomicNum() == CARBON]
    if not idx:
        return None
    uniq = {}
    gid = []
    for i in idx:
        r = ranks[i]
        if flags is not None and i < len(flags) and int(flags[i]) in (1, 2):
            r = (r, int(flags[i]))          # a named twin is its own environment
        if r not in uniq:
            uniq[r] = len(uniq)
        gid.append(uniq[r])
    return np.array(idx, np.int32), np.array(gid, np.int32), len(uniq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path,
                    default=Path("store"))
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--kinds", choices=("square", "all"), default="all",
                    help="square = square records only; all = "
                         "also the degenerate and extra-peak records")
    ap.add_argument("--out-name", default="setsup_all.npz")
    ap.add_argument("--topicity", action="store_true",
                    help="split diastereotopic twins into separate environments using <store>/topicity.npy "
                         "(optional; not used by the paper models)")
    ap.add_argument("--records", type=Path, default=RECORDS,
                    help="peak-list records; the paper pipeline passes "
                         "<store>/records_train.csv")
    a = ap.parse_args()
    t0 = time.time()

    smiles = (a.store / "smiles.txt").read_text(encoding="ascii").splitlines()
    pos = {s: i for i, s in enumerate(smiles)}
    print(f"store: {len(smiles):,} graphs", flush=True)

    recs = pd.read_csv(a.records, usecols=["cansmi", "n_peaks", "shifts",
                                         "n_c_envs", "solvent"])
    # per-spectrum solvent id (simply2d/solvents.py); the trainer masks
    # spectra whose solvent differs from the graph's (store/solvent.npy) when
    # the model is solvent-conditioned, so a DMSO peak list never trains a
    # CDCl3-conditioned forward pass
    from solvents import solvent_id
    recs["solvent_id"] = recs["solvent"].map(solvent_id).astype(np.int8)
    recs = recs[recs["cansmi"].isin(pos)]
    if a.kinds == "square":
        square = recs[recs["n_c_envs"] == recs["n_peaks"]]
    else:
        square = recs
    n_sq = int((recs["n_c_envs"] == recs["n_peaks"]).sum())
    n_dg = int((recs["n_c_envs"] > recs["n_peaks"]).sum())
    n_ex = int((recs["n_c_envs"] < recs["n_peaks"]).sum())
    print(f"records in this store: {len(recs):,}  "
          f"square {n_sq:,} ({n_sq/max(len(recs),1):.3f})  "
          f"degenerate {n_dg:,} ({n_dg/max(len(recs),1):.3f})  "
          f"extra-peak {n_ex:,} ({n_ex/max(len(recs),1):.3f})", flush=True)
    print(f"emitting kinds: {a.kinds}", flush=True)

    mols = sorted(square["cansmi"].unique())
    print(f"molecules to group: {len(mols):,}", flush=True)
    work = mols
    if a.topicity:
        topo = np.load(a.store / "topicity.npy")
        nptr = np.load(a.store / "node_ptr.npy")
        work = [(smi, topo[nptr[pos[smi]]:nptr[pos[smi] + 1]]) for smi in mols]
        print(f"topicity: {int(((topo == 1) | (topo == 2)).sum()) // 2:,} named twin pairs in the store", flush=True)
    groups = {}
    with Pool(a.procs) as pool:
        for smi, g in zip(mols, pool.imap(env_groups, work, chunksize=256)):
            if g is not None:
                groups[smi] = g

    g_idx, c_ptr, c_nodes, c_gid = [], [0], [], []
    p_ptr, peaks, kinds, solv = [0], [], [], []
    n_skip = 0
    for r in square.itertuples(index=False):
        g = groups.get(r.cansmi)
        if g is None:
            n_skip += 1
            continue
        idx, gid, n_env = g
        try:
            pk = np.array(sorted(float(x) for x in str(r.shifts).split(";")),
                          dtype=np.float32)
        except ValueError:
            n_skip += 1
            continue
        # A SQUARE record's peak count must equal the structure's env count,
        # or the peaks belong to a different molecule than the graph we
        # grouped. For the other kinds the counts differ BY DEFINITION, so
        # only the square case can be checked this way.
        if len(pk) == n_env:
            kind = 0
        elif n_env > len(pk):
            kind = 1
        else:
            kind = 2
        if a.kinds == "square" and kind != 0:
            n_skip += 1
            continue
        kinds.append(kind)
        solv.append(int(r.solvent_id))
        g_idx.append(pos[r.cansmi])
        c_nodes.append(idx)
        c_gid.append(gid)
        c_ptr.append(c_ptr[-1] + len(idx))
        peaks.append(pk)
        p_ptr.append(p_ptr[-1] + len(pk))

    out = dict(
        graph=np.array(g_idx, np.int32),
        carbon_node=np.concatenate(c_nodes).astype(np.int32),
        carbon_gid=np.concatenate(c_gid).astype(np.int32),
        carbon_ptr=np.array(c_ptr, np.int64),
        peaks=np.concatenate(peaks).astype(np.float32),
        peak_ptr=np.array(p_ptr, np.int64),
        kind=np.array(kinds, np.int8),
        solvent=np.array(solv, np.int8),
    )
    dst = a.store / a.out_name
    np.savez(dst, **out)
    print(f"\nemitted {len(g_idx):,} spectra ({n_skip:,} skipped: "
          f"ungroupable, unparseable peaks, or env/peak count disagreement)",
          flush=True)
    kk = out["kind"]
    print(f"  distinct molecules {len(set(g_idx)):,}, "
          f"carbon nodes {len(out['carbon_node']):,}, "
          f"peaks {len(out['peaks']):,}")
    for k, nm in ((0, "square"), (1, "degenerate"), (2, "extra-peak")):
        print(f"    kind {k} {nm:11s}: {int((kk == k).sum()):,} spectra")
    print(f"wrote {dst} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
