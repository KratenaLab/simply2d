"""Pack a cleaned heteronucleus corpus (19F, 31P, 11B, 29Si) into a graph store with the 13C store's schema (SI S2.6).

Same featuriser, PE sidecar and solvent ids as the 13C store (simply2d/build_store.py, rdkit-cip-v1 via
simply2d/rdkit_cip_dump_canonical.py), so the GraphGPS trunk reads it unchanged. What differs:

  * Labels on the heteronucleus (atomic number --z), not on carbon. From records with one environment and one line
    (n_envs == 1 and n_peaks == 1): one label per (molecule, canonical rank), the median over replicate records.
    Symmetry-equivalent atoms share the label.
  * Set supervision for multi-environment records with exactly as many lines as environments (n_envs == n_peaks >= 2):
    written to setsup.csv (graph index, lines); train_het.py matches them by sorting (1D optimal assignment). Records
    with fewer or more lines than environments are skipped (overlap, missing or extra lines).
  * The split keeps every comparator clean. Codes in split.npy:
        0 train
        1 val   - validation molecules of the fixed per-nucleus split (--split json, val_mols; SI S2.6)
        2 test  - test molecules of the fixed per-nucleus split (test_mols); without --split: a 10 % hash test
        3 test  - NMRNet++ ShiftDB-Lit test molecules (--npp_keys, set == test) not already 1/2
        4 test  - our nmrshiftdb2 hold-out (--holdout, split != anchor) not 1/2/3
        5 test  - --extra_labels molecules of a hash-split source (Rao PFAS) in its 10 % test part, not 1-4
    Molecules are matched on the connectivity key (InChIKey[:14], simply2d/build_store.conn_key). Only code 0 trains.
    heldout.csv records every membership (a molecule can sit in several sets).
  * --extra_labels (curation/heteronuclei/f19_external.py: cansmi, rank, delta, solvent, source): assigned labels from
    other sources, merged into the label table (median per molecule and rank over all sources). nmrshiftdb2 molecules
    follow the split above (anchors train); molecules of other sources found nowhere else get hash_fold (val 1 / test 5).

Inputs : --records   cleaned corpus (doi, cansmi, solvent, n_envs or n_f_envs or n_env, [rank], [n_peaks], shifts)
         --split     held-out split json of the per-nucleus split (heldout_split.py: val_mols / test_mols); absent: hash split
         --npp_keys  NMRNet++ ShiftDB-Lit membership (nmrnetpp_keys.py: conn_key, set = train | test)
         --holdout   the nmrshiftdb2 split (training/make_nmrshiftdb2_split.py: conn_key, split)
Outputs: the store dir (node_feat, edge_feat, edge_src, edge_dst, node_ptr, edge_ptr, y, mask, split .npy; smiles.txt;
         solvent.npy + solvent_meta.json; setsup.csv; heldout.csv; store_meta.json; build_report.txt).
         Then build the PE sidecar: python simply2d/build_pe_sidecar.py --store <store> --procs 4

usage: python build_het_store.py --z 5 --records b11_records_cleaned.csv --split b11_heldout_split.json \
           --npp_keys nmrnetpp_keys_B.csv --holdout nmrshiftdb2_split.csv --store store_b11 [--procs 4]
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SIMPLY2D = Path(__file__).resolve().parents[2] / "simply2d"
sys.path.insert(0, str(SIMPLY2D))
from build_store import conn_key, majority_solvent  # noqa: E402
from gpfd import read_gpfd  # noqa: E402
from solvents import NAMES, ID, normalize  # noqa: E402

FEAT = SIMPLY2D / "rdkit_cip_dump_canonical.py"
FOLD_NAMES = ["train", "val", "test", "test_nmrnetpp", "test_db2_holdout", "test_extra_hash"]


def _rdkit(args):
    """(smiles, z) -> (ranks, is_target, z array, bond set, conn key) in RDKit atom order."""
    smi, z_t = args
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    ranks = np.array(list(Chem.CanonicalRankAtoms(m, breakTies=False)), np.int32)
    z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], np.uint8)
    bonds = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                   for b in m.GetBonds())
    return ranks, z == z_t, z, bonds, conn_key(m)


def _sole_rank(args):
    """canonical rank of the only environment of element z in the molecule, else None"""
    smi, z_t = args
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    rk = {int(r) for r, a in zip(Chem.CanonicalRankAtoms(m, breakTies=False), m.GetAtoms()) if a.GetAtomicNum() == z_t}
    return rk.pop() if len(rk) == 1 else None


def hash_fold(key, salt="chemgraf-het-split-2026-10-25"):
    """10 % test (2) / 10 % val (1) / train (0) by connectivity key; the salt string is part of the split definition"""
    h = int(hashlib.sha256((salt + key).encode()).hexdigest(), 16) % 10
    return 2 if h == 0 else 1 if h == 1 else 0


def _key(smi):
    m = Chem.MolFromSmiles(smi)
    return conn_key(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=int, required=True, help="atomic number of the nucleus (9 F, 15 P, 5 B, 14 Si)")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=None, help="held-out split json (val_mols / test_mols)")
    ap.add_argument("--npp_keys", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--extra_labels", type=Path, default=None, help="assigned labels from other sources (see above)")
    a = ap.parse_args()
    a.store.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = []

    def say(s):
        print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
        rep.append(s)

    rec = pd.read_csv(a.records, low_memory=False)
    say(f"records {a.records.name}: {len(rec):,} on {rec.cansmi.nunique():,} molecules")
    # 19F corpus schema: n_f_envs, each line written "low:high" (identical in the cleaned corpus) -> one value
    if "n_f_envs" in rec:
        rec["n_envs"] = rec["n_f_envs"]
        rec["shifts"] = rec.shifts.astype(str).map(
            lambda L: ";".join(f"{np.mean([float(v) for v in p.split(':')]):.2f}" for p in L.split(";")))
    # 31P corpus schema (Ilm-NMR-P31 + NMRexp): n_env, no n_peaks, no rank (Ilm molecules carry one P environment)
    if "n_envs" not in rec:
        rec["n_envs"] = rec["n_env"]
    if "n_peaks" not in rec:
        rec["n_peaks"] = rec.shifts.astype(str).str.count(";") + 1
    if "rank" not in rec:
        one = rec.loc[rec.n_envs == 1, "cansmi"].unique().tolist()
        with Pool(a.procs) as pool:
            sole = dict(zip(one, pool.map(_sole_rank, [(s, a.z) for s in one], chunksize=256)))
        rec["rank"] = rec.cansmi.map(sole).fillna(-1).astype(int)
        say(f"rank derived for single-environment molecules: {sum(v is not None for v in sole.values()):,} of {len(one):,}")
        rec = rec[(rec.n_envs != 1) | (rec["rank"] >= 0)]
    single = rec[(rec.n_envs == 1) & (rec.n_peaks == 1)].copy()
    single["delta"] = single.shifts.astype(str).astype(float)
    lab = single.groupby(["cansmi", "rank"]).delta.median().reset_index()
    extra_src = {}
    if a.extra_labels is not None:
        ex = pd.read_csv(a.extra_labels)
        n_corp = len(lab)
        lab = (pd.concat([single[["cansmi", "rank", "delta"]], ex[["cansmi", "rank", "delta"]]])
               .groupby(["cansmi", "rank"]).delta.median().reset_index())
        corpus_mols = set(rec.cansmi)
        extra_src = {s: src for s, src in zip(ex.cansmi, ex.source) if s not in corpus_mols}
        say(f"extra labels {a.extra_labels.name}: {len(ex):,} environments on {ex.cansmi.nunique():,} molecules "
            f"({len(extra_src):,} molecules new to the corpus); label table {n_corp:,} -> {len(lab):,}")
        exs = ex.groupby("cansmi").solvent.first().to_dict()
    multi = rec[(rec.n_envs >= 2) & (rec.n_envs == rec.n_peaks)]
    skipped = len(rec) - len(single) - len(multi)
    say(f"labels: {len(lab):,} (molecule, rank) from {len(single):,} single-environment records; "
        f"set supervision: {len(multi):,} multi-environment records; skipped (peaks != envs): {skipped:,}")

    mols = sorted(set(lab.cansmi) | set(multi.cansmi))
    with Pool(a.procs) as pool:
        rd = pool.map(_rdkit, [(s, a.z) for s in mols], chunksize=256)
        # comparator membership on the connectivity key; test wins over val
        spec = {}
        if a.split is not None:
            sp = json.loads(a.split.read_text())
            for name, code in (("val_mols", 1), ("test_mols", 2)):
                for k in pool.map(_key, sp[name], chunksize=256):
                    if k is not None:
                        spec[k] = max(code, spec.get(k, 0))
    npk = pd.read_csv(a.npp_keys)
    npp_test = set(npk.loc[npk.set == "test", "conn_key"])
    npp_train = set(npk.loc[npk.set == "train", "conn_key"])
    ho = pd.read_csv(a.holdout)
    db2_hold = set(ho.loc[ho.split != "anchor", "conn_key"])
    say(f"held-out split: {sum(v == 1 for v in spec.values()):,} val / {sum(v == 2 for v in spec.values()):,} test keys; "
        f"NMRNet++ test {len(npp_test):,}, train {len(npp_train):,} keys; nmrshiftdb2 hold-out {len(db2_hold):,} keys")

    by_mol = {}
    for s, r, d in zip(lab.cansmi, lab["rank"], lab["delta"]):
        by_mol.setdefault(s, []).append((int(r), float(d)))
    rec["solv"] = rec.solvent.map(normalize)
    solv_of = rec.groupby("cansmi").solv.agg(lambda s: majority_solvent(list(s))).to_dict()
    if extra_src:
        for s_ in extra_src:
            solv_of[s_] = normalize(exs.get(s_, "")) if isinstance(exs.get(s_), str) else None

    tmp = a.store / "_dump"
    tmp.mkdir(exist_ok=True)
    sf, df_ = tmp / "mols.txt", tmp / "mols.gpfd"
    sf.write_text("\n".join(mols) + "\n", encoding="ascii")
    subprocess.run([sys.executable, str(FEAT), str(sf), str(df_), "--threads", str(a.procs)],
                   check=True, capture_output=True)
    fid, feats = read_gpfd(df_)
    assert len(feats) == len(mols)

    nodes, edges, srcs, dsts, ys, masks = [], [], [], [], [], []
    node_ptr, edge_ptr = [0], [0]
    keep, fold, solv, flags = [], [], [], []
    why = Counter()
    n_lab = n_miss = 0
    gidx = {}
    for smi, f, r in zip(mols, feats, rd):
        if r is None:
            why["RDKit unparseable"] += 1
            continue
        if f is None:
            why["featurizer could not featurize"] += 1
            continue
        if f["n_invalid"] > 0:
            why["out-of-domain feature (n_invalid)"] += 1
            continue
        ranks, is_t, z, bonds, key = r
        if len(f["z"]) != len(z) or not np.array_equal(f["z"], z):
            why["alignment: atoms"] += 1
            continue
        E = len(f["src"]) // 2
        if sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(f["src"][:E], f["dst"][:E])) != bonds:
            why["alignment: bond set"] += 1
            continue
        if len(f["src"]) == 0:
            why["no bonds (trainer cannot batch)"] += 1
            continue
        V = len(z)
        y = np.zeros(V, np.float32)
        mask = np.zeros(V, bool)
        for rank, d in by_mol.get(smi, ()):
            idx = np.nonzero((ranks == rank) & is_t)[0]
            if idx.size == 0:
                n_miss += 1
                continue
            y[idx] = d
            mask[idx] = True
        n_lab += int(mask.sum())
        code = spec.get(key, 0) if a.split is not None else hash_fold(key)
        if code == 0 and key in npp_test:
            code = 3
        if code == 0 and key in db2_hold:
            code = 4
        if code == 0 and extra_src.get(smi, "nmrshiftdb2") != "nmrshiftdb2":
            code = {0: 0, 1: 1, 2: 5}[hash_fold(key)]
        gidx[smi] = len(keep)
        nodes.append(f["node"]); edges.append(f["edge"])
        srcs.append(f["src"] + np.int32(node_ptr[-1])); dsts.append(f["dst"] + np.int32(node_ptr[-1]))
        ys.append(y); masks.append(mask)
        node_ptr.append(node_ptr[-1] + V); edge_ptr.append(edge_ptr[-1] + len(f["src"]))
        keep.append(smi); fold.append(code)
        solv.append(ID[solv_of.get(smi) or "unknown"])
        flags.append({"smiles": smi, "conn_key": key, "fold": code, "spec": spec.get(key, -1),
                      "npp_test": key in npp_test, "npp_train": key in npp_train, "db2_holdout": key in db2_hold,
                      "extra_source": extra_src.get(smi, "")})
    for k, v in why.most_common():
        say(f"dropped - {k}: {v:,}")
    say(f"label ranks with no target atom: {n_miss:,}")

    out = {"node_feat": np.concatenate(nodes), "edge_feat": np.concatenate(edges),
           "edge_src": np.concatenate(srcs).astype(np.int32), "edge_dst": np.concatenate(dsts).astype(np.int32),
           "node_ptr": np.array(node_ptr, np.int64), "edge_ptr": np.array(edge_ptr, np.int64),
           "y": np.concatenate(ys), "mask": np.concatenate(masks), "split": np.array(fold, np.int8)}
    for k, v in out.items():
        np.save(a.store / f"{k}.npy", v)
    (a.store / "smiles.txt").write_text("\n".join(keep), encoding="ascii")
    np.save(a.store / "solvent.npy", np.array(solv, np.int8))
    sc = Counter(solv)
    (a.store / "solvent_meta.json").write_text(json.dumps({
        "names": NAMES, "rule": "majority REPORTED solvent of the molecule's spectra",
        "counts": {NAMES[k]: v for k, v in sorted(sc.items())}}, indent=1))
    ss = [(gidx[s], p, normalize(sv)) for s, p, sv in zip(multi.cansmi, multi.shifts.astype(str), multi.solvent)
          if s in gidx]
    pd.DataFrame(ss, columns=["graph", "peaks", "solvent"]).to_csv(a.store / "setsup.csv", index=False)
    pd.DataFrame(flags).to_csv(a.store / "heldout.csv", index=False)
    split = out["split"]
    counts = {n: int((split == c).sum()) for c, n in enumerate(FOLD_NAMES)}
    lab_by = {n: int(sum(out["mask"][node_ptr[g]:node_ptr[g + 1]].sum() for g in np.nonzero(split == c)[0]))
              for c, n in enumerate(FOLD_NAMES)}
    meta = {"nucleus_z": a.z, "featurizer": fid, "records": a.records.name,
            "heldout_split": a.split.name if a.split else None, "nmrnetpp_keys": a.npp_keys.name,
            "split": "0 train / 1 val / 2 test / 3 NMRNet++ test / 4 nmrshiftdb2 hold-out / 5 extra-source hash test",
            "extra_labels": a.extra_labels.name if a.extra_labels else None,
            "n_graphs": len(keep), "counts": counts, "labelled_nodes": lab_by, "set_spectra": len(ss),
            "dropped": dict(why), "store_gb": round(sum(v.nbytes for v in out.values()) / 1e9, 3)}
    (a.store / "store_meta.json").write_text(json.dumps(meta, indent=1))
    say("graphs " + " / ".join(f"{k} {v:,}" for k, v in counts.items()))
    say("labelled nodes " + " / ".join(f"{k} {v:,}" for k, v in lab_by.items()) + f"; set spectra {len(ss):,}")
    say("graph solvents: " + ", ".join(f"{NAMES[k]} {v:,}" for k, v in sc.most_common(6)))
    (a.store / "build_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
