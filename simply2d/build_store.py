"""Pack one label round into a Simply2D training store (SI S4.1-S4.2, S4.5).

  * Features: RDKit, written by the --exe feature dump (rdkit_cip_dump_canonical.py: the SGNN 2022 atom / bond one-hots
    with CIP R/S and E/Z labels in the stereo columns). A molecule whose element sequence or bond set differs from
    RDKit's own reading is dropped (counted).
  * Label space: RDKit canonical ranks without tie-breaking; symmetry-equivalent carbons share one label.
  * Split by connectivity key (InChIKey block 1), hash-assigned with a fixed salt: --split 80 (sha256 % 10: 0 test,
    1 val, else train), 90 (90/5/5, used by the ablations) or 98 (98/1/1, nested inside 90, used by the paper models);
    --hold_keys keeps the listed keys in their 80/10/10 fold (they never move into train when 90 or 98 enlarges it;
    a listed key whose 80/10/10 fold is train stays in train). The benchmark sets are novel by construction: OL500 and
    NP400 share no connectivity key with any training source (benchmarks/overlap.py). Stereoisomers share a fold.
  * Solvent per graph: the majority reported solvent over the molecule's spectra (solvents.py classes).
  * Anchors (make_anchors_13c.py): an nmrshiftdb2 anchor label replaces the round's assigned label of the same
    (molecule, rank); complete anchor spectra join the records the set term reads.
  * --nucleus h1: labels on every heavy atom that carries H (mean shift of its protons); split, features and solvent rule
    as for 13C, so a molecule held out for 13C is held out for 1H.
Inputs: --labels (smiles, canonical_rank, delta_ppm), --records (the corpus peak lists), --anchors (anchors_13c.csv +
anchor_spectra_13c.csv). Output: the store folder (node/edge features, pointers, labels, mask, split, smiles.txt,
solvent.npy, records_train.csv, store_meta.json, build_report.txt).

  python build_store.py --labels <labels.csv> --records <records.csv> --anchors <dir> --store <dir>
                        --split 98 --hold_keys <benchmark_keys.txt> [--nucleus h1]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sgnn_reference import mark_stereo  # noqa: E402
from solvents import NAMES, ID, normalize  # noqa: E402
from gpfd import read_gpfd  # noqa: E402

# feature dump used for every store of the paper (predict.py and training/run_chain.sh pass it explicitly)
EXE = HERE / "rdkit_cip_dump_canonical.py"
# fixed salt string; part of the published split definition
SALT = "chemgraf-c13-store-2026-10-19"
CARBON = 6
CHUNK = 100_000


def conn_key(m):
    """InChIKey connectivity block (stereo-free SMILES fallback when InChI
    fails)."""
    try:
        k = Chem.MolToInchiKey(m)
        if k:
            return k[:14]
    except Exception:
        pass
    m2 = Chem.Mol(m)
    Chem.RemoveStereochemistry(m2)
    return "SMI:" + Chem.MolToSmiles(m2)


def fold_of_key(key, split=80, hold=frozenset()):
    """80: sha256 % 10 -> 0 test, 1 val, else train. 90: nested -- keys with
    sha256 % 20 in {10, 11} (half of test / val) move to train, EXCEPT benchmark keys (`hold`), which keep their fold.
    98 (the paper models; the ablations use 90): nested inside 90 -- test = % 100 == 0,
    val = % 100 == 1, everything else train, again EXCEPT benchmark keys, which keep their 80/10/10 fold."""
    h = int(hashlib.sha256((SALT + key).encode()).hexdigest(), 16)
    if split == 90 and h % 20 in (10, 11) and key not in hold:
        return 0
    if split == 98 and key not in hold:
        return 2 if h % 100 == 0 else (1 if h % 100 == 1 else 0)
    h %= 10
    return 2 if h == 0 else (1 if h == 1 else 0)


def _rdkit(smi):
    """Label space + alignment reference: (ranks, is_c, z, bonds, key)."""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        Chem.SanitizeMol(m)
        mark_stereo(m)
        m = Chem.RemoveHs(m)
        ranks = np.asarray(Chem.CanonicalRankAtoms(m, breakTies=False), np.int32)
        z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], np.uint8)
        bonds = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                        max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in m.GetBonds())
        nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()], np.int16)
        return ranks, z == CARBON, z, bonds, conn_key(m), nh
    except Exception:
        return None


def majority_solvent(names):
    known = [n for n in names if n != "unknown"]
    return Counter(known or names).most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--anchors", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=16, help="featurizer threads")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs: first N molecules")
    ap.add_argument("--nucleus", choices=["c13", "h1"], default="c13")
    ap.add_argument("--split", type=int, choices=[80, 90, 98], default=80,
                    help="90 = nested 90/5/5 (ablations); 98 = nested 98/1/1 (final models); both need --hold_keys")
    ap.add_argument("--hold_keys", type=Path, default=None,
                    help="benchmark connectivity keys (make_benchmark_keys.py); never moved into train")
    ap.add_argument("--exe", type=Path, default=EXE,
                    help="featurizer writing GPFD; the paper's RDKit features: "
                         "rdkit_cip_dump_canonical.py")
    a = ap.parse_args()
    a.store.mkdir(parents=True, exist_ok=True)
    tmp = a.store / "_dump"
    tmp.mkdir(exist_ok=True)
    t0 = time.time()
    rep = []

    def say(s):
        print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
        rep.append(s)

    # --- records: cleaned NMRexp peak lists + anchor spectra ----------------
    rec = pd.read_csv(a.records)
    bad = rec["shifts"].astype(str).map(
        lambda s: not all(t.replace(".", "", 1).replace("-", "", 1).isdigit()
                          for t in s.split(";")))
    say(f"records {a.records.name}: {len(rec):,}; dropped with an unparseable "
        f"peak list: {int(bad.sum())} ({', '.join(rec.loc[bad, 'doi'].astype(str).head(5))})")
    rec = rec[~bad]
    sfx = {"c13": "13c", "h1": "h1"}[a.nucleus]   # file names: anchors_13c.csv / anchors_h1.csv
    anc_spec = pd.read_csv(a.anchors / f"anchor_spectra_{sfx}.csv")
    rec = pd.concat([rec, anc_spec[rec.columns]], ignore_index=True)
    say(f"  + {len(anc_spec):,} anchor spectra -> {len(rec):,} records for the set loss")

    # --- labels: the round's assignment, anchors win per (molecule, rank) ---
    lab = pd.read_csv(a.labels)
    lab = lab.rename(columns={"cansmi": "smiles", "rank": "canonical_rank", "delta": "delta_ppm"})[
        ["smiles", "canonical_rank", "delta_ppm"]]
    anc = pd.read_csv(a.anchors / f"anchors_{sfx}.csv")
    key_l = pd.MultiIndex.from_frame(lab[["smiles", "canonical_rank"]])
    key_a = pd.MultiIndex.from_frame(anc[["smiles", "canonical_rank"]])
    over = key_l.isin(key_a)
    say(f"round labels {a.labels.name}: {len(lab):,} envs on {lab['smiles'].nunique():,} "
        f"molecules; anchors {len(anc):,} envs on {anc['smiles'].nunique():,}; "
        f"round labels replaced by an anchor: {int(over.sum()):,}")
    lab = pd.concat([lab[~over], anc[["smiles", "canonical_rank", "delta_ppm"]]],
                    ignore_index=True)

    mols = sorted(set(rec["cansmi"]) | set(lab["smiles"]))
    if a.limit:
        mols = mols[:a.limit]
    keep_set = set(mols)
    say(f"molecules to pack: {len(mols):,}")

    by_mol = {}
    for smi, r, d in zip(lab["smiles"].to_numpy(), lab["canonical_rank"].to_numpy(),
                         lab["delta_ppm"].to_numpy()):
        if smi in keep_set:
            by_mol.setdefault(smi, []).append((int(r), float(d)))
    rec["solv"] = rec["solvent"].map(normalize)
    solv_of = rec.groupby("cansmi")["solv"].agg(lambda s: majority_solvent(list(s))).to_dict()
    anc_solv = anc.drop_duplicates("smiles").set_index("smiles")["solvent"].to_dict()
    del lab

    hold = frozenset()
    if a.split in (90, 98):
        if a.hold_keys is None:
            sys.exit(f"--split {a.split} needs --hold_keys (keys that must keep their 80/10/10 fold)")
        hold = frozenset(a.hold_keys.read_text(encoding="ascii").split())
        say(f"split {a.split}: {len(hold):,} benchmark keys held in their 80/10/10 fold")

    # --- RDKit side (label space, key, alignment reference) -----------------
    with Pool(a.procs) as pool:
        rd = pool.map(_rdkit, mols, chunksize=512)
    say(f"RDKit pass done; unparseable: {sum(r is None for r in rd):,}")

    # --- features (GPFD dump), in chunks -------------------------------------
    nodes, edges, srcs, dsts = [], [], [], []
    ys, masks, node_ptr, edge_ptr = [], [], [0], [0]
    keep_smiles, keep_fold, keep_solv = [], [], []
    why = Counter()
    n_lab_nodes = n_rank_miss = 0
    fid = None
    for c0 in range(0, len(mols), CHUNK):
        chunk = mols[c0:c0 + CHUNK]
        sf, df_ = tmp / "chunk.txt", tmp / "chunk.gpfd"
        sf.write_text("\n".join(chunk) + "\n", encoding="ascii")
        cmd = [sys.executable, str(a.exe)] if a.exe.suffix == ".py" else [str(a.exe)]
        subprocess.run(cmd + [str(sf), str(df_), "--threads", str(a.threads)],
                       check=True, capture_output=True)
        fid_c, feats = read_gpfd(df_)
        if fid is None:
            fid = fid_c
        assert fid_c == fid and len(feats) == len(chunk)
        for smi, f, r in zip(chunk, feats, rd[c0:c0 + CHUNK]):
            if r is None:
                why["RDKit unparseable"] += 1
                continue
            if f is None:
                why["featurizer could not featurize"] += 1
                continue
            if f["n_invalid"] > 0:
                # element/charge/degree/valence outside the one-hot lists:
                # out of the featurizer's domain
                why["out-of-domain feature (n_invalid)"] += 1
                continue
            ranks, is_c, z, bonds, key, nh = r
            is_t = is_c if a.nucleus == "c13" else nh > 0
            if len(f["z"]) != len(z):
                why["alignment: atom count"] += 1
                continue
            if not np.array_equal(f["z"], z):
                why["alignment: element order"] += 1
                continue
            E = len(f["src"]) // 2
            eb = sorted((min(int(u), int(v)), max(int(u), int(v)))
                        for u, v in zip(f["src"][:E], f["dst"][:E]))
            if eb != bonds:
                why["alignment: bond set"] += 1
                continue
            if len(f["src"]) == 0:
                why["no bonds (trainer cannot batch)"] += 1
                continue
            V = len(z)
            y = np.zeros(V, np.float32)
            mask = np.zeros(V, bool)
            for rank, delta in by_mol.get(smi, ()):
                idx = np.nonzero((ranks == rank) & is_t)[0]
                if idx.size == 0:
                    n_rank_miss += 1
                    continue
                y[idx] = delta  # symmetry-equivalent atoms share one shift
                mask[idx] = True
            n_lab_nodes += int(mask.sum())
            nodes.append(f["node"])
            edges.append(f["edge"])
            srcs.append(f["src"] + np.int32(node_ptr[-1]))
            dsts.append(f["dst"] + np.int32(node_ptr[-1]))
            ys.append(y)
            masks.append(mask)
            node_ptr.append(node_ptr[-1] + V)
            edge_ptr.append(edge_ptr[-1] + len(f["src"]))
            keep_smiles.append(smi)
            keep_fold.append(fold_of_key(key, a.split, hold))
            s_name = solv_of.get(smi) or anc_solv.get(smi) or "unknown"
            keep_solv.append(ID[s_name])
        say(f"  packed {min(c0 + CHUNK, len(mols)):,}/{len(mols):,} "
            f"(kept {len(keep_smiles):,})")
    for k, v in why.most_common():
        say(f"dropped — {k}: {v:,}")
    say(f"label ranks with no target atom ({'carbon' if a.nucleus == 'c13' else 'H-bearing atom'}): {n_rank_miss:,}")

    out = {
        "node_feat": np.concatenate(nodes),
        "edge_feat": np.concatenate(edges),
        "edge_src": np.concatenate(srcs).astype(np.int32),
        "edge_dst": np.concatenate(dsts).astype(np.int32),
        "node_ptr": np.array(node_ptr, np.int64),
        "edge_ptr": np.array(edge_ptr, np.int64),
        "y": np.concatenate(ys),
        "mask": np.concatenate(masks),
        "split": np.array(keep_fold, np.int8),
    }
    for k, v in out.items():
        np.save(a.store / f"{k}.npy", v)
    (a.store / "smiles.txt").write_text("\n".join(keep_smiles), encoding="ascii")
    solv = np.array(keep_solv, np.int8)
    np.save(a.store / "solvent.npy", solv)
    sc = Counter(solv.tolist())
    (a.store / "solvent_meta.json").write_text(json.dumps({
        "names": NAMES, "rule": "majority REPORTED solvent of the molecule's spectra",
        "counts": {NAMES[k]: v for k, v in sorted(sc.items())}}, indent=1))
    keep_set = set(keep_smiles)
    rec[rec["cansmi"].isin(keep_set)].drop(columns="solv").to_csv(
        a.store / "records_train.csv", index=False)

    counts = {name: int((out["split"] == sid).sum())
              for sid, name in [(0, "train"), (1, "val"), (2, "test")]}
    lab_by_fold = {name: int(sum(out["mask"][out["node_ptr"][g]:out["node_ptr"][g + 1]].sum()
                                 for g in np.nonzero(out["split"] == sid)[0]))
                   for sid, name in [(0, "train"), (1, "val"), (2, "test")]}
    meta = {
        "built": time.strftime("%Y-%m-%d %H:%M"),
        "featurizer": fid,
        "nucleus": a.nucleus,
        "labels": str(a.labels), "records": str(a.records), "anchors": str(a.anchors),
        "split": (f"connectivity key, sha256('{SALT}' + key) % 10: 0 test, 1 val, else train"
                  + ("; 90/5/5: % 20 in {10, 11} -> train unless a benchmark key" if a.split == 90 else "")
                  + ("; 98/1/1: % 100 == 0 test, == 1 val, else train, unless a benchmark key" if a.split == 98 else "")),
        "split_pct": a.split, "hold_keys": str(a.hold_keys) if a.hold_keys else None,
        "n_graphs": len(keep_smiles), "counts": counts,
        "labelled_nodes": lab_by_fold,
        "dropped": dict(why),
        "store_gb": round(sum(v.nbytes for v in out.values()) / 1e9, 2),
    }
    (a.store / "store_meta.json").write_text(json.dumps(meta, indent=1))
    say(f"graphs {len(keep_smiles):,} -> " + " / ".join(f"{k} {v:,}" for k, v in counts.items())
        + f"; labelled nodes {n_lab_nodes:,} (" + " / ".join(
            f"{k} {v:,}" for k, v in lab_by_fold.items()) + f"); store {meta['store_gb']} GB")
    say("graph solvents: " + ", ".join(f"{NAMES[k]} {v:,}" for k, v in sc.most_common(8)))
    (a.store / "build_report.txt").write_text("\n".join(rep) + "\n")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
