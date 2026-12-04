"""nmrshiftdb2 13C anchors for the paper model — the 90 % anchor side only.

As in the CSP5 paper: nmrshiftdb2's atom-assigned shifts are anchors (labels
that need no assignment) and its 10 % molecule-level hold-out is a benchmark
that never enters training. The hold-out is the shared split in
$SIMPLY2D_DATA/nmrshiftdb2_split.csv (make_nmrshiftdb2_split.py), keyed by
connectivity (InChIKey[:14]).

Input : $SIMPLY2D_DATA/nmrshiftdb2_13c.csv — one row per (spectrum, carbon),
        written by extract_nmrshiftdb2_13c.py
        (nmrshiftdb_id, smiles, atom_idx, canonical_rank, shift, solvent,
        spectrum_idx).

Rules:
  * hold-out exclusion by KEY, not by id: the anchor key is recomputed from
    the SMILES with the split's own conn_key function and salt, so an id
    missing from the split file (825 unparseable SD records) or a second id
    with the same connectivity cannot leak a hold-out molecule. Asserted.
  * canonical ranks are checked against the SMILES in the training label space
    (MolFromSmiles -> SanitizeMol -> mark_stereo -> RemoveHs ->
    CanonicalRankAtoms(breakTies=False)): every extractor rank must be a carbon
    rank there (atom_idx is SD-file order, so ranks, not indices, are compared);
    a molecule where one is not is dropped, not repaired.
  * shifts outside [-50, 300] ppm are dropped; per (molecule, rank) the
    spectra collapse to the median, and an environment whose spectra
    disagree by more than 5 ppm is dropped (the corpus rule).

Outputs (in --out):
  anchors_13c.csv          smiles, canonical_rank, delta_ppm, n, solvent
                           (solvent = the molecule's majority REPORTED solvent,
                           normalised by simply2d/solvents.py)
  anchor_spectra_13c.csv   one row per anchor SPECTRUM in the records schema
                           (doi = "nmrshiftdb2:<id>:<spectrum>"), so the set
                           loss sees anchor molecules as square peak lists
  anchors_13c_report.txt

Usage: python training/make_anchors_13c.py --out <dir>
"""
import argparse
import importlib.util
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import os
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simply2d"))
DATA = Path(os.environ.get("SIMPLY2D_DATA", "data"))      # folder with the downloaded and derived data files
from sgnn_reference import mark_stereo  # noqa: E402
from solvents import normalize  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "split", HERE / "make_nmrshiftdb2_split.py")
split_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split_mod)

SRC = DATA / "nmrshiftdb2_13c.csv"
SPLIT = DATA / "nmrshiftdb2_split.csv"
LO, HI, SPREAD = -50.0, 300.0, 5.0


def label_mol(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.SanitizeMol(m)
    mark_stereo(m)
    return Chem.RemoveHs(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = []

    def say(s):
        print(s, flush=True)
        rep.append(s)

    df = pd.read_csv(SRC)
    say(f"nmrshiftdb2 13C rows: {len(df):,} over {df['nmrshiftdb_id'].nunique():,} "
        f"ids / {df['smiles'].nunique():,} SMILES")
    split = pd.read_csv(SPLIT, usecols=["nmrshiftdb_id", "conn_key", "split"])
    holdout_keys = set(split.loc[split["split"] == "holdout", "conn_key"])
    say(f"split file: {len(split):,} ids, {len(holdout_keys):,} hold-out keys")

    # per SMILES: key, hold-out status (by key, recomputed), rank check
    info = {}
    n_bad = Counter()
    for smi in df["smiles"].unique():
        m = label_mol(smi)
        if m is None:
            n_bad["unparseable"] += 1
            continue
        key = split_mod.conn_key(m)
        ranks = np.asarray(Chem.CanonicalRankAtoms(m, breakTies=False))
        info[smi] = (key, split_mod.holdout(key), ranks, m)
    # the recomputed assignment must agree with the split file wherever both exist
    file_key_split = dict(zip(split["conn_key"], split["split"]))
    disagree = sum(1 for k, h, *_ in info.values()
                   if k in file_key_split and (file_key_split[k] == "holdout") != h)
    if disagree:
        sys.exit(f"recomputed hold-out disagrees with the split file on {disagree} keys")

    keep = df[df["smiles"].map(lambda s: s in info and not info[s][1])].copy()
    n_hold = df["smiles"].map(lambda s: s in info and info[s][1]).sum()
    say(f"rows on hold-out molecules (excluded): {int(n_hold):,}; "
        f"unparseable SMILES: {n_bad['unparseable']}")

    # rank check: atom_idx indexes the SD record, not the SMILES, but a
    # canonical rank is independent of atom order — every extractor rank must
    # be a CARBON rank of the SMILES molecule in our label space
    c_ranks_of = {smi: {int(r[at.GetIdx()]) for at in m.GetAtoms() if at.GetAtomicNum() == 6}
                  for smi, (_, _, r, m) in info.items()}
    keep["ok_rank"] = [int(rank) in c_ranks_of[smi]
                       for smi, rank in zip(keep["smiles"], keep["canonical_rank"])]
    bad_mols = set(keep.loc[~keep["ok_rank"], "smiles"])
    say(f"molecules whose extractor rank != training label space (dropped): {len(bad_mols):,}")
    keep = keep[~keep["smiles"].isin(bad_mols)]
    rng_ok = keep["shift"].between(LO, HI)
    say(f"shifts outside [{LO}, {HI}] dropped: {int((~rng_ok).sum()):,}")
    keep = keep[rng_ok]
    keep["solv"] = keep["solvent"].map(normalize)

    # environments: median over spectra, contradictory replicates dropped
    g = keep.groupby(["smiles", "canonical_rank"])["shift"]
    env = g.agg(delta_ppm="median", n="size", lo="min", hi="max").reset_index()
    wild = (env["n"] >= 2) & (env["hi"] - env["lo"] > SPREAD)
    say(f"environments: {len(env):,}; dropped for spectra spread > {SPREAD} ppm: {int(wild.sum()):,}")
    env = env[~wild]
    def majority(s):
        known = [v for v in s if v != "unknown"]  # a reported solvent beats "Unreported"
        return Counter(known or list(s)).most_common(1)[0][0]
    maj = keep.groupby("smiles")["solv"].agg(majority)
    env["solvent"] = env["smiles"].map(maj)
    env = env[["smiles", "canonical_rank", "delta_ppm", "n", "solvent"]]
    env["delta_ppm"] = env["delta_ppm"].round(3)
    env.to_csv(a.out / "anchors_13c.csv", index=False)

    # anchor spectra as records (square: one peak per carbon environment)
    recs = []
    for (nid, sidx, smi), sp in keep.groupby(["nmrshiftdb_id", "spectrum_idx", "smiles"]):
        per_rank = sp.groupby("canonical_rank")["shift"].median()
        _, _, ranks, m = info[smi]
        c_ranks = {int(ranks[at.GetIdx()]) for at in m.GetAtoms() if at.GetAtomicNum() == 6}
        if set(per_rank.index) != c_ranks:
            continue  # incomplete spectrum: not a square peak list
        peaks = sorted(per_rank.to_numpy(), reverse=True)
        recs.append(dict(doi=f"nmrshiftdb2:{nid}:{sidx}", smiles_raw=smi, cansmi=smi,
                         solvent=sp["solvent"].iloc[0], freq_mhz="",
                         n_peaks=len(peaks), shifts=";".join(f"{p:g}" for p in peaks),
                         n_c_atoms=sum(at.GetAtomicNum() == 6 for at in m.GetAtoms()),
                         n_c_envs=len(c_ranks), decl_atom_number="", decl_diff_env=""))
    recs = pd.DataFrame(recs)
    recs.to_csv(a.out / "anchor_spectra_13c.csv", index=False)

    keys = {info[s][0] for s in env["smiles"].unique()}
    leak = keys & holdout_keys
    assert not leak, f"{len(leak)} hold-out keys among the anchors"
    say(f"ANCHORS: {len(env):,} environments on {env['smiles'].nunique():,} molecules "
        f"({len(keys):,} connectivity keys; hold-out keys among them: 0)")
    say(f"anchor spectra (complete, square): {len(recs):,} on {recs['cansmi'].nunique():,} molecules")
    say("anchor molecules by solvent: " + ", ".join(
        f"{k} {v:,}" for k, v in env.drop_duplicates("smiles")["solvent"]
        .value_counts().head(8).items()))
    (a.out / "anchors_13c_report.txt").write_text(
        f"make_anchors_13c.py  {time.strftime('%Y-%m-%d %H:%M')}\n" + "\n".join(rep) + "\n")
    print(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
