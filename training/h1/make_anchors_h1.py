"""nmrshiftdb2 1H anchors (SI S7.1): the 90 % anchor side of the shared nmrshiftdb2 split (training/make_anchors_13c.py
for protons). Anchors replace or add labels in gate_labels.py; complete anchor spectra join the set loss through
simply2d/build_store.py --anchors.

Input : --src  nmrshiftdb2_1h.csv from extract_nmrshiftdb2_1h.py, one row per (spectrum, H-bearing heavy atom)
        --split nmrshiftdb2_split.csv from training/make_nmrshiftdb2_split.py

Rules (as for 13C, scaled to 1H):
  * hold-out exclusion by the recomputed connectivity KEY (asserted 0 leaks);
  * every extractor rank must be an H-BEARING heavy-atom rank of the SMILES molecule in the training label space,
    else the molecule is dropped;
  * shifts outside [-25, 25] ppm dropped; per (molecule, rank) the median over spectra; an environment whose spectra
    disagree by more than 0.5 ppm is dropped (13C: 5 ppm, ~2 % of its range; 1H: 0.5 ppm, ~4 %);
  * exchangeable environments (H on N, O, S) are kept and flagged `exch`.

Outputs (in --out):
  anchors_h1.csv          smiles, canonical_rank, delta_ppm, n, n_h, exch, solvent
  anchor_spectra_h1.csv   one row per COMPLETE anchor spectrum (every carbon-bound H environment present) in the 1H
                          records schema, integral = the environment's proton count, for the set loss
  anchors_h1_report.txt
--holdout writes the 10 % hold-out side instead, same rules and file names.
usage: python make_anchors_h1.py --src nmrshiftdb2_1h.csv --split nmrshiftdb2_split.csv --out <dir> [--holdout]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "simply2d"))
from sgnn_reference import mark_stereo  # noqa: E402
from solvents import normalize  # noqa: E402

_spec = importlib.util.spec_from_file_location("split", HERE.parent / "make_nmrshiftdb2_split.py")
split_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split_mod)

LO, HI, SPREAD = -25.0, 25.0, 0.5
EXCH = {7, 8, 16}


def label_mol(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.SanitizeMol(m)
    mark_stereo(m)
    return Chem.RemoveHs(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", action="store_true", help="write the hold-out side (benchmark) instead of the anchors")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = []

    def say(s):
        print(s, flush=True)
        rep.append(s)

    df = pd.read_csv(a.src)
    say(f"nmrshiftdb2 1H rows: {len(df):,} over {df['nmrshiftdb_id'].nunique():,} ids / {df['smiles'].nunique():,} SMILES")
    split = pd.read_csv(a.split, usecols=["nmrshiftdb_id", "conn_key", "split"])
    holdout_keys = set(split.loc[split["split"] == "holdout", "conn_key"])
    info, n_bad = {}, 0
    for smi in df["smiles"].unique():
        m = label_mol(smi)
        if m is None:
            n_bad += 1
            continue
        key = split_mod.conn_key(m)
        ranks = np.asarray(Chem.CanonicalRankAtoms(m, breakTies=False))
        hr = {}
        for at in m.GetAtoms():
            if at.GetTotalNumHs() > 0:
                r = int(ranks[at.GetIdx()])
                hr.setdefault(r, [0, at.GetAtomicNum() in EXCH])
                hr[r][0] += at.GetTotalNumHs()
        info[smi] = (key, split_mod.holdout(key), hr)
    file_key_split = dict(zip(split["conn_key"], split["split"]))
    disagree = sum(1 for k, h, _ in info.values() if k in file_key_split and (file_key_split[k] == "holdout") != h)
    if disagree:
        sys.exit(f"recomputed hold-out disagrees with the split file on {disagree} keys")
    keep = df[df["smiles"].map(lambda s: s in info and info[s][1] == a.holdout)].copy()
    n_hold = int(df["smiles"].map(lambda s: s in info and info[s][1]).sum())
    say(f"rows on hold-out molecules: {n_hold:,} ({'KEPT: benchmark side' if a.holdout else 'excluded'}); unparseable SMILES: {n_bad}")
    keep["ok"] = [int(r) in info[s][2] for s, r in zip(keep["smiles"], keep["canonical_rank"])]
    bad = set(keep.loc[~keep["ok"], "smiles"])
    say(f"molecules with a rank that is not an H-bearing atom in the label space (dropped): {len(bad):,}")
    keep = keep[~keep["smiles"].isin(bad)]
    ok = keep["shift"].between(LO, HI)
    say(f"shifts outside [{LO}, {HI}] dropped: {int((~ok).sum()):,}")
    keep = keep[ok]
    keep["solv"] = keep["solvent"].fillna("").map(normalize)

    g = keep.groupby(["smiles", "canonical_rank"])["shift"]
    env = g.agg(delta_ppm="median", n="size", lo="min", hi="max").reset_index()
    wild = (env["n"] >= 2) & (env["hi"] - env["lo"] > SPREAD)
    say(f"environments: {len(env):,}; dropped for spectra spread > {SPREAD} ppm: {int(wild.sum()):,}")
    env = env[~wild]

    def majority(s):
        known = [v for v in s if v != "unknown"]
        return Counter(known or list(s)).most_common(1)[0][0]

    env["solvent"] = env["smiles"].map(keep.groupby("smiles")["solv"].agg(majority))
    env["n_h"] = [info[s][2][int(r)][0] for s, r in zip(env.smiles, env.canonical_rank)]
    env["exch"] = [int(info[s][2][int(r)][1]) for s, r in zip(env.smiles, env.canonical_rank)]
    env["delta_ppm"] = env["delta_ppm"].round(3)
    env = env[["smiles", "canonical_rank", "delta_ppm", "n", "n_h", "exch", "solvent"]]
    env.to_csv(a.out / "anchors_h1.csv", index=False)

    recs = []
    for (nid, sidx, smi), sp in keep.groupby(["nmrshiftdb_id", "spectrum_idx", "smiles"]):
        per = sp.groupby("canonical_rank")["shift"].median()
        hr = info[smi][2]
        cb = {r for r, (nh, ex) in hr.items() if not ex}
        if not cb <= set(int(x) for x in per.index):
            continue  # a carbon-bound environment is missing: not a complete list
        peaks = sorted(((float(v), hr[int(r)][0]) for r, v in per.items()), reverse=True)
        n_tot = sum(nh for nh, _ in hr.values())
        n_ex = sum(nh for nh, ex in hr.values() if ex)
        s_int = sum(nh for _, nh in peaks)
        recs.append(dict(doi=f"nmrshiftdb2:{nid}:{sidx}", smiles_raw=smi, cansmi=smi, solvent=sp["solvent"].iloc[0],
                         freq_mhz="", n_peaks=len(peaks), shifts=";".join(f"{p:g}" for p, _ in peaks), widths="",
                         integrals=";".join(str(nh) for _, nh in peaks), mults="", js="", n_missing_int=0,
                         sum_integral=float(s_int), n_h_total=n_tot, n_h_exch=n_ex, n_h_envs=len(hr),
                         n_heavy=Chem.MolFromSmiles(smi).GetNumAtoms(), decl_atom_number="", decl_diff_env=""))
    recs = pd.DataFrame(recs)
    recs.to_csv(a.out / "anchor_spectra_h1.csv", index=False)
    keys = {info[s][0] for s in env["smiles"].unique()}
    leak = keys & holdout_keys
    if a.holdout:
        assert keys <= holdout_keys | (keys - set(file_key_split)), "a non-hold-out key on the benchmark side"
        leak = set()
    assert not leak, f"{len(leak)} hold-out keys among the anchors"
    say(f"ANCHORS: {len(env):,} environments on {env['smiles'].nunique():,} molecules ({len(keys):,} connectivity keys; "
        f"hold-out keys among them: 0); exchangeable environments {int(env.exch.sum()):,}")
    say(f"anchor spectra (every C-bound H environment present): {len(recs):,} on {recs['cansmi'].nunique():,} molecules")
    say("anchor molecules by solvent: " + ", ".join(
        f"{k} {v:,}" for k, v in env.drop_duplicates("smiles")["solvent"].value_counts().head(8).items()))
    (a.out / "anchors_h1_report.txt").write_text("\n".join(rep) + "\n")
    print(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
