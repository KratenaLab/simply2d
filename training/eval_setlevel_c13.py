"""Set-level evaluation of a 13C model on held-out records without any label: every printed line of a record
is matched to the predicted carbon environments by Hungarian assignment, and the absolute deviation of every matched
pair is reported, side by side for the model and for the SGNN 2022 (round-0) predictions. Also provides
load_models / predict_molecules (PAGTN checkpoints) used by reassign_with_model.py.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgnn_reference import featurize_smiles, mark_stereo  # noqa: E402
from pagtn import PAGTN  # noqa: E402

DATA = ROOT / "data/nmr13c"
NMREXP = DATA / "nmrexp"
DEFAULT_STORE = Path("store")
MODELS = ROOT / "models"
SHIFT_LO, SHIFT_HI = -50.0, 300.0
CARBON = 6


# --- per-molecule structure work (pooled) ---------------------------------
def _ranks_of(smi):
    """(smiles, ranks, is_carbon, node_feats...) in the store's atom order."""
    try:
        node_attr, src, dst, edge_attr = featurize_smiles(smi)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return smi, None
        Chem.SanitizeMol(mol)
        mark_stereo(mol)
        mol = Chem.RemoveHs(mol)
        ranks = np.asarray(Chem.CanonicalRankAtoms(mol, breakTies=False),
                           dtype=np.int32)
        if len(ranks) != node_attr.shape[0]:
            return smi, None
        is_c = np.array([a.GetAtomicNum() == CARBON for a in mol.GetAtoms()])
    except Exception:
        return smi, None
    return smi, (node_attr.astype(np.uint8), src.astype(np.int32),
                 dst.astype(np.int32), edge_attr.astype(np.uint8), ranks, is_c)


def _match_block(jobs):
    """jobs: (rec_idx, peaks, model_vec, sgnn2022_vec) with vectors ordered by
    rank. Returns per-pair rows for both predictors."""
    from scipy.optimize import linear_sum_assignment
    out = []
    for rec_idx, obs, mv, ov in jobs:
        obs = np.asarray(obs)
        row = [rec_idx, len(obs)]
        for pv in (mv, ov):
            C = np.abs(np.asarray(pv)[:, None] - obs[None, :])
            ri, ci = linear_sum_assignment(C)
            d = C[ri, ci]
            row += [float(d.mean()), float(d.max()), float(np.median(d))]
        out.append(tuple(row))
    return out


def flat_canon(smi):
    """Stereo-stripped canonical SMILES — constitutional identity. Defined here
    and imported by the other evaluators so every script that asks "is this the
    same molecule" answers it the same way."""
    try:
        m = Chem.MolFromSmiles(smi)
        return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def predict_molecules(mols, models, stats, device, procs=10, batch=256,
                      log_every=20000, t0=None):
    """{smiles: {canonical_rank: mean predicted ppm}} for every molecule that
    featurizes. Mean-ensembles across `models`. Shared with
    reassign_with_model.py so there is one inference path, not two that can drift.

    Symmetry-equivalent carbons share a rank and are averaged; on a symmetric
    graph the network already gives them near-identical values, so the mean is
    a formality that also guards against a featurizer that breaks the symmetry.
    """
    out, buf, n_fail = {}, [], 0
    t0 = t0 if t0 is not None else time.time()

    def flush():
        if not buf:
            return
        nptr = np.zeros(len(buf) + 1, np.int64)
        for i, (_, f) in enumerate(buf):
            nptr[i + 1] = nptr[i] + f[0].shape[0]
        node = np.concatenate([f[0] for _, f in buf])
        edge = np.concatenate([f[3] for _, f in buf])
        src = np.concatenate([f[1] + np.int32(nptr[i])
                              for i, (_, f) in enumerate(buf)])
        dst = np.concatenate([f[2] + np.int32(nptr[i])
                              for i, (_, f) in enumerate(buf)])
        nb = np.repeat(np.arange(len(buf)), np.diff(nptr))
        tn = torch.from_numpy(node).to(device).float()
        te = torch.from_numpy(edge).to(device).float()
        ts = torch.from_numpy(src).to(device).long()
        td = torch.from_numpy(dst).to(device).long()
        tb = torch.from_numpy(nb).to(device).long()
        with torch.no_grad():
            acc = None
            for m, (ym, ys) in zip(models, stats):
                o = m(tn, ts, td, te, tb, len(buf)).float() * ys + ym
                acc = o if acc is None else acc + o
            pred = (acc / len(models)).cpu().numpy()
        for i, (smi, f) in enumerate(buf):
            p = pred[nptr[i]:nptr[i + 1]]
            ranks, is_c = f[4], f[5]
            out[smi] = {int(rk): float(p[(ranks == rk) & is_c].mean())
                        for rk in np.unique(ranks[is_c])}
        buf.clear()

    with Pool(procs) as pool:
        for k, (smi, f) in enumerate(pool.imap(_ranks_of, mols, chunksize=128)):
            if f is None:
                n_fail += 1
                continue
            buf.append((smi, f))
            if len(buf) >= batch:
                flush()
            if log_every and (k + 1) % log_every == 0:
                print(f"  predicted {k + 1:,}/{len(mols):,} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    flush()
    return out, n_fail


def load_models(ckpts, device):
    models, stats = [], []
    for c in ckpts:
        p = Path(c)
        p = p if p.is_absolute() else (MODELS / p)
        ck = torch.load(p, map_location=device, weights_only=False)
        m = PAGTN(**ck.get("dims", {})).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m)
        stats.append((ck["y_mean"], ck["y_std"]))
        print(f"  {p.name}: epoch {ck['epoch']}, best val-probe "
              f"{ck.get('best_val_mae', float('nan')):.4f} ppm, "
              f"store {ck.get('store')}", flush=True)
    return models, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", type=Path, default=DATA / "c13_setlevel_test1.txt")
    a = ap.parse_args()
    t0 = time.time()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    say(f"device={device}  checkpoints:")
    models, stats = load_models(a.ckpt, device)
    if len(models) > 1:
        say(f"  -> mean-ensemble of {len(models)} members")

    # --- the split, inherited from the store -------------------------------
    sm = (a.store / "smiles.txt").read_text(encoding="ascii").split("\n")
    fold = np.load(a.store / "split.npy")
    test_mols = {s for s, f in zip(sm, fold) if f == 2}
    corpus = set(sm)
    say(f"store split: test fold {len(test_mols):,} molecules "
        f"(corpus {len(corpus):,})")

    # --- records ------------------------------------------------------------
    recs = pd.read_csv(NMREXP / "c13_records.csv",
                       usecols=["cansmi", "n_peaks", "n_c_envs", "shifts",
                                "solvent", "doi"])
    n_all = len(recs)
    recs = recs[recs["n_peaks"] == recs["n_c_envs"]]
    recs["peaks"] = recs["shifts"].map(
        lambda s: [float(x) for x in s.split(";")])
    recs = recs[recs["peaks"].map(
        lambda ps: all(SHIFT_LO <= p <= SHIFT_HI for p in ps))]
    say(f"records: {n_all:,} total -> {len(recs):,} square and in range")

    setA = recs[recs["cansmi"].isin(test_mols)].reset_index(drop=True)
    setB = recs[~recs["cansmi"].isin(corpus)].reset_index(drop=True)
    say(f"SET A (store test fold):        {len(setA):,} records, "
        f"{setA['cansmi'].nunique():,} molecules")
    say(f"SET B (never entered corpus):   {len(setB):,} records, "
        f"{setB['cansmi'].nunique():,} molecules")
    del recs

    # --- SGNN 2022 predictions (round 0) -------------------------------------
    need = set(setA["cansmi"]) | set(setB["cansmi"])
    op = pd.read_csv(NMREXP / "c13_preds.csv")
    op = op[op["cansmi"].isin(need)]
    oracle = {s: dict(zip(g["rank"].to_numpy(), g["pred_ppm"].to_numpy()))
              for s, g in op.groupby("cansmi")}
    say(f"SGNN 2022 predictions loaded for {len(oracle):,} of {len(need):,} "
        f"needed molecules  ({time.time() - t0:.0f}s)")
    del op

    # --- our predictions, per (molecule, rank) ------------------------------
    mols = sorted(need)
    say(f"featurizing and predicting {len(mols):,} molecules "
        f"({time.time() - t0:.0f}s)")
    ours, n_ffail = predict_molecules(mols, models, stats, device,
                                      procs=a.procs, batch=a.batch, t0=t0)
    say(f"our predictions for {len(ours):,} molecules "
        f"({n_ffail:,} featurize failures)  ({time.time() - t0:.0f}s)")

    # --- molecules SGNN 2022 has never seen ---------------------------------
    # The AstraZeneca checkpoint was trained on nmrshiftdb2, so a literature
    # molecule absent from nmrshiftdb2 is one it cannot have memorised: an
    # exact, checkable proxy for chemistry new to that model.
    bench_file = DATA / "nmrshiftdb2_13c.csv"
    unseen = None
    if bench_file.exists():
        bench = pd.read_csv(bench_file, usecols=["smiles"])
        bmols = [s for s in bench["smiles"].unique()
                 if isinstance(s, str) and s]
        amols = sorted(setA["cansmi"].unique())
        with Pool(a.procs) as pool:
            bflat = set(x for x in pool.map(flat_canon, bmols, chunksize=512)
                        if x)
            aflat = dict(zip(amols, pool.map(flat_canon, amols, chunksize=512)))
        unseen = {m for m in amols
                  if aflat[m] is not None and aflat[m] not in bflat}
        say(f"\nof Set A's {len(amols):,} molecules, {len(unseen):,} "
            f"({len(unseen) / len(amols) * 100:.1f}%) are absent from "
            f"nmrshiftdb2 — chemistry SGNN 2022 cannot have trained on")

    # --- match and score ----------------------------------------------------
    populations = [
        ("SET A  (store test fold)", setA,
         "held out from our training; membership mildly favours SGNN 2022")]
    if unseen:
        populations.append((
            "SET A-NEW  (held out from us AND absent from nmrshiftdb2)",
            setA[setA["cansmi"].isin(unseen)],
            "neither model can have trained on these; the cleanest head-to-head"))
        populations.append((
            "SET A-OLD  (held out from us but present in nmrshiftdb2)",
            setA[~setA["cansmi"].isin(unseen)],
            "SGNN 2022 plausibly trained on these; shown for contrast only"))
    populations.append((
        "SET B  (never entered the corpus)", setB,
        "SGNN 2022 failed every pair here; strongly adversarial to SGNN 2022"))

    for name, df, note in populations:
        jobs, n_skip = [], 0
        for rec_idx, smi, peaks in zip(df.index, df["cansmi"], df["peaks"]):
            om, mm = oracle.get(smi), ours.get(smi)
            if om is None or mm is None:
                n_skip += 1
                continue
            ranks = sorted(set(om) & set(mm))
            if len(ranks) != len(peaks):
                n_skip += 1
                continue
            jobs.append((int(rec_idx), peaks,
                         [mm[r] for r in ranks], [om[r] for r in ranks]))
        if not jobs:
            say(f"\n{name}: nothing to score ({n_skip:,} skipped)")
            continue
        blocks = [jobs[i:i + 2000] for i in range(0, len(jobs), 2000)]
        rows = []
        with Pool(a.procs) as pool:
            for rr in pool.map(_match_block, blocks):
                rows.extend(rr)
        r = pd.DataFrame(rows, columns=["rec_idx", "k", "m_mean", "m_max",
                                        "m_med", "o_mean", "o_max", "o_med"])
        npair = int(r["k"].sum())
        say()
        say(f"{name} — {note}")
        say(f"  {len(r):,} records scored ({n_skip:,} skipped: no prediction "
            f"or rank/peak count mismatch), {npair:,} matched pairs")
        # per-pair MAD is the record mean weighted by the record's peak count
        for lab, mc in [("ours     ", "m"), ("SGNN 2022", "o")]:
            mad = float((r[f"{mc}_mean"] * r["k"]).sum() / npair)
            say(f"  {lab}  set-level MAD={mad:.3f} ppm | "
                f"median record MAD={r[f'{mc}_mean'].median():.3f} | "
                f"mean worst-pair={r[f'{mc}_max'].mean():.3f}")
        d = r["o_mean"] - r["m_mean"]          # >0 means we are better
        wins = int((d > 0).sum())
        # paired bootstrap over RECORDS on the pair-weighted MAD
        rng = np.random.RandomState(0)
        idx = rng.randint(0, len(r), size=(400, len(r)))
        km = r["k"].to_numpy()
        dm = (r["o_mean"] - r["m_mean"]).to_numpy() * km
        boot = np.array([dm[i].sum() / km[i].sum() for i in idx])
        say(f"  paired delta (SGNN 2022 - ours), pair-weighted: "
            f"{dm.sum() / npair:+.3f} ppm  "
            f"[95% CI {np.percentile(boot, 2.5):+.3f}, "
            f"{np.percentile(boot, 97.5):+.3f}]")
        say(f"  ours closer than SGNN 2022 on {wins:,}/{len(r):,} records "
            f"({wins / len(r) * 100:.1f}%)")

    say()
    say("Both sets carry a further bias toward SGNN 2022 that cannot be "
        "measured here: the AstraZeneca checkpoint's training set is unknown "
        "with respect to NMRexp, so some of these molecules may be in it.")
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
