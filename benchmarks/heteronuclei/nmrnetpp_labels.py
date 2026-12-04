"""Heteronucleus models on NMRNet++'s own test molecules, against its labels and against our cleaned labels (SI S2.3, S7.5
"19F, notes"; published NMRNet++ MAE on its full test sets: 19F 2.28, 31P 1.31, 11B 0.83, 29Si 1.92).

NMRNet++'s test set is data/ShiftDB-Lit/<X>/valid.lmdb (one equivalent heteroatom and one shift per molecule; read with
the safe unpickler of benchmarks/competitors/nmrnetpp/nmrnetpp_seen.py). Every one of its molecules is held out of our
training (build_het_store.py), so each model's prediction (prediction csvs: smiles, rank, fold, y, pred) is scored on
the molecules our store holds, against (a) their label and (b) our cleaned label. For the first model the label
disagreements are summarised: labels that differ from the cleaned value by more than 2 ppm, the median difference,
pure sign flips (|their label + cleaned label| <= 2 ppm), the share of the model's error (against their labels) on
those molecules, how often the model is nearer the cleaned value, and the model's error where both labels agree.

usage: python nmrnetpp_labels.py --z 9 --npp_valid ShiftDB-Lit/F/valid.lmdb --store store_f19 --published 2.28 \
           --preds ours=ours.csv [nmrnetpp=nmrnetpp.csv ...] --out f19_nmrnetpp_labels.md
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "simply2d"))
sys.path.insert(0, str(REPO / "benchmarks" / "competitors" / "nmrnetpp"))
from build_store import conn_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=int, required=True)
    ap.add_argument("--npp_valid", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--published", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from nmrnetpp_seen import SafeUnpickler, lmdb
    sym = Chem.GetPeriodicTable().GetElementSymbol(a.z)
    env = lmdb.open(str(a.npp_valid), subdir=False, readonly=True, lock=False)
    theirs = {}
    with env.begin() as txn:
        for _, v in txn.cursor():
            d = SafeUnpickler(io.BytesIO(v)).load()
            msk = np.asarray(d["atoms_target_mask"]).ravel()
            tg = np.asarray(d["atoms_target"], dtype=float).ravel()
            vals = [tg[i] for i, s in enumerate(d["atoms"]) if s == sym and msk[i] == 1]
            m = Chem.MolFromSmiles(d["smiles"])
            if m is None or not vals:
                continue
            theirs.setdefault(conn_key(m), []).append(float(np.median(vals)))
    n_their = len(theirs)
    held = pd.read_csv(a.store / "heldout.csv")
    key_of = dict(zip(held.smiles, held.conn_key))
    rows, names = {}, []
    for item in a.preds:
        name, path = item.split("=", 1)
        names.append(name)
        df = pd.read_csv(path)
        for s, y, p, f in zip(df.smiles, df.y, df.pred, df.fold):
            k = key_of.get(s)
            if k not in theirs or f == 0:
                continue
            r = rows.setdefault(k, {"conn_key": k, "fold": f, "y_ours": y, "y_theirs": float(np.median(theirs[k]))})
            r[name] = p
    t = pd.DataFrame(rows.values()).dropna(subset=names)
    out = []
    for lab, ycol in (("their labels", "y_theirs"), ("our cleaned labels", "y_ours")):
        row = {"reference": lab, "molecules": len(t)}
        for n in names:
            e = (t[n] - t[ycol]).abs()
            row[f"{n} MAE"] = round(e.mean(), 3)
            row[f"{n} median"] = round(e.median(), 3)
            row[f"{n} RMSE"] = round(float(np.sqrt((e ** 2).mean())), 3)
        out.append(row)
    diff = (t.y_theirs - t.y_ours).abs()
    bad = diff > 2
    m0 = names[0]
    e_t = (t[m0] - t.y_theirs).abs()
    md = [f"# {sym}: models on NMRNet++'s own test molecules", "",
          f"NMRNet++ test set: {n_their:,} molecules; scored here: {len(t):,} ({len(t) / n_their * 100:.1f} %), the "
          f"rest are absent from our cleaned store.",
          (f"Published NMRNet++ MAE on its full test set: {a.published}." if a.published else ""), "",
          pd.DataFrame(out).to_markdown(index=False), "",
          f"Their label vs our cleaned label: > 2 ppm apart on {int(bad.sum()):,} molecules ({bad.mean() * 100:.1f} %), "
          f"median difference {diff[bad].median():.1f} ppm; pure sign flips {int(((t.y_theirs + t.y_ours).abs() <= 2)[bad].sum())}.",
          f"{m0}: share of its error (their labels) on those molecules {e_t[bad].sum() / e_t.sum() * 100:.0f} %; nearer the "
          f"cleaned value on {((t[m0] - t.y_ours).abs() < e_t)[bad].mean() * 100:.0f} % of them; where both labels agree "
          f"({(~bad).mean() * 100:.1f} %): MAE {e_t[~bad].mean():.2f} (median {e_t[~bad].median():.2f}).", ""]
    a.out.write_text("\n".join(md), encoding="utf-8")
    t.to_csv(a.out.with_suffix(".csv"), index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
