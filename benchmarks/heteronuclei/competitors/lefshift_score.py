"""lefshift's released models (Penner & Vulpetti, JCAMD 2023; github.com/PatrickPenner/lefshift @ cf05814, MIT;
models/fds-1000 = XGBoost on LEF torsion fingerprints, trained on 1,000 Enamine fragments) on a 19F store. No retraining.

lefshift predicts one shift per carbon-bound fluorine motif (CF3, CF2, CF; keyed to the motif's first F atom) with its
own descriptor code (lefshift.utils.calculate_descriptors) and FluorineModel (XGBoost native format). Other fluorine
(SF5, SO2F, N-F, B-F, P-F, acyl F ...) is outside its scope and left unscored. Molecules of its training sets
(connectivity key of the *_training.csv SMILES) are skipped. Needs xgboost and a lefshift checkout (--lefshift).

Output: preds csv (smiles, rank, fold, y, pred, label).
usage: python -I lefshift_score.py --lefshift <lefshift checkout> --store store_f19 --folds 2 3 --out lefshift.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def ckey(m):
    try:
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--lefshift", type=Path, required=True, help="lefshift checkout (cf05814)")
    ap.add_argument("--model", type=Path, default=None, help="default: <lefshift>/models/fds-1000")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.lefshift))
    from lefshift import utils
    from lefshift.model import FluorineModel
    a.model = a.model or a.lefshift / "models" / "fds-1000"
    train_keys = set()
    for f in a.model.glob("*_training.csv"):
        for s in pd.read_csv(f).SMILES:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                train_keys.add(ckey(m))
    models = {lab: FluorineModel(lab, str(a.model)) for lab in ("CF", "CF2", "CF3")}
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    split = np.load(a.store / "split.npy")
    y = np.load(a.store / "y.npy"); msk = np.load(a.store / "mask.npy"); nptr = np.load(a.store / "node_ptr.npy")
    gids, mols, n_train = [], [], 0
    for g in np.nonzero(np.isin(split, a.folds))[0]:
        m = Chem.MolFromSmiles(smiles[g])
        if m is None:
            continue
        if ckey(m) in train_keys:
            n_train += 1
            continue
        gids.append(g); mols.append(m)
    desc = utils.calculate_descriptors(mols)    # rows: mol index, mol, label, atom index, fingerprint
    print(f"molecules {len(mols):,} (skipped as lefshift training molecules: {n_train}); motifs {len(desc):,}", flush=True)
    rows = []
    for lab, d in desc.groupby(utils.constants.LABEL_COLUMN):
        pred = models[lab].predict(d[utils.constants.FP_COLUMN])
        for (mi, r), p in zip(d.iterrows(), pred):      # the index is the molecule index ("Index")
            g = gids[int(mi)]
            mol = mols[int(mi)]
            ai = int(r[utils.constants.ATOM_INDEX_COLUMN])
            rk = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
            if not msk[nptr[g] + ai]:
                continue
            rows.append((smiles[g], int(rk[ai]), int(split[g]), float(y[nptr[g] + ai]), float(p), lab))
    df = pd.DataFrame(rows, columns=["smiles", "rank", "fold", "y", "pred", "label"])
    df = df.groupby(["smiles", "rank", "fold", "label"], as_index=False).agg(y=("y", "first"), pred=("pred", "mean"))
    df[["smiles", "rank", "fold", "y", "pred", "label"]].to_csv(a.out, index=False)
    for f in a.folds:
        d = df[df.fold == f]
        if len(d):
            e = (d.pred - d.y).abs()
            print(f"fold {f}: n={len(d)} MAE {e.mean():.3f} median {e.median():.3f}; by motif "
                  + ", ".join(f"{k} {g_.pred.sub(g_.y).abs().mean():.2f} (n={len(g_)})" for k, g_ in d.groupby('label')), flush=True)


if __name__ == "__main__":
    main()
