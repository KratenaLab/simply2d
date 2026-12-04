"""Detector "better isomer" (SI S1.3.1, Table S1.3): a specific alternative of the drawn structure fits the record's
own list clearly better. Model: SGNN 2022 (trained on nmrshiftdb2 only, independent of this corpus).

Alternatives (every matching group of the molecule is swapped):
  iso      isocyanide R-N+#C-  ->  nitrile R-C#N (on N: the cyanamide N-C#N)
  ncs      isothiocyanate R-N=C=S  ->  thiocyanate R-S-C#N
  scn      thiocyanate R-S-C#N  ->  isothiocyanate R-N=C=S
  nitrite  R-O-N=O  ->  nitro R-NO2
  nco      isocyanate R-N=C=O  ->  cyanate R-O-C#N

Fit = mean |pred - line| over a one-to-one (Hungarian) assignment of the predicted carbon environments to the printed
lines. delta = fit(drawn) - fit(alternative); call `alt` when delta > 1 ppm per line, `drawn` when delta < -1,
otherwise `undecided`. The call only selects records for the rules and the readers (rules/isocyanide_nitrile.py,
rules/attachment_swap.py); it edits nothing.

  step 1  python better_isomer.py build <records.csv> <out_dir>
          -> <out_dir>/isomer_records.csv (one row per record: cls, doi, cansmi, alt, shifts, ...)
             <out_dir>/isomer_both_records.csv (drawn + alternative as cansmi, input for SGNN prediction)
  step 2  python ../../training/r0_sgnn_predict.py --records <out_dir>/isomer_both_records.csv --out <preds.csv> --ckpt ...
  step 3  python better_isomer.py score <out_dir> <preds.csv>   -> <out_dir>/isomer_scored.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")

ISO = Chem.MolFromSmarts("[C-]#[N+]-[*]")
RXN = {
    "ncs": "[#6:1][N:2]=[C:3]=[S:4]>>[#6:1][S:4][C:3]#[N:2]",
    "scn": "[#6:1][S:2][C:3]#[N:4]>>[#6:1][N:4]=[C:3]=[S:2]",
    "nitrite": "[#6:1][O:2][N+0:3]=[O:4]>>[#6:1][N+:3](=[O:4])[O-:2]",
    "nco": "[#6:1][N:2]=[C:3]=[O:4]>>[#6:1][O:4][C:3]#[N:2]",
}
RXN = {k: AllChem.ReactionFromSmarts(v) for k, v in RXN.items()}
QUICK = {"ncs": "N=C=S|S=C=N", "scn": "SC#N|N#CS", "nitrite": "ON=O|O=NO", "nco": "N=C=O|O=C=N"}
# diagnostic windows: (carbon of the drawn group), (carbon of the alternative)
WIN = {"iso": ((150, 175), (105, 125)), "ncs": ((125, 145), (106, 116)), "scn": ((106, 116), (125, 145)),
       "nitrite": ((None, None), (None, None)), "nco": ((118, 130), (105, 112))}


def to_nitrile(smi):
    """every R-N+#C- -> R-C#N"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    hits = m.GetSubstructMatches(ISO)
    if not hits:
        return None
    rw = Chem.RWMol(m)
    for c, n, r in hits:   # swap the two element types in place: every bond, and so every chiral tag, stays valid
        for i, z in ((n, 6), (c, 7)):
            a = rw.GetAtomWithIdx(i)
            a.SetAtomicNum(z)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out)
    except Exception:
        return None


def attach_swap(smi, rxn):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    patt = rxn.GetReactantTemplate(0)
    for _ in range(8):                      # one site per pass, until none is left
        if not m.HasSubstructMatch(patt):
            break
        prods = rxn.RunReactants((m,))
        if not prods:
            return None
        m = prods[0][0]
        try:
            Chem.SanitizeMol(m)
        except Exception:
            return None
    else:
        return None
    return Chem.MolToSmiles(m)


def build(rec):
    out = []
    q = rec[rec.cansmi.str.contains("#[N+]", regex=False, na=False)
            | rec.cansmi.str.contains("[N+]#", regex=False, na=False)]
    q = q.assign(cls="iso", alt=q.cansmi.map(to_nitrile)).dropna(subset=["alt"])
    print(f"{'iso':8s} records {len(q):6d}  molecules {q.cansmi.nunique():6d}  papers {q.doi.nunique():5d}")
    out.append(q)
    for k, rxn in RXN.items():
        q = rec[rec.cansmi.str.contains(QUICK[k], na=False)]
        q = q.assign(cls=k, alt=q.cansmi.map(lambda s: attach_swap(s, rxn))).dropna(subset=["alt"])
        q = q[q.alt != q.cansmi]
        print(f"{k:8s} records {len(q):6d}  molecules {q.cansmi.nunique():6d}  papers {q.doi.nunique():5d}")
        out.append(q)
    return pd.concat(out, ignore_index=True)


def cost(pred, pk):
    if pred is None or len(pk) == 0:
        return np.nan
    C = np.abs(pred[:, None] - pk[None, :])
    r, c = linear_sum_assignment(C)
    return C[r, c].mean()


def score(rec, preds):
    pr = pd.read_csv(preds)
    P = {s: g.pred_ppm.values for s, g in pr.groupby("cansmi")}
    rows = []
    for r in rec.itertuples():
        pk = np.array([float(x) for x in str(r.shifts).split(";") if x])
        a, b = cost(P.get(r.cansmi), pk), cost(P.get(r.alt), pk)
        (dl, dh), (al, ah) = WIN[r.cls]
        rows.append((a, b, len(pk), len(P[r.cansmi]) if r.cansmi in P else 0,
                     int(((pk >= 150) & (pk <= 175)).sum()),
                     ((pk >= dl) & (pk <= dh)).any() if dl else np.nan,
                     ((pk >= al) & (pk <= ah)).any() if al else np.nan))
    rec[["mae_drawn", "mae_alt", "n_peaks_list", "n_envs", "n_150_175", "win_drawn", "win_alt"]] = rows
    rec["delta"] = rec.mae_drawn - rec.mae_alt
    rec["call"] = np.where(rec.delta > 1, "alt", np.where(rec.delta < -1, "drawn", "undecided"))
    return rec


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="step", required=True)
    b = s.add_parser("build")
    b.add_argument("records", type=Path)
    b.add_argument("out_dir", type=Path)
    c = s.add_parser("score")
    c.add_argument("out_dir", type=Path)
    c.add_argument("preds", type=Path, help="cansmi, rank, pred_ppm (one row per carbon environment)")
    a = ap.parse_args()
    if a.step == "build":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        rec = pd.read_csv(a.records)
        s_ = build(rec)
        s_.to_csv(a.out_dir / "isomer_records.csv", index=False)
        both = pd.concat([s_.drop(columns=["alt"]), s_.drop(columns=["cansmi"]).rename(columns={"alt": "cansmi"})])
        both.drop_duplicates("cansmi").to_csv(a.out_dir / "isomer_both_records.csv", index=False)
        return
    rec = score(pd.read_csv(a.out_dir / "isomer_records.csv"), a.preds)
    rec.to_csv(a.out_dir / "isomer_scored.csv", index=False)
    for k, g in rec.groupby("cls", sort=False):
        print(f"\n== {k}: {len(g)} records, {g.doi.nunique()} papers; median fit drawn {g.mae_drawn.median():.2f}"
              f" alternative {g.mae_alt.median():.2f} ppm")
        print(g.groupby("call").agg(records=("doi", "size"), papers=("doi", "nunique")).to_string())


if __name__ == "__main__":
    main()
