"""Detector: likely reading failures among complex records (SI S1.3.1, Table S1.3: "peak-count bounds", "structural
oddities", "misfit"). All flags except misfit are model-free.

Complex record: >= 3 stereocentres on carbons with >= 3 carbon neighbours, or Fsp3 >= 0.45 with a fused or bridged
ring and >= 2 such stereocentres. Flags per complex record:
  lines_gt_C    more lines than symmetry-distinct carbons + 2 (atoms lost from the drawing)
  C_gt_lines    fewer lines than 0.6 x symmetry-distinct carbons (drawing too large, or another compound)
  open_stereo   >= 2 unassigned stereocentres in a fused or bridged system
  odd_atom      radical or charged non-aromatic carbon, O-O peroxide, or Te/Ge/Se/As/Sb/Sn/B/Tl/Bi/Hg/Pb/Ga in a ring
  strained      a ring of <= 4 atoms fused to another ring in a bridged system
  series_flip   >= 2 records of the paper with the same stereo-free structure but different stereochemistry
  misfit        (with --assign) mean |residual| >= 2 ppm, or >= 2 carbons off by > 5 ppm
A record is passed to reading ("flagged") when it carries >= 1 flag and either misfit, >= 2 flags, lines_gt_C or
odd_atom. --assign takes the per-line residuals of a label round (columns doi, cansmi, resid; written by
training/r1_reassign.py).

  python detectors/complex_scan.py <records.csv> <out_records.csv> <out_papers.csv> [--assign assignments.csv]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as D

RDLogger.DisableLog("rdApp.*")
STRAY = {"Te", "Ge", "Se", "As", "Sb", "Sn", "B", "Tl", "Bi", "Hg", "Pb", "Ga"}
PEROX = Chem.MolFromSmarts("[OX2]-[OX2]")
FLAGS = ["lines_gt_C", "C_gt_lines", "open_stereo", "odd_atom", "strained", "series_flip"]


def feats(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        cen = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=True)
    except Exception:
        cen = []
    cage = sum(1 for i, _ in cen if m.GetAtomWithIdx(i).GetSymbol() == "C"
               and sum(n.GetSymbol() == "C" for n in m.GetAtomWithIdx(i).GetNeighbors()) >= 3)
    ri = m.GetRingInfo()
    rk = Chem.CanonicalRankAtoms(m, breakTies=False)
    return dict(cansmi=smi, cage=cage, unassigned=sum(1 for _, t in cen if t == "?"),
                fused=sum(1 for a in range(m.GetNumAtoms()) if ri.NumAtomRings(a) >= 2),
                bridge=D.CalcNumBridgeheadAtoms(m), fsp3=round(D.CalcFractionCSP3(m), 2),
                envs=len({r for a, r in zip(m.GetAtoms(), rk) if a.GetSymbol() == "C"}),
                radical=any(a.GetNumRadicalElectrons() > 0 for a in m.GetAtoms()),
                ccharge=any(a.GetSymbol() == "C" and a.GetFormalCharge() != 0 and not a.GetIsAromatic()
                            for a in m.GetAtoms()),
                stray=any(a.GetSymbol() in STRAY and a.IsInRing() for a in m.GetAtoms()),
                perox=m.HasSubstructMatch(PEROX),
                small_fused=any(len(r) <= 4 and any(len(set(r) & set(o)) >= 2 for o in ri.AtomRings() if o is not r)
                                for r in ri.AtomRings()),
                nostereo=Chem.MolToSmiles(m, isomericSmiles=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out_records", type=Path)
    ap.add_argument("out_papers", type=Path)
    ap.add_argument("--assign", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    v = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"]).drop_duplicates(["doi", "cansmi", "shifts"])
    with Pool(a.workers) as p:
        f = pd.DataFrame([x for x in p.map(feats, v.cansmi.unique().tolist(), chunksize=2000) if x])
    v = v.merge(f, on="cansmi")
    v["lines"] = v.shifts.astype(str).str.count(";") + 1
    c = v[(v.cage >= 3) | ((v.fsp3 >= 0.45) & ((v.fused > 0) | (v.bridge > 0)) & (v.cage >= 2))].copy()
    if a.assign:
        t = pd.read_csv(a.assign, usecols=["doi", "cansmi", "resid"])
        t["absr"] = t.resid.abs()
        g = t.groupby(["doi", "cansmi"]).agg(mr=("absr", "mean"),
                                             big5=("absr", lambda s: int((s > 5).sum()))).reset_index()
        c = c.merge(g, on=["doi", "cansmi"], how="left")
        c["misfit"] = (c.mr >= 2) | (c.big5 >= 2)
    else:
        c["misfit"] = False
    sf = c.groupby(["doi", "nostereo"]).cansmi.nunique()
    flip = set(sf[sf > 1].index)
    c["series_flip"] = [(d, n) in flip for d, n in zip(c.doi, c.nostereo)]
    c["lines_gt_C"] = c.lines > c.envs + 2
    c["C_gt_lines"] = c.lines < 0.6 * c.envs
    c["open_stereo"] = (c.unassigned >= 2) & ((c.fused > 0) | (c.bridge > 0))
    c["odd_atom"] = c.radical | c.ccharge | c.stray | c.perox
    c["strained"] = c.small_fused & (c.bridge > 0)
    c["n_flags"] = c[FLAGS].sum(axis=1)
    c["flagged"] = (c.n_flags >= 1) & (c.misfit | (c.n_flags >= 2) | c.lines_gt_C | c.odd_atom)
    c.drop(columns=["shifts"]).to_csv(a.out_records, index=False)
    pap = c.groupby("doi").agg(complex_records=("cansmi", "size"), flagged=("flagged", "sum"),
                               **{k: (k, "sum") for k in FLAGS + ["misfit"]}).reset_index()
    pap = pap[pap.flagged > 0].sort_values(["flagged", "complex_records"], ascending=False)
    pap.to_csv(a.out_papers, index=False)
    print(f"complex records {len(c):,} in {c.doi.nunique():,} papers")
    print("flag counts:", {k: int(c[k].sum()) for k in FLAGS + ["misfit", "flagged"]})


if __name__ == "__main__":
    main()
