"""Detector: stereochemistry that cannot exist in 3D (SI S1.3.1, Table S1.3, "impossible stereochemistry"). No model.

Input: the complex records written by complex_scan.py. Records with >= 2 assigned stereocentres (as counted there) in
a fused or bridged system are embedded with RDKit ETKDGv3 (seed 7, 200 iterations, 20 s timeout), then again with
random coordinates. A record is flagged when both fail while its stereo-free structure embeds; structures whose
stereo-free form also fails, or with more than 90 heavy atoms, are skipped and counted. Progress is written to
<out>.partial.csv as it goes; a restart continues from it.

  python detectors/impossible_stereo.py <complex_records.csv> <out.csv> [--workers 4]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def embeds(m, random_coords):
    p = AllChem.ETKDGv3()
    p.randomSeed = 7
    p.maxIterations = 200
    p.useRandomCoords = random_coords
    p.timeout = 20
    return AllChem.EmbedMolecule(m, p) == 0


def check(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() > 90:
        return smi, None
    mh = Chem.AddHs(m)
    if embeds(mh, False) or embeds(mh, True):
        return smi, True
    flat = Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(m, isomericSmiles=False)))
    return smi, ("flat_fails" if not embeds(flat, True) else False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("complex_records", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    r = pd.read_csv(a.complex_records)
    r = r[(r.cage >= 2) & ((r.fused > 0) | (r.bridge > 0)) & r.cansmi.str.contains("@")]
    smis = r.cansmi.unique().tolist()
    part = a.out.with_suffix(".partial.csv")       # one row per finished structure; a restart skips them
    res = {}
    if part.exists():
        for s, v in pd.read_csv(part, dtype=str, keep_default_na=False).itertuples(index=False):
            res[s] = {"True": True, "False": False, "flat_fails": "flat_fails", "": None}[v]
    todo = [s for s in smis if s not in res]
    print(f"records {len(r):,}, structures {len(smis):,}, already done {len(res):,}", flush=True)
    with Pool(a.workers) as p, open(part, "a", encoding="utf-8") as fh:
        if fh.tell() == 0:
            fh.write("cansmi,embeds\n")
        for k, (s, ok) in enumerate(p.imap_unordered(check, todo, chunksize=20), 1):
            res[s] = ok
            fh.write(f"{s},{'' if ok is None else ok}\n")
            if k % 500 == 0:
                fh.flush()
            if k % 2000 == 0:
                print(f"  {k + len(smis) - len(todo):,}/{len(smis):,}", flush=True)
    r = r.assign(embeds=r.cansmi.map(res))
    bad = r[r.embeds.astype(object).eq(False)]
    bad[["doi", "cansmi", "cage", "fused", "bridge", "misfit"]].to_csv(a.out, index=False)
    print(f"impossible stereo: {len(bad):,} records in {bad.doi.nunique():,} papers; stereo-free form also fails "
          f"(skipped) {int((r.embeds == 'flat_fails').sum()):,}; too large {int(r.embeds.isna().sum()):,}")


if __name__ == "__main__":
    main()
