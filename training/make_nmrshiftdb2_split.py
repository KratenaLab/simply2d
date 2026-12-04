"""The nmrshiftdb2 hold-out: 10 % of molecules, fixed before any training, shared
by every nucleus. The other 90 % are anchors (as in the CSP5 paper).

GROUPING. A molecule is its InChIKey connectivity block (first 14 characters),
so stereoisomers and tautomer-drawn duplicates of one compound fall on the same
side; a hold-out that let the anchor set contain the other diastereomer would
be measuring recall.

ASSIGNMENT. hold-out iff sha256(SALT + key) mod 10 == 0. It depends only on the
key, never on file order or on which extractor reads the file, so every
per-nucleus extractor reproduces the same split by recomputing the key.

LEAKAGE. NMRexp is training data too. The report counts hold-out molecules that
NMRexp also contains (same connectivity key), per nucleus; evaluations report
those as a separate stratum.

  python training/make_nmrshiftdb2_split.py
Reads $SIMPLY2D_DATA/nmrshiftdb2withsignals.sd (default folder: data) and writes
nmrshiftdb2_split.csv and nmrshiftdb2_split_report.txt into the same folder.
"""
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
import os

DATA = Path(os.environ.get("SIMPLY2D_DATA", "data"))      # folder with the downloaded and derived data files
HERE = DATA
SD = DATA / "nmrshiftdb2withsignals.sd"
SALT = "chemgraf-nmr-paper-2026-10-19"         # fixed salt of the hash split (part of the split definition)
NUCLEI = ["13C", "1H", "19F", "31P", "11B", "29Si"]
# optional: NMRexp record files per nucleus, only to report how many hold-out molecules NMRexp also contains
NMREXP = {n: DATA / f"nmrexp_{n}_records.csv" for n in NUCLEI}

ID_RE = re.compile(r"> <nmrshiftdb2 ID>\r?\n(\d+)")
SPEC_RE = re.compile(r"> <Spectrum (\w+) \d+>")


def conn_key(mol):
    try:
        k = Chem.MolToInchiKey(mol)
        if k:
            return k[:14]
    except Exception:
        pass
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return "SMI:" + Chem.MolToSmiles(m)


def holdout(key):
    return int(hashlib.sha256((SALT + key).encode()).hexdigest(), 16) % 10 == 0


def main():
    text = SD.read_text(encoding="utf-8", errors="replace")
    rows, bad = [], 0
    for rec in text.split("$$$$"):
        if "> <nmrshiftdb2 ID>" not in rec:
            continue
        nuc = sorted({n for n in SPEC_RE.findall(rec) if n in NUCLEI})
        if not nuc:
            continue
        block = rec.split("> <")[0]
        # drop only the newline left by the "$$$$" separator: the mol block's
        # own first line (its title) may be blank and must survive
        block = block[2:] if block.startswith("\r\n") else block[1:] if block.startswith("\n") else block
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
        if mol is None:
            bad += 1
            continue
        mol = Chem.RemoveHs(mol)
        key = conn_key(mol)
        rows.append(dict(nmrshiftdb_id=int(ID_RE.search(rec).group(1)), conn_key=key,
                         smiles=Chem.MolToSmiles(mol), nuclei=";".join(nuc),
                         split="holdout" if holdout(key) else "anchor"))
    d = pd.DataFrame(rows).sort_values("nmrshiftdb_id")
    assert d.groupby("conn_key").split.nunique().max() == 1

    rep = [f"nmrshiftdb2 records with a {'/'.join(NUCLEI)} spectrum: {len(d):,} "
           f"({bad} unparseable, skipped); molecules (connectivity keys): {d.conn_key.nunique():,}",
           f"hold-out molecules: {d[d.split == 'holdout'].conn_key.nunique():,} "
           f"({d[d.split == 'holdout'].conn_key.nunique() / d.conn_key.nunique():.1%})", ""]
    for n in NUCLEI:
        dn = d[d.nuclei.str.split(";").map(lambda s: n in s)]
        ho = dn[dn.split == "holdout"]
        line = f"{n:>4}: {dn.conn_key.nunique():>6,} molecules, hold-out {ho.conn_key.nunique():>5,}"
        p = NMREXP[n]
        if p.exists():
            smi = pd.read_csv(p, usecols=["cansmi"]).cansmi.dropna().unique()
            keys = set()
            for s in smi:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    keys.add(conn_key(m))
            seen = ho.conn_key.isin(keys)
            line += (f"; of the hold-out, {seen.sum():,} ({seen.mean():.1%}) also appear in NMRexp {n} "
                     f"-> report 'seen in NMRexp' as its own stratum")
        rep.append(line)
    d.to_csv(HERE / "nmrshiftdb2_split.csv", index=False)
    (HERE / "nmrshiftdb2_split_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    sys.exit(main())
