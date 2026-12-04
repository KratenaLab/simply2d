"""Extract experimental 13C shifts from the nmrshiftdb2 snapshot
(data/nmrshiftdb2withsignals.sd, ~158 MB, CDK SDF export).

It is the source of the nmrshiftdb2 anchors and of the nmrshiftdb2 hold-out
(make_anchors_13c.py, make_nmrshiftdb2_split.py). Note that SGNN 2022 was
trained on nmrshiftdb2, so the set is in-domain for that model.

ATOM INDICES: the signal records index the FILE's atom ordering, explicit
hydrogens included. Parsing with RDKit's default removeHs=True and indexing the
result would mis-index every atom after the first explicit H, so the block is
parsed with removeHs=False (indices then match the file exactly) and the heavy
atoms are mapped onto the H-free molecule afterwards. Records where the indexed atom is not a carbon are
counted and dropped, which is also the check that the mapping is right — a
broken mapping shows up immediately as a large non-carbon count.

Label space matches the training labels (c13_dataset_v1.csv) exactly: SanitizeMol ->
mark_stereo -> RemoveHs -> CanonicalRankAtoms(breakTies=False), so a shift
here and a shift in the training corpus name the same environment.

Output: $SIMPLY2D_DATA/nmrshiftdb2_13c.csv (default folder: data)
  nmrshiftdb_id,smiles,atom_idx,canonical_rank,shift,solvent,spectrum_idx
"""
import csv
import pathlib
import re
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "simply2d"))
Path = pathlib.Path
DATA = Path(os.environ.get("SIMPLY2D_DATA", "data"))      # folder with the downloaded and derived data files
from sgnn_reference import mark_stereo  # noqa: E402

SRC = DATA / "nmrshiftdb2withsignals.sd"
OUT = DATA / "nmrshiftdb2_13c.csv"

SPEC_RE = re.compile(
    r"> <Spectrum 13C (\d+)>\r?\n(.*?)(?=\r?\n> <|\r?\n\$\$\$\$|\Z)", re.S)
SIG_RE = re.compile(r"(-?[\d.]+);[\d.]*[A-Za-z]*;(\d+)")
ID_RE = re.compile(r"> <nmrshiftdb2 ID>\r?\n(\d+)")
SOLV_RE = re.compile(r"(\d+):([^:]*?)(?=\s+\d+:|$)")
CARBON = 6


def main() -> int:
    n_rec = n_c_rec = n_fail = n_sig = n_notc = n_oob = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = open(OUT, "w", newline="", encoding="utf-8")
    w = csv.writer(out)
    w.writerow(["nmrshiftdb_id", "smiles", "atom_idx", "canonical_rank",
                "shift", "solvent", "spectrum_idx"])

    text = SRC.read_text(encoding="utf-8", errors="replace")

    for rec in text.split("$$$$"):
        n_rec += 1
        if "Spectrum 13C" not in rec:
            continue
        n_c_rec += 1
        head = rec.split("M  END")[0]
        lines = head.splitlines()
        ci = next((i for i, l in enumerate(lines)
                   if "V2000" in l or "V3000" in l), None)
        mol_h = None
        if ci is not None and ci >= 3:
            block = "\n".join(lines[ci - 3:]) + "\nM  END\n"
            # removeHs=False: the signal records index THIS ordering.
            mol_h = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False)
        m_id = ID_RE.search(rec)
        db_id = m_id.group(1) if m_id else ""
        solv_m = re.search(r"> <Solvent>\r?\n(.*?)(?=\r?\n> |\Z)", rec, re.S)
        solvents = {}
        if solv_m:
            solvents = {int(m.group(1)): m.group(2).strip()
                        for m in SOLV_RE.finditer(solv_m.group(1).strip())}
        if mol_h is None:
            n_fail += 1
            continue
        try:
            mark_stereo(mol_h)
            mol = Chem.RemoveHs(mol_h)
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            ranks = [int(r) for r in
                     Chem.CanonicalRankAtoms(mol, breakTies=False)]
        except Exception:
            n_fail += 1
            continue
        # file index -> H-free index. RemoveHs keeps the relative order of the
        # atoms it keeps, so the k-th surviving atom of mol_h is atom k of mol.
        keep = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() != 1]
        to_free = {old: new for new, old in enumerate(keep)}

        for sm in SPEC_RE.finditer(rec):
            k = int(sm.group(1))
            solv = solvents.get(k, "")
            for sig in SIG_RE.finditer(sm.group(2)):
                idx = int(sig.group(2))
                new = to_free.get(idx)
                if new is None:
                    n_oob += 1
                    continue
                if mol.GetAtomWithIdx(new).GetAtomicNum() != CARBON:
                    n_notc += 1
                    continue
                w.writerow([db_id, smiles, new, ranks[new], sig.group(1),
                            solv, k])
                n_sig += 1

    out.close()
    print(f"records scanned:    {n_rec:,}")
    print(f"records with 13C:   {n_c_rec:,}  (rdkit/parse failures: {n_fail:,})")
    print(f"13C signals written:{n_sig:,}")
    print(f"dropped: {n_notc:,} indexed a non-carbon, {n_oob:,} indexed an H "
          f"or were out of range")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
