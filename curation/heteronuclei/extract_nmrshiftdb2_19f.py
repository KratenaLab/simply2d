"""Experimental 19F shifts from the nmrshiftdb2 SDF export with signals (nmrshiftdb2withsignals.sd), for f19_external.py
(SI S2.3, "External data").

Record format: a V2000 mol block (implicit H), > <nmrshiftdb2 ID>, > <Spectrum 19F K> (entries shift;intensity+mult;
atom index, 0-based in the file's atom order), > <Solvent> ("0:CDCl3 1:Unreported ..." per spectrum index K).

The mol block is parsed with removeHs=False, because the signal indices refer to the file's atom order including any
explicit H; each index is mapped to the heavy-atom index of the H-free molecule (RemoveHs keeps heavy-atom order), and
the indexed atom must be F, else the signal is counted and dropped. (Parsing with the default removeHs=True renumbers
every atom after an explicit H and puts the signals on the wrong atoms.)

Output csv: nmrshiftdb_id, smiles, heavy_idx, canonical_rank, shift, solvent, spectrum_idx, n_f (F atoms in the
molecule), n_f_assigned (distinct F atoms with a shift in that spectrum), all_f_assigned, n_heavy.

usage: python extract_nmrshiftdb2_19f.py nmrshiftdb2withsignals.sd nmrshiftdb2_19f.csv
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

SPEC_RE = re.compile(r"> <Spectrum 19F (\d+)>\r?\n(.*?)(?=\r?\n> <|\r?\n\$\$\$\$|\Z)", re.S)
SIG_RE = re.compile(r"(-?[\d.]+);[\d.]+[A-Za-z]*;(\d+)")
ID_RE = re.compile(r"> <nmrshiftdb2 ID>\r?\n(\d+)")
SOLV_RE = re.compile(r"(\d+):([^:]*?)(?=\s+\d+:|$)")
SOLV_BLOCK_RE = re.compile(r"> <Solvent>\r?\n(.*?)(?=\r?\n> |\Z)", re.S)



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sdf", type=Path, help="nmrshiftdb2withsignals.sd")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    SRC, out_path = a.sdf, a.out
    n_rec = n_f_rec = n_fail = n_sig = n_not_f = n_range = 0
    rows = []
    with open(SRC, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    for rec in text.split("$$$$"):
        n_rec += 1
        if "Spectrum 19F" not in rec:
            continue
        n_f_rec += 1
        lines = rec.split("M  END")[0].splitlines()
        ci = next((i for i, l in enumerate(lines) if "V2000" in l or "V3000" in l), None)
        full = None
        if ci is not None and ci >= 3:
            full = Chem.MolFromMolBlock("\n".join(lines[ci - 3:]) + "\nM  END\n", sanitize=True, removeHs=False)
        if full is None:
            n_fail += 1
            continue
        heavy_of, k = {}, 0
        for a in full.GetAtoms():
            if a.GetAtomicNum() != 1:
                heavy_of[a.GetIdx()] = k
                k += 1
        mol = Chem.RemoveHs(full)
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        f_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 9}
        m_id = ID_RE.search(rec)
        db_id = m_id.group(1) if m_id else ""
        solv_m = SOLV_BLOCK_RE.search(rec)
        solvents = ({int(m.group(1)): m.group(2).strip() for m in SOLV_RE.finditer(solv_m.group(1).strip())}
                    if solv_m else {})
        for sm in SPEC_RE.finditer(rec):
            kk = int(sm.group(1))
            sig_rows = []
            for sig in SIG_RE.finditer(sm.group(2)):
                idx = int(sig.group(2))
                if idx not in heavy_of:
                    n_range += 1
                    continue
                h = heavy_of[idx]
                if mol.GetAtomWithIdx(h).GetAtomicNum() != 9:
                    n_not_f += 1
                    continue
                sig_rows.append((h, float(sig.group(1))))
            assigned = {h for h, _ in sig_rows}
            for h, d in sig_rows:
                rows.append([db_id, smiles, h, ranks[h], d, solvents.get(kk, ""), kk, len(f_atoms), len(assigned),
                             int(assigned >= f_atoms), mol.GetNumAtoms()])
                n_sig += 1
    with open(out_path, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["nmrshiftdb_id", "smiles", "heavy_idx", "canonical_rank", "shift", "solvent", "spectrum_idx",
                    "n_f", "n_f_assigned", "all_f_assigned", "n_heavy"])
        w.writerows(rows)
    print(f"records scanned: {n_rec}; with 19F: {n_f_rec} (rdkit failures: {n_fail})")
    print(f"19F signals written: {n_sig}; dropped: index on a non-F atom {n_not_f}, index out of range {n_range}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
