"""Stage 0: the 19F, 31P, 11B and 29Si records of NMRexp (CC-BY-4.0, Zenodo 10.5281/zenodo.17296666,
NMRexp_10to24_1_1004.parquet), as the as-mined input of the heteronucleus curation (SI S2.2-S2.5).

Rows of the nucleus' NMR_type(s); the processed peak column gives (shift or [lo, hi], multiplicity, J) entries, of
which the shift is kept (a printed range becomes its midpoint); one unparseable entry drops the record. Records with an
unreadable SMILES or without an atom of the nucleus are dropped. Per record the canonical SMILES and the number of
atoms and of symmetry-distinct environments of the nucleus (RDKit canonical ranks without tie-breaking) are stored.

  19F   NMR_type "19F NMR" -> f19_records.csv (doi, smiles_raw, cansmi, solvent, freq_mhz, n_peaks, shifts as "x:x",
        f_counts (per-line F count from the shift text, where it aligns), n_f_atoms, n_f_envs, decl_atom_number,
        decl_diff_env)
  31P   "31P NMR", "P NMR", "{1H}31P NMR" -> p31_records.csv (doi, smiles_raw, cansmi, nmr_type, solvent, freq_mhz,
        n_peaks, shifts, n_p_atoms, n_p_envs, p_class, decl_diff_env)
  11B   "11B NMR", "B NMR" -> b11_records.csv; 29Si "29Si NMR", "Si NMR" -> si29_records.csv (doi, smiles, cansmi,
        solvent, freq_mhz, n_atoms, n_envs, rank (the environment's canonical rank if there is one, else -1), n_peaks,
        shifts); ranks in the featuriser's atom space (SanitizeMol, mark_stereo, RemoveHs)

usage: python extract_het.py <NMRexp_10to24_1_1004.parquet> --nucleus 19F --out f19_records.csv
"""
import argparse
import ast
import re
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simply2d"))

TYPES = {"19F": ["19F NMR"], "31P": ["31P NMR", "P NMR", "{1H}31P NMR"], "11B": ["11B NMR", "B NMR"],
         "29Si": ["29Si NMR", "Si NMR"]}
Z = {"19F": 9, "31P": 15, "11B": 5, "29Si": 14}
COLS = ["Filename", "SMILES", "NMR_type", "NMR_frequency", "NMR_solvent", "NMR_shift_text", "NMR_processed",
        "Atom_number", "Atom_number_diff_env"]


def parse_peaks(s):
    """NMR_processed: stringified list of (shift-or-[lo,hi], mult, Js) -> midpoints, or None if any entry is unparseable"""
    if not isinstance(s, str) or not s.strip():
        return None
    try:
        v = ast.literal_eval(s)
    except Exception:
        return None
    if not isinstance(v, list) or not v:
        return None
    out = []
    for p in v:
        if not isinstance(p, (tuple, list)) or not p:
            return None
        first = p[0]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            out.append(float(first))
        elif (isinstance(first, (tuple, list)) and len(first) == 2
              and all(isinstance(x, (int, float)) for x in first)):
            out.append((float(first[0]) + float(first[1])) / 2.0)
        else:
            return None
    return out


def parse_f_counts(text, n_peaks):
    """per-line fluorine counts from the shift text ('-137.38--137.49 (m, 4F),-138.16--138.28 (m, 2F)'), aligned with
    the lines, or None if the text cannot be aligned unambiguously"""
    if not isinstance(text, str) or not text.strip():
        return None
    segs = [s for s in re.split(r"\)\s*,\s*", text) if s.strip()]
    if len(segs) != n_peaks:
        return None
    counts = []
    for seg in segs:
        m = re.search(r"(\d+)\s*F\b", seg)
        if not m:
            return None
        counts.append(int(m.group(1)))
    return counts


def p_class(mol, p_idx):
    """coarse phosphorus class (descriptive column only)"""
    a = mol.GetAtomWithIdx(p_idx)
    deg = a.GetTotalDegree()
    chg = a.GetFormalCharge()
    val = a.GetExplicitValence() + a.GetNumImplicitHs()
    if chg > 0:
        return "P_cation"
    if deg > 4:
        return "P_pentacoord" if deg == 5 else "P_hexacoord"
    if deg < 3:
        return "P_lowcoord"
    if deg == 4 or val > 3:
        return "PV"
    kinds = []
    for n in a.GetNeighbors():
        if n.GetAtomicNum() != 6:
            return "PIII_other"
        kinds.append("ar" if n.GetIsAromatic() else "al")
    if all(k == "al" for k in kinds):
        return "PR3_trialkyl"
    if all(k == "ar" for k in kinds):
        return "PR3_triaryl"
    return "PR3_mixed"


def rank_space(smi):
    """(mol, ranks) in the featuriser's own atom space, or None"""
    from sgnn_reference import mark_stereo
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        mark_stereo(mol)
        mol = Chem.RemoveHs(mol)
    except Exception:
        return None
    return mol, [int(r) for r in Chem.CanonicalRankAtoms(mol, breakTies=False)]


def row_f19(r, peaks):
    m = Chem.MolFromSmiles(r.SMILES) if isinstance(r.SMILES, str) else None
    if m is None:
        return None
    f_atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 9]
    if not f_atoms:
        return None
    ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
    f_counts = parse_f_counts(r.NMR_shift_text, len(peaks))
    return {"doi": r.Filename.replace("_", "/", 1), "smiles_raw": r.SMILES, "cansmi": Chem.MolToSmiles(m),
            "solvent": r.NMR_solvent, "freq_mhz": r.NMR_frequency, "n_peaks": len(peaks),
            "shifts": ";".join(f"{p:g}:{p:g}" for p in peaks),
            "f_counts": (";".join(map(str, f_counts)) if f_counts else ""), "n_f_atoms": len(f_atoms),
            "n_f_envs": len({ranks[i] for i in f_atoms}), "decl_atom_number": r.Atom_number,
            "decl_diff_env": r.Atom_number_diff_env}


def row_p31(r, peaks):
    m = Chem.MolFromSmiles(r.SMILES) if isinstance(r.SMILES, str) else None
    if m is None:
        return None
    p_atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 15]
    if not p_atoms:
        return None
    ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
    cs = {p_class(m, i) for i in p_atoms}
    return {"doi": r.Filename.replace("_", "/", 1), "smiles_raw": r.SMILES, "cansmi": Chem.MolToSmiles(m),
            "nmr_type": r.NMR_type, "solvent": r.NMR_solvent, "freq_mhz": r.NMR_frequency, "n_peaks": len(peaks),
            "shifts": ";".join(f"{p:g}" for p in peaks), "n_p_atoms": len(p_atoms),
            "n_p_envs": len({ranks[j] for j in p_atoms}), "p_class": cs.pop() if len(cs) == 1 else "mixed_multiP",
            "decl_diff_env": r.Atom_number_diff_env}


def row_light(r, peaks, z):
    rs = rank_space(r.SMILES) if isinstance(r.SMILES, str) else None
    if rs is None:
        return None
    mol, ranks = rs
    tgt = [i for i, at in enumerate(mol.GetAtoms()) if at.GetAtomicNum() == z]
    if not tgt:
        return None
    envs = sorted({ranks[i] for i in tgt})
    return {"doi": r.Filename.replace("_", "/", 1), "smiles": r.SMILES, "cansmi": Chem.MolToSmiles(mol),
            "solvent": r.NMR_solvent, "freq_mhz": r.NMR_frequency, "n_atoms": len(tgt), "n_envs": len(envs),
            "rank": envs[0] if len(envs) == 1 else -1, "n_peaks": len(peaks),
            "shifts": ";".join(f"{p:g}" for p in peaks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", type=Path)
    ap.add_argument("--nucleus", required=True, choices=list(TYPES))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = TYPES[a.nucleus]
    flt = [("NMR_type", "==", t[0])] if len(t) == 1 else [("NMR_type", "in", t)]
    df = pd.read_parquet(a.parquet, columns=COLS, filters=flt)
    print(f"{a.nucleus} records: {len(df):,} by type {df['NMR_type'].value_counts().to_dict()}", flush=True)
    rows, n_bad_peaks, n_bad = [], 0, 0
    for i, r in enumerate(df.itertuples(index=False)):
        peaks = parse_peaks(r.NMR_processed)
        if peaks is None:
            n_bad_peaks += 1
            continue
        row = (row_f19(r, peaks) if a.nucleus == "19F" else row_p31(r, peaks) if a.nucleus == "31P"
               else row_light(r, peaks, Z[a.nucleus]))
        if row is None:
            n_bad += 1
            continue
        rows.append(row)
        if i and i % 50000 == 0:
            print(f"  ... {i:,} rows, kept {len(rows):,}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"kept {len(out):,} records on {out.cansmi.nunique():,} molecules from {out.doi.nunique():,} papers | "
          f"unparseable lists {n_bad_peaks:,}, unreadable SMILES / no such atom {n_bad:,}")


if __name__ == "__main__":
    main()
