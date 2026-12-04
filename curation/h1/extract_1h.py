"""Stage 0: the 1H records of NMRexp (CC-BY-4.0, Zenodo 10.5281/zenodo.17296666, NMRexp_10to24_1_1004.parquet), the
as-mined input of the 1H curation (SI S2.1; h1_records.csv for transfer_13c.py, checks_1h.py, screen_1h.py and
apply_patches_1h.py).
Rows with NMR_type "1H NMR". The processed peak column gives (multiplicity, [J ...], integral as "nH", high, low) per
signal; the shift is the midpoint of high and low and the width their difference; an integral that is not of the form
"<number>H" is left empty. One unparseable signal drops the record, as do an unreadable SMILES and a structure without
H. Per record the canonical SMILES, the total and exchangeable (N-, O-, S-bound) H count, the number of H-bearing
environments (RDKit canonical ranks without tie-breaking) and the number of heavy atoms are stored.
Output columns: doi, smiles_raw, cansmi, solvent, freq_mhz, n_peaks, shifts, widths, integrals, mults, js,
n_missing_int, sum_integral, n_h_total, n_h_exch, n_h_envs, n_heavy, decl_atom_number, decl_diff_env.
  python extract_1h.py <NMRexp_10to24_1_1004.parquet> <h1_records.csv>
"""
import argparse
import ast
import re
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

COLS = ["Filename", "SMILES", "NMR_type", "NMR_frequency", "NMR_solvent", "NMR_shift_text", "NMR_processed",
        "Atom_number", "Atom_number_diff_env", "Atom_number_abstract"]
EXCHANGEABLE = {7, 8, 16}          # N, O, S: their protons are counted, never removed from a label
INT_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*H\s*$", re.I)


def parse_integral(s):
    """'2H' -> 2.0, '1.5H' -> 1.5, anything else -> None"""
    if not isinstance(s, str):
        return None
    m = INT_RE.match(s)
    return float(m.group(1)) if m else None


def parse_peaks(s):
    """list of signals, or None if any signal cannot be read"""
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
        if not isinstance(p, (tuple, list)) or len(p) < 5:
            return None
        mult, js, integ, hi, lo = p[0], p[1], p[2], p[3], p[4]
        try:
            hi, lo = float(hi), float(lo)
        except (TypeError, ValueError):
            return None
        out.append({"mult": str(mult) if mult is not None else "",
                    "js": [str(x) for x in js] if isinstance(js, (list, tuple)) else [],
                    "integral": parse_integral(integ), "shift": (hi + lo) / 2.0, "width": abs(hi - lo)})
    return out


def mol_profile(smi):
    """(cansmi, n_h_total, n_h_exch, n_h_envs, n_heavy), or None for an unreadable structure or one without H"""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    n_h_total = n_h_exch = 0
    for a in m.GetAtoms():
        nh = a.GetTotalNumHs()
        n_h_total += nh
        if a.GetAtomicNum() in EXCHANGEABLE:
            n_h_exch += nh
    if n_h_total == 0:
        return None
    ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
    envs = {int(ranks[a.GetIdx()]) for a in m.GetAtoms() if a.GetTotalNumHs() > 0}
    return Chem.MolToSmiles(m), n_h_total, n_h_exch, len(envs), m.GetNumAtoms()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    df = pd.read_parquet(a.parquet, columns=COLS, filters=[("NMR_type", "==", "1H NMR")])
    print(f"1H rows: {len(df):,}", flush=True)
    rows, bad_smiles, bad_peaks, cache = [], 0, 0, {}
    for i, r in enumerate(df.itertuples(index=False)):
        peaks = parse_peaks(r.NMR_processed)
        if peaks is None:
            bad_peaks += 1
            continue
        if r.SMILES not in cache:
            cache[r.SMILES] = mol_profile(r.SMILES)
        info = cache[r.SMILES]
        if info is None:
            bad_smiles += 1
            continue
        cansmi, n_h_total, n_h_exch, n_h_envs, n_heavy = info
        integs = [p["integral"] for p in peaks]
        rows.append({"doi": r.Filename.replace("_", "/", 1), "smiles_raw": r.SMILES, "cansmi": cansmi,
                     "solvent": r.NMR_solvent, "freq_mhz": r.NMR_frequency, "n_peaks": len(peaks),
                     "shifts": ";".join(f"{p['shift']:g}" for p in peaks),
                     "widths": ";".join(f"{p['width']:g}" for p in peaks),
                     "integrals": ";".join("" if p["integral"] is None else f"{p['integral']:g}" for p in peaks),
                     "mults": ";".join(p["mult"] for p in peaks),
                     "js": "|".join(",".join(p["js"]) for p in peaks),
                     "n_missing_int": sum(1 for x in integs if x is None),
                     "sum_integral": float(sum(x for x in integs if x is not None)),
                     "n_h_total": n_h_total, "n_h_exch": n_h_exch, "n_h_envs": n_h_envs, "n_heavy": n_heavy,
                     "decl_atom_number": r.Atom_number, "decl_diff_env": r.Atom_number_diff_env})
        if i % 100000 == 0:
            print(f"  {i:,} rows, kept {len(rows):,}", file=sys.stderr, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"kept {len(rows):,}; dropped: unreadable SMILES or no H {bad_smiles:,}, unreadable signal list {bad_peaks:,}"
          f" -> {a.out}")


if __name__ == "__main__":
    main()
