"""Stage 0: the 13C records of NMRexp (CC-BY-4.0, Zenodo 10.5281/zenodo.17296666, NMRexp_10to24_1_1004.parquet).

Rows with NMR_type "13C NMR"; the processed peak column gives (shift, multiplicity, J) entries, of which the shift is
kept (a printed range becomes its mean); records with an unparseable list, an unreadable SMILES or no carbon are
dropped. Per record the canonical SMILES, the number of carbon atoms and of symmetry-distinct carbon environments
(RDKit canonical ranks without tie-breaking) are stored.

  python extract_13c.py <NMRexp_10to24_1_1004.parquet> <records.csv> [--start N --end M]
"""
import argparse
import ast
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

PARQ = OUT = None                                 # set from the command line

COLS = ["Filename", "SMILES", "NMR_type", "NMR_frequency", "NMR_solvent",
        "NMR_shift_text", "NMR_processed", "Atom_number",
        "Atom_number_diff_env", "Atom_number_abstract"]


def parse_peaks(s):
    """13C NMR_processed: list of (shift, multiplicity, Js). Return floats."""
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


def main():
    global PARQ, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 = all")
    ap.add_argument("--report-only", action="store_true",
                    help="profile the assembled CSV, no parsing")
    args = ap.parse_args()
    PARQ, OUT = args.parquet, args.out

    if args.report_only:
        out = pd.read_csv(OUT)
    else:
        df = pd.read_parquet(PARQ, columns=COLS,
                             filters=[("NMR_type", "==", "13C NMR")])
        end = args.end or len(df)
        df = df.iloc[args.start:end]
        print(f"13C slice [{args.start}:{end}] -> {len(df)} records")

        rows = []
        n_bad_smiles = n_bad_peaks = 0
        mol_cache = {}  # raw SMILES -> (cansmi, n_c_atoms, n_c_envs) | None
        for i, r in enumerate(df.itertuples(index=False)):
            peaks = parse_peaks(r.NMR_processed)
            if peaks is None:
                n_bad_peaks += 1
                continue
            key = r.SMILES
            info = mol_cache.get(key, "miss")
            if info == "miss":
                info = None
                m = (Chem.MolFromSmiles(key)
                     if isinstance(key, str) else None)
                if m is not None:
                    c_atoms = [a.GetIdx() for a in m.GetAtoms()
                               if a.GetAtomicNum() == 6]
                    if c_atoms:
                        ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
                        info = (Chem.MolToSmiles(m), len(c_atoms),
                                len({ranks[j] for j in c_atoms}))
                mol_cache[key] = info
            if info is None:
                n_bad_smiles += 1
                continue
            cansmi, n_c, c_envs = info
            rows.append({
                "doi": r.Filename.replace("_", "/", 1),
                "smiles_raw": r.SMILES,
                "cansmi": cansmi,
                "solvent": r.NMR_solvent,
                "freq_mhz": r.NMR_frequency,
                "n_peaks": len(peaks),
                "shifts": ";".join(f"{p:g}" for p in peaks),
                "n_c_atoms": n_c,
                "n_c_envs": c_envs,
                "decl_atom_number": r.Atom_number,
                "decl_diff_env": r.Atom_number_diff_env,
            })
            if i % 50000 == 0:
                print(f"  ... {i} rows, kept {len(rows)}", file=sys.stderr,
                      flush=True)

        part = pd.DataFrame(rows)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        hdr = not OUT.exists() or args.start == 0
        part.to_csv(OUT, mode="a", index=False, header=hdr)
        print(f"kept {len(part)} | dropped bad SMILES/no-C {n_bad_smiles}, "
              f"bad peaks {n_bad_peaks} (appended to {OUT.name})")
        return
    print("unique molecules (cansmi):", out["cansmi"].nunique())
    vc = out["n_c_envs"].value_counts().sort_index()
    print("C envs per molecule (top):", vc.head(12).to_dict())
    print("peaks per record (top):",
          out["n_peaks"].value_counts().sort_index().head(12).to_dict())
    print("top solvents:", out["solvent"].value_counts().head(8).to_dict())
    eq = (out["decl_diff_env"] == out["n_c_envs"]).mean()
    print(f"decl diff_env == measured n_c_envs: {eq:.3f}")
    pk_eq = (out["n_peaks"] == out["n_c_envs"]).mean()
    pk_le = (out["n_peaks"] <= out["n_c_envs"]).mean()
    print(f"n_peaks == n_c_envs: {pk_eq:.3f}   n_peaks <= n_c_envs: {pk_le:.3f}")
    allsh = np.array([float(x) for s in out["shifts"] for x in s.split(";")])
    print(f"shift values: n={len(allsh)} min={allsh.min():.1f} "
          f"max={allsh.max():.1f} median={np.median(allsh):.1f} "
          f"p1={np.percentile(allsh, 1):.1f} "
          f"p99={np.percentile(allsh, 99):.1f}")


if __name__ == "__main__":
    main()
