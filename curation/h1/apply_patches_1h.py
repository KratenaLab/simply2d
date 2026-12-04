"""Apply the 1H patch list to the as-mined NMRexp 1H records: the curated 1H corpus (SI S2.1, Table S2.1).

The patch list (data/h1/patch_list_1h.csv) carries one row per edit, with the step that produced it:
  1   structure transfer from 13C, first pass (transfer_13c.py first)
  2   model-free checks with the curation rules (checks_1h.py -> build_patches_1h.py)
  3   model screen (screen_1h.py)
  1b  structure transfer from 13C, second pass (transfer_13c.py second)
Steps 1, 2 and 3 are applied together to the as-mined records; a record is identified by (doi, cansmi, shifts), the
`match_shifts` pin, and a drop wins over a structure correction on the same record. The extra enol forms
(data/h1/additions_1h.csv) are then appended as copies of their surviving source record under the new structure.
Step 1b is applied to that result, keyed by (doi, cansmi) with exactly one record per key. No peak list is edited.

The models were trained on this corpus; the 1H corpus has no separate published version.
usage: python apply_patches_1h.py --records h1_records.csv --patches patch_list_1h.csv --additions additions_1h.csv
                                  --out h1_records_curated.csv [--upto 2]
--upto 2 writes the corpus the model screen ran on (input --live of screen_1h.py): steps 1 and 2 without the
unsymmetric-enol rows and their additions, which were decided after the screen.
"""
import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canon(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def apply_first(d, P, A):
    """steps 1, 2, 3 (+ enol additions) on the as-mined records"""
    n0 = len(d)
    key = d.doi + "|" + d.cansmi + "|" + d.shifts.astype(str)
    bkey = P.doi + "|" + P.cansmi + "|" + P.match_shifts.astype(str)
    drop = set(bkey[P.action == "drop_record"])
    fixed = P.action == "structure_correction"
    fix = dict(zip(bkey[fixed], P.value[fixed]))
    unmatched = len(set(bkey) - set(key))
    keep = ~key.isin(drop)
    d = d[keep].copy()
    k2 = key[keep]
    new = k2.map(fix)
    n_fix = int(new.notna().sum())
    src_rows = d.copy()
    src_rows["_key"] = k2.values
    d.loc[new.notna(), "cansmi"] = [canon(s) for s in new[new.notna()]]
    extra = []
    if A is not None:
        akey = A.doi + "|" + A.source_cansmi + "|" + A.shifts.astype(str)
        srcmap = src_rows.drop_duplicates("_key").set_index("_key")
        for kk, smi in zip(akey, A.cansmi):
            if kk in srcmap.index:
                row = srcmap.loc[kk].copy()
                row["cansmi"] = smi
                extra.append(row)
        if extra:
            d = pd.concat([d, pd.DataFrame(extra)], ignore_index=True)
    print(f"steps 1-3: {n0:,} records; dropped {n0 - (len(d) - len(extra)):,}; structures corrected {n_fix:,}; "
          f"added (extra enol forms) {len(extra):,}; patch rows matching no record {unmatched} -> {len(d):,}", flush=True)
    return d.reset_index(drop=True)


def apply_second(H, L):
    """step 1b on the result of steps 1-3: keyed by (doi, cansmi), one record per key"""
    hidx = {k: i for i, k in enumerate(zip(H.doi.str.lower(), H.cansmi))}
    out = H.copy()
    drop = []
    n_fix = 0
    for r in L.itertuples():
        i = hidx[(r.doi.lower(), r.cansmi)]
        if r.action == "drop_record":
            drop.append(i)
        else:
            out.at[i, "cansmi"] = canon(r.value)
            n_fix += 1
    out = out.drop(index=drop)
    print(f"step 1b: {len(L):,} rows (structure corrections {n_fix:,}, drops {len(drop):,}); "
          f"{len(H):,} -> {len(out):,} records", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True, help="as-mined NMRexp 1H records")
    ap.add_argument("--patches", type=Path, required=True)
    ap.add_argument("--additions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--upto", choices=["2", "1b"], default="1b",
                    help="2: the corpus the model screen saw (steps 1 + 2 without the unsymmetric-enol rows)")
    a = ap.parse_args()
    d = pd.read_csv(a.records, dtype=str, keep_default_na=False)
    P = pd.read_csv(a.patches, dtype=str, keep_default_na=False)
    A = pd.read_csv(a.additions, dtype=str, keep_default_na=False)
    if a.upto == "2":
        H = apply_first(d, P[P.step.isin(["1", "2"]) & (P.provenance != "h1_enol_split")], None)
    else:
        H = apply_first(d, P[P.step.isin(["1", "2", "3"])], A)
    if a.upto == "1b":
        H = apply_second(H, P[P.step == "1b"])
    H.to_csv(a.out, index=False)
    print(f"curated 1H corpus: {len(H):,} records -> {a.out}")


if __name__ == "__main__":
    main()
