"""Apply the SI-read decisions to a cleaned 11B / 29Si / 31P corpus, and the MIDA normalisation to 11B (SI S2.2, Tables S2.3, S2.4).

Three kinds of suspect value could not be settled by the model-free checks and were read against the SI by LLM readers
(curation/heteronuclei/reader_briefs/het_si_reads.md): values equal to a nucleus mass number (a heading such as "19F"
mined as a line), integer lines 1-9 (compound numbers) and replicate conflicts without a consensus. The decisions file
(het_si_reads.csv; one row per read record: nucleus, source, doi, ref, cansmi, shifts, reason_flag, action, value,
verdict, confidence, evidence) holds per record:
  keep          the mined value is what the SI prints (also restores a record an automatic rule had dropped)
  repair_peaks  replace the shift list by the printed value(s)
  drop_record   wrong structure, unconfirmable, or no confirmed value for a conflicting molecule
Records are matched on (doi or reference, cansmi, mined shift list). A keep / repair of a record that is no longer in
the cleaned corpus restores it from --raw.

--mida (11B only): intact MIDA boronate cages drawn flat (B-O ester, no N->B bond) are rewritten in place to the dative
[B-]/[N+] form; one patch-list row per structure (cansmi -> value, action structure_correction).

Also writes <out stem>.summary.json (counts per decision; read by stats.py).

usage: python apply_si_reads.py --reads het_si_reads.csv --nucleus 11B --records b11_records_cleaned.csv \
           --raw b11_records.csv --out b11_records_final.csv [--mida b11_mida_patch_list.csv]
       (31P: --raw = the 31P cleaned corpus itself, reference column `ref`)
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def norm(s):
    return ";".join(f"{float(x):g}" for x in str(s).split(";") if x.strip()) if str(s) not in ("", "nan") else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", type=Path, required=True)
    ap.add_argument("--nucleus", required=True, choices=["11B", "29Si", "31P"])
    ap.add_argument("--records", type=Path, required=True, help="cleaned corpus after the model-free patch list")
    ap.add_argument("--raw", type=Path, required=True, help="where a restored record is taken from")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mida", type=Path, default=None, help="11B: MIDA normalisation patch list")
    a = ap.parse_args()
    nuc = a.nucleus
    keycol = "ref" if nuc == "31P" else "doi"
    L = pd.read_csv(a.reads, dtype=str).fillna("")
    led = L[L.nucleus == nuc].copy()
    d = pd.read_csv(a.records, low_memory=False)
    n_in = len(d)
    led["ref_"] = [(r.doi if nuc != "31P" or r.source != "ilm" else r.ref) or r.ref for r in led.itertuples()]
    key = lambda ref, smi, sh: (str(ref).lower().strip(), smi, norm(sh))
    d["_k"] = [key(x, y, s) for x, y, s in zip(d[keycol].astype(str), d.cansmi, d.shifts)]
    if nuc == "31P":   # Ilm references are free text: also match them on (reference prefix, cansmi, shifts)
        d["_k2"] = [(str(x).lower()[:120], y, norm(s)) for x, y, s in zip(d[keycol].astype(str), d.cansmi, d.shifts)]
    n = dict(drop=0, repair=0, restore=0, keep=0, unmatched=0)
    drop_idx = set()
    raw = None
    for r in led.itertuples():
        k = key(r.ref_, r.cansmi, r.shifts)
        hit = d.index[d._k == k]
        if not len(hit) and nuc == "31P":
            hit = d.index[d._k2 == (str(r.ref).lower()[:120], r.cansmi, norm(r.shifts))]
        if not len(hit):
            if r.action in ("keep", "repair_peaks"):
                if raw is None:
                    raw = pd.read_csv(a.raw, low_memory=False)
                    raw_k = [key(x, y, s) for x, y, s in zip(raw[keycol].astype(str), raw.cansmi, raw.shifts)]
                m = [i for i, x in enumerate(raw_k) if x == k]
                if m:   # a record an automatic rule had dropped: restore it
                    row = raw.iloc[[m[0]]].copy()
                    if r.action == "repair_peaks":
                        row["shifts"] = r.value
                    d = pd.concat([d, row.reindex(columns=d.columns)], ignore_index=True)
                    n["restore"] += 1
                    continue
            if r.action != "drop_record":
                n["unmatched"] += 1
            continue
        if r.action == "drop_record":
            drop_idx |= set(hit); n["drop"] += 1
        elif r.action == "repair_peaks":
            d.loc[hit, "shifts"] = r.value; n["repair"] += 1
        else:
            n["keep"] += 1
    d = d.drop(index=sorted(drop_idx)).drop(columns=[x for x in ("_k", "_k2") if x in d])
    print(f"{nuc}: {n_in:,} -> {len(d):,} records | {n}")
    if a.mida is not None:
        mp = pd.read_csv(a.mida)
        mp = dict(zip(mp.cansmi, mp.value))
        hit = d.cansmi.isin(mp)
        d.loc[hit, "cansmi"] = d.loc[hit, "cansmi"].map(mp)
        n["mida_records"], n["mida_structures"] = int(hit.sum()), len(set(d.cansmi[hit]))
        print(f"MIDA normalisation: {n['mida_records']} records on {n['mida_structures']} structures")
    d.to_csv(a.out, index=False)
    n.update(records_in=n_in, records_out=len(d))
    a.out.with_suffix(".summary.json").write_text(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
