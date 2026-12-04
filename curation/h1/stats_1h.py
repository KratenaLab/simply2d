"""Table S2.1 (SI S2.1): changes to the 1H corpus, per step and net against the as-mined records.

Per-step rows are counted from the patch list (data/h1/patch_list_1h.csv, column `step`; the steps overlap, a record
can be touched by more than one). The step-1 structure rows count structure corrections only; drops of the same
campaigns are in the "dropped" row. The net rows compare the curated corpus with the as-mined records directly: records
are matched on (doi, solvent, shifts, integrals), which identifies a record because no 1H list was edited; within a
key, records with identical structures are unchanged, the remaining pairs are structure corrections, and what is
left over is removed (as-mined side) or added (curated side).

usage: python stats_1h.py --asmined h1_records.csv --curated h1_records_curated.csv --patches patch_list_1h.csv
                          --additions additions_1h.csv
"""
import argparse
from collections import Counter

import pandas as pd


def step_rows(P, n_added):
    s1, s2, s3, s1b = (P[P.step == k] for k in ("1", "2", "3", "1b"))
    fix1 = s1[s1.action == "structure_correction"].provenance.str.split(":").str[1]
    rows = [
        ("1, transfer from 13C (first pass)", "isonitrile -> nitrile", int(fix1.str.startswith("nitrile_isocyanide").sum())),
        ("", "NCS / SCN attachment swaps", int(fix1.str.startswith("attachment_swap").sum())),
        ("", "CO2Me -> COMe, confirmed by the 1H acetyl line", int((fix1 == "abbreviation_swap").sum())),
        ("", "drawn structure wrong or undetermined -> dropped", int((s1.action == "drop_record").sum())),
    ]
    p2 = s2.provenance.value_counts()
    rows += [
        ("2, model-free", "replicate disagrees", int(p2.get("h1_replicate", 0))),
        ("", "one list on two structures in a paper", int(p2.get("h1_shared_list", 0))),
        ("", "impossible line (low / high / 14-20 ppm without OH or NH)",
         f"{p2.get('h1_impossible_low', 0):,} / {p2.get('h1_impossible_high', 0):,} / {p2.get('h1_high_no_exch', 0):,}"),
        ("", "symmetric 1,3-dicarbonyl redrawn as the enol", int(p2.get("h1_enol", 0))),
        ("", "unsymmetric enols: every enol form kept with the same list",
         f"{p2.get('h1_enol_split', 0):,} (+{n_added:,} added)"),
        ("3, model screen", "drops (S1-S5)", len(s3)),
    ]
    r = s1b.route.value_counts()
    rows += [
        ("1, transfer from 13C (second pass)", "direct structure transfer / screened transfer",
         f"{r.get('A', 0):,} / {r.get('B', 0):,}"),
        ("", "structural drop transferred", int(r.get("C", 0))),
    ]
    return rows


def net_rows(R, C):
    k = ["doi", "solvent", "shifts", "integrals"]
    R = R.assign(_k=R[k].agg("|".join, axis=1))
    C = C.assign(_k=C[k].agg("|".join, axis=1))
    rg = R.groupby("_k").cansmi.apply(list)
    cg = C.groupby("_k").cansmi.apply(list)
    unchanged = corrected = removed = added = 0
    papers = {"any": set(), "removal": set(), "correction": set()}
    for key in rg.index.union(cg.index):
        a = Counter(rg.get(key, []))
        b = Counter(cg.get(key, []))
        same = sum((a & b).values())
        ra, rb = sum((a - b).values()), sum((b - a).values())
        pair = min(ra, rb)
        unchanged += same
        corrected += pair
        removed += ra - pair
        added += rb - pair
        doi = key.split("|", 1)[0]
        if pair:
            papers["correction"].add(doi)
        if ra - pair:
            papers["removal"].add(doi)
        if pair or ra != pair or rb != pair:
            papers["any"].add(doi)
    return [("net, final against as-mined", "structure corrected", corrected),
            ("", "removed", removed),
            ("", "added (extra enol forms)", added),
            ("", "unchanged", unchanged),
            ("", f"total: {len(R):,} -> {len(C):,} records", ""),
            ("", f"papers touched {len(papers['any']):,} ({len(papers['removal']):,} with a removal, "
                 f"{len(papers['correction']):,} with a structure correction)", "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asmined", required=True)
    ap.add_argument("--curated", required=True)
    ap.add_argument("--patches", required=True)
    ap.add_argument("--additions", required=True)
    a = ap.parse_args()
    P = pd.read_csv(a.patches, dtype=str, keep_default_na=False)
    A = pd.read_csv(a.additions, dtype=str, keep_default_na=False)
    cols = ["doi", "cansmi", "solvent", "shifts", "integrals"]
    R = pd.read_csv(a.asmined, usecols=cols, dtype=str, keep_default_na=False)
    C = pd.read_csv(a.curated, usecols=cols, dtype=str, keep_default_na=False)
    print(f"as-mined: {len(R):,} records from {R.doi.nunique():,} papers")
    print("Table S6. Changes to the 1H corpus.")
    print("| step | action | records |")
    net = net_rows(R, C)
    # the additions file holds one row per extra enol form; those whose source record a later step dropped are not added
    print(f"addition rows {len(A):,}, added to the corpus {net[2][2]:,}")
    for s, act, n in step_rows(P, net[2][2]) + net:
        print(f"| {s} | {act} | {n:,} |" if isinstance(n, int) else f"| {s} | {act} | {n} |")


if __name__ == "__main__":
    main()
