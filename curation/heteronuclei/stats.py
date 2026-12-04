"""Counts of the heteronucleus curation: SI S2.2 (SI reads), S2.3 + Table S2.2 (19F), S2.4 + Table S2.3 (31P), S2.5 + Table S2.4
(11B, 29Si), from the outputs of the curation pipeline (README.md in this folder).

--work is the pipeline's output directory: f19/ (f19_patch_list.csv, f19_records_cleaned.csv, f19_flags_recheck.csv),
p31/ (p31_corpus_checked.csv, p31_patch_list.csv, p31_records_cleaned.csv, p31_records_final.csv + .summary.json),
b11si29/ (b11_ / si29_ patch_list.csv, records_cleaned.csv, records_final.csv + .summary.json).

usage: python stats.py --work <dir> --f19_raw f19_records.csv --b11_raw b11_records.csv --si29_raw si29_records.csv \
           --reads het_si_reads.csv --corrections <dir of Ilm correction tables> --ilm Ilm-NMR-P31.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def table(rows):
    return "\n".join(["| edit | records |", "|---|---:|"] + [f"| {k} | {v:,} |" for k, v in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--f19_raw", type=Path, required=True)
    ap.add_argument("--b11_raw", type=Path, required=True)
    ap.add_argument("--si29_raw", type=Path, required=True)
    ap.add_argument("--reads", type=Path, required=True)
    ap.add_argument("--corrections", type=Path, required=True)
    ap.add_argument("--ilm", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    W = a.work
    md = []

    # ---- S2.2: SI reads
    R = pd.read_csv(a.reads, dtype=str).fillna("")
    lab, intl = R[R.reason_flag == "label_value"], R[R.reason_flag == "integer_line"]
    conf = R[R.reason_flag.str.contains("conflict")]
    md += ["## S2.2 SI reads (11B, 29Si, 31P)", "",
           f"- values equal to a nucleus mass number: {len(lab):,}; genuine {int((lab.verdict == 'real').sum()):,}, "
           f"headings {int((lab.verdict == 'bleed').sum()):,}, not found {int((lab.verdict == 'not_found').sum()):,}",
           f"- integer lines 1-9: {len(intl):,}; genuine {int((intl.verdict == 'real').sum()):,}, compound numbers "
           f"{int((intl.verdict == 'bleed').sum()):,}",
           f"- replicate conflicts without a clear consensus: {len(conf):,} records ({int((conf.verdict != 'unread').sum()):,} "
           f"read against the SI, {int((conf.verdict == 'unread').sum()):,} without a readable source)",
           f"- structure does not match the SI (dropped): "
           f"{int(R.evidence.str.startswith('structure does not match the SI').sum()):,}", ""]

    # ---- S2.3 / Table S2.2: 19F
    raw = pd.read_csv(a.f19_raw, low_memory=False, usecols=["doi"])
    P = pd.read_csv(W / "f19" / "f19_patch_list.csv")
    clean = pd.read_csv(W / "f19" / "f19_records_cleaned.csv", low_memory=False, usecols=["doi"])
    c = P.provenance.value_counts()
    md += ["## S2.3 19F", "", f"NMRexp 19F: {len(raw):,} records from {raw.doi.nunique():,} papers; patch list "
           f"{len(P):,} edits over {P.doi.nunique():,} papers; cleaned corpus {len(clean):,} records.", "",
           "Table S2.2", "", table([
               ("paper-wide referencing error repaired", c.get("f19_reference", 0)),
               ("lost minus sign restored", c.get("f19_sign", 0)),
               ("repair attempted but failed verification -> dropped",
                c.get("f19_reference_failed", 0) + c.get("f19_sign_failed", 0)),
               ("heading digit or reference line removed", c.get("f19_line_removed", 0)),
               ("dropped: line outside the window of every fluorine type drawn", c.get("f19_window", 0)),
               ("dropped: perfluoroalkyl chain drawn as CF3", c.get("f19_perfluoro", 0)),
               ("dropped: one list on two structures", c.get("f19_shared_list", 0)),
               ("dropped: replicates disagree", c.get("f19_replicate", 0))]), ""]
    rc = W / "f19" / "f19_flags_recheck.csv"
    if rc.exists():
        F = pd.read_csv(rc)
        md += [f"Second pass with re-learned windows: {int((F.action != 'none (info only)').sum()):,} records flagged "
               f"(left in).", ""]

    # ---- S2.4 / Table S2.3: 31P
    from p31_checks import read_ilm
    from p31_corrections import load_corrections
    corr = load_corrections(a.corrections, verbose=False)
    rows, _ = read_ilm(a.ilm)
    fixed = corr.apply_rows(rows, verbose=False)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    n_bad = sum(Chem.MolFromSmiles(str(s)) is None for _, s, _ in fixed)
    C = pd.read_csv(W / "p31" / "p31_corpus_checked.csv", low_memory=False, usecols=["source", "nmrshiftdb2_holdout"])
    Q = pd.read_csv(W / "p31" / "p31_patch_list.csv")
    cl = pd.read_csv(W / "p31" / "p31_records_cleaned.csv", low_memory=False, usecols=["source", "nmrshiftdb2_holdout"])
    fin = pd.read_csv(W / "p31" / "p31_records_final.csv", low_memory=False, usecols=["source"])
    s31 = json.loads((W / "p31" / "p31_records_final.summary.json").read_text())
    q = Q.provenance.value_counts()
    md += ["## S2.4 31P", "",
           f"Ilm-NMR-P31: {len(rows):,} rows; hand corrections {len(corr.shift)} shifts, {len(corr.relabel)} relabel, "
           f"{len(corr.delete)} deletions, {sum(len(v) for v in corr.drop_value.values())} outliers -> {len(fixed):,} rows, "
           f"of which {n_bad} SMILES do not parse in RDKit.",
           f"Merged corpus: {len(C):,} measurements (Ilm {int((C.source == 'ilm').sum()):,}, NMRexp "
           f"{int((C.source == 'nmrexp').sum()):,}); after the model-free patch list {len(cl):,} (Ilm "
           f"{int((cl.source == 'ilm').sum()):,}, NMRexp {int((cl.source == 'nmrexp').sum()):,}); in the nmrshiftdb2 "
           f"hold-out {int(cl.nmrshiftdb2_holdout.sum()):,}.", "", "Table S2.3", "", table([
               ("lost minus sign restored (replicates at the negated value)", q.get("p31_sign", 0)),
               ("heading digit removed", q.get("p31_line_removed", 0)),
               ("dropped: outside every type window", q.get("p31_window", 0)),
               ("dropped: sign suspicious, no replicate to decide", q.get("p31_sign_unconfirmed", 0)),
               ("dropped: one list on two structures", q.get("p31_shared_list", 0)),
               ("dropped: replicates disagree", q.get("p31_replicate", 0)),
               ("dropped: phosphine at its own chalcogenide's shift", q.get("p31_chalcogenide_value", 0)),
               ("SI read: dropped", s31["drop"]), ("SI read: repaired", s31["repair"]),
               ("final (measurements)", len(fin))]), ""]

    # ---- S2.5 / Table S2.4: 11B and 29Si
    cols = {}
    for n, rawp in (("b11", a.b11_raw), ("si29", a.si29_raw)):
        L = pd.read_csv(W / "b11si29" / f"{n}_patch_list.csv")
        s = json.loads((W / "b11si29" / f"{n}_records_final.summary.json").read_text())
        pv = L.provenance.value_counts()
        conflict = int(pv.get(f"{n}_replicate_conflict", 0))
        drops = int((L.action == "drop_record").sum()) - conflict
        cols[n] = [f"{len(pd.read_csv(rawp, usecols=['doi'])):,}",
                   f"{drops}; {int((L.action == 'remove_peak').sum()) or '–'}; {int((L.action == 'repair_peaks').sum()) or '–'}",
                   conflict, f"{s['drop']} / {s['repair']} / {s['restore']}", s.get("mida_structures", "–"),
                   f"{s['records_out']:,}"]
    lab9 = ["as mined", "model-free checks (drops; heading digits removed; signs restored)",
            "replicate conflicts without consensus (dropped)", "SI reads: dropped / repaired / restored",
            "MIDA boronates drawn flat, normalised to the dative B-N form", "final"]
    md += ["## S2.5 11B and 29Si (Table S2.4)", "", "| | 11B | 29Si |", "|---|---:|---:|"] + \
          [f"| {l} | {x} | {y} |" for l, x, y in zip(lab9, cols["b11"], cols["si29"])] + [""]
    print("\n".join(md))


if __name__ == "__main__":
    main()
