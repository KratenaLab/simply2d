# Heteronucleus curation (SI S2.2-S2.5, Tables S2.2-S2.4)

NMRexp 19F, 31P, 11B and 29Si records -> the cleaned heteronucleus corpora the models were trained on. Same rule as for
13C: correct only beyond reasonable doubt, otherwise remove; no prediction model decides a record. Every change is a
row of a patch list (data/heteronuclei/patch_lists/), pinned to its record by (doi or reference, cansmi, mined list).

| step | script | output |
|---|---|---|
| 0 as mined | `extract_het.py <NMRexp parquet> --nucleus 19F\|31P\|11B\|29Si --out ...` | f19_records.csv, p31_records.csv, b11_records.csv, si29_records.csv |
| 19F checks | `f19_checks.py f19_records.csv <out>` | f19_flags.csv, f19_windows.json (frozen windows of the reviewed pass) |
| 19F patch list | `f19_patch_list.py f19_records.csv f19_flags.csv f19_windows.json <out>` | f19_patch_list.csv, f19_records_cleaned.csv (Table S2.2) |
| 19F second pass | `f19_checks.py f19_records_cleaned.csv <out> --recheck` | 374 further records flagged, left in |
| 19F external | `extract_nmrshiftdb2_19f.py`, `f19_external.py` (Rao PFAS SI not redistributed; keys in data/heteronuclei/rao_pfas_keys.csv) | f19_extra_labels.csv for the store builder |
| 31P merge + checks | `p31_checks.py --ilm Ilm-NMR-P31.csv --nmrexp p31_records.csv --corrections data/heteronuclei/p31_ilm_corrections --holdout nmrshiftdb2_split.csv --out_dir <out>` | p31_corpus_checked.csv (hand corrections to Ilm via `p31_corrections.py`) |
| 31P patch list | `p31_patch_list.py p31_corpus_checked.csv <out>` | p31_patch_list.csv, p31_records_cleaned.csv |
| 11B / 29Si | `b11_si29_checks.py --b11 b11_records.csv --si29 si29_records.csv --out_dir <out>` | b11_ / si29_ patch_list.csv, records_cleaned.csv |
| SI reads | `apply_si_reads.py --reads het_si_reads.csv --nucleus 11B\|29Si\|31P --records <cleaned> --raw <as mined> --out <final> [--mida b11_mida_patch_list.csv]` | the final corpora (+ .summary.json); brief: reader_briefs/het_si_reads.md |
| counts | `stats.py --work <out> ...` | SI S2.2-S2.5 numbers, Tables S2.2-S2.4 |

For 31P, `--raw` of apply_si_reads.py is the 31P cleaned corpus itself and the output directory layout expected by
stats.py is `<out>/f19/`, `<out>/p31/` (p31_records_final.csv), `<out>/b11si29/` (b11_records_final.csv,
si29_records_final.csv).

Inputs not in this repository: NMRexp (Zenodo 10.5281/zenodo.17296666), Ilm-NMR-P31 (github.com/clacor/Ilm-NMR-P31,
BSD-3), the nmrshiftdb2 SDF with signals, the nmrshiftdb2 split (training/make_nmrshiftdb2_split.py), the SI 3 file of
Rao et al. (ES&T 2026).
