# Heteronucleus SI check (reader brief)

The brief given to the LLM readers that checked suspect 11B / 29Si / 31P records against their SI PDF (SI S2.2). Their
decisions, reviewed by the authors, are data/heteronuclei/patch_lists/het_si_reads.csv, applied by apply_si_reads.py.

You check NMRexp 11B / 29Si / 31P records against their SI PDF. Your package `in/reader_NN.csv` has one row per record:
`task`, `nucleus`, `doi`, `cansmi` (the structure), `shifts` (the mined list, ";"-separated), `n_envs` (distinct
nuclei of that element in the structure), `solvent`, `pdf` (local SI path(s), "|"-separated), and for conflicts
`other_measurements` (other records of the same molecule: source:value (reference)).

Read the PDF yourself (page text and page images, e.g. with PyMuPDF from a small script in your own scratch folder).
Find the compound by matching the structure (and the mined values) to the SI's characterisation paragraph, then read
the 11B / 29Si / 31P line(s) printed for it. Do not use NMR prediction tools.

## task = heading_digit
The mined list contains an integer line 1-9 ("2", "3.0"). Typical mining error: a heading or compound number ("(3)",
"2.", the "1" of a footnote, a page number) next to the NMR line was read as a peak. Decide:
- `bleed`: the integer is not a printed shift of this nucleus for this compound -> give the true list (`true_shifts`).
  If after removing it the compound has fewer lines than `n_envs` and the real line is printed elsewhere, give it.
- `real`: the SI really prints that value as the shift (e.g. 11B NMR: delta 2.0).
- `not_found`: compound or line not located.

## task = conflict (11B, 29Si, 31P)
This single-environment molecule has records that disagree by > 8 ppm. Read the printed value of this record's paper;
verdict `as_printed` (the mined value is what the SI prints for this compound), `mining_error` (give the printed value
in true_shifts), `author_error` (the SI itself is inconsistent: label swap, typo against its own series or spectrum;
say what), or `not_found`. `structure_ok` yes/no against the SI drawing. If the SI value is right and the compound is
right, say so: the disagreement then comes from the other source.
Watch for: a range with a lost minus ("-29.04 - 29.14" mined as its midpoint 0.05), solvent subscripts ("(CD3)2CO"
-> 2), "19" of "19F", values shifted by one compound in a series, broken MIDA/TIDA boron cages and other mis-drawn
rings in the structure. Count the nuclei of that element in the structure yourself where n_envs is not filled in.

## task = label_value
The mined list contains a value equal to a nucleus mass number (11, 13, 15, 19, 29, 31). Suspected mining error: the
label of a neighbouring NMR line ("19F", "11B", "13C", "31P NMR", "29Si") read as the shift. Verdicts as for
heading_digit: `real` (the SI prints that value, e.g. "31.0", "11B NMR δ 31"), `bleed` (a label; give the printed
value in true_shifts), `not_found`. Check structure_ok as before.

## Output
Append one row per input row, as soon as decided (resume: skip done rows), to `out/reader_NN.csv`:
`doi,cansmi,task,verdict,true_shifts,structure_ok,evidence,confidence`
evidence = SI page + the exact printed text. When done, reply with counts per task and verdict.

## How the verdicts became patch-list actions
- `real` / `as_printed` with structure_ok = yes: keep (restores a record an automatic rule had dropped).
- `bleed` / `mining_error`: repair_peaks with the printed value(s).
- structure_ok = no, `not_found`, or a conflicting molecule without any confirmed value: drop_record. Records without a
  readable source are kept only within 2 ppm of a confirmed value of the same molecule.
