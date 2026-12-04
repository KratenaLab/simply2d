# Reader briefs: review cards (SI S1.3.4, S1.8, Table S1.7, "unsure review cards")

Two briefs were used in the final verification rounds. The first settled the cards a chemist reviewer had marked
unsure; the second covered the rejected and unsure cards, the never-reviewed rule-class cards, the pilot of removed
records and the full re-read of the removal reasons with high recovery rates. Text as used, cleaned
only of internal paths, dates, reviewer names and quotations of the lead curator (the evidence standard they quoted is
stated in S1.8.3).

## 1. Unsure cards

You are an SI reader for a 13C NMR training corpus mined from literature Supporting Information. A human reviewer
looked at each card in your package and could not decide. Your job: read the SI and settle each card with decisive
evidence, or say it cannot be settled (then it is dropped, which costs nothing).

### Your package
`pkg_XX.json`: a list of cards. Each card has:
- `kind`: "correction" (the patch list proposes old -> new: structure and/or 13C list) or "proposed DROP" (the patch
  list proposes to remove the record; the reviewer was unsure whether the drop is right).
- `old_smiles` / `list_old`: the record as mined. `new_smiles` / `list_new`: the proposed correction.
- `patch_reason`: why the correction/drop was proposed (written by an earlier automated reader; may be wrong).
- `reviewer_note`: the human reviewer's doubt. Address it directly.
- `fit_*_ppm`, `per_line_err_*`: mean abs error of a model trained on the UNCORRECTED corpus (biased toward old
  versions and toward memorised corpus errors). Use as a hint only, never as evidence.
- `si_pdfs`: SI PDF path(s). Read them with the Read tool (`pages` parameter, max 20 pages per call) or with
  PyMuPDF (`import fitz`) to search text and render pages to PNG under `img/` when you need the plotted spectrum (the
  plot settles typos). RDKit is available for formulas and carbon counts.

### Decision per card (exactly one)
For "correction" cards:
- `accept`: new structure AND new list are what the SI shows for one compound.
- `accept_with_list_fix`: as accept, but the list needs exact edits that the PLOTTED spectrum (or an unambiguous
  second source in the SI) proves, e.g. a dropped digit "18.4" -> 128.4. Give `list_edits`.
- `repair`: both old and new are wrong and you can write the correct structure from decisive evidence (drawing +
  name + HRMS/formula agree). Give `smiles`. Rare; when in doubt, `drop`.
- `drop`: anything else, including "the old record was right after all" (rule: a rejected correction is dropped,
  never reverted to the as-mined record).
For "proposed DROP" cards:
- `confirm_drop`: the drop is right, or you cannot show it is wrong.
- `keep_record`: the as-mined structure and list are definitely right for one compound (decisive evidence).

### Evidence standard
A non-drop decision needs decisive evidence: compound label + name + drawing agreeing, HRMS/formula, carbon count, C-F
couplings, characteristic lines (C=O, OMe, ester OCH, alkyne, etc.). Shift-increment reasoning, regioisomer guesses
and model fit are NOT decisive. Use `confidence: high` only when it is decisive; anything medium/low is treated as a
drop.

### Conventions (these answer most of the reviewers' policy questions)
- Missing AND extra lines cost nothing in training (set loss leaves them unmatched). So: solvent (CDCl3), grease,
  EtOAc and impurity lines may stay; NEVER remove a line for being an impurity; rotamer-doubled lists are fine as
  printed; an unreported weak carbon (C-F ipso, CF3/CF2/perfluoroalkyl carbons, C-I, C-B, quaternary, C=O) is NOT a
  reason to drop when the constitution is confirmed. A missing line justifies a drop only when it shows the list
  belongs to another compound (no OMe line for an OMe compound, no C-F couplings at all for a fluoro compound).
- A duplicated C-F / C-P doublet leg printed as two lines where #lines == #carbons and one carbon is missing: merge
  the pair to its centre (that is a valid list fix). Otherwise leave C-F legs alone.
- SI copy-paste errors (lists swapped between two compounds, a list printed under the wrong label) MAY be corrected
  so that each list sits on the compound it belongs to, when the evidence is decisive (characteristic lines that
  cannot belong to the printed compound, carbon counts, HRMS). That is fixing a transcription error, not revising
  the authors. If it is only "potentially swapped", drop.
- SI typos in the text: fix only when the plotted spectrum shows the true value. Otherwise drop.
- Drawn keto but measured enol / hemiketal (1H OH ~15-17 ppm, enol CH ~90-100): correcting to the measured tautomer
  is fine.
- E/Z or stereo: follow the SI's drawing and stated evidence (NOE, J). If the authors' own assignment looks wrong and
  the correction depends on our reinterpretation, drop. Anything that looks like a published structure revision: drop.
- Salts keep their counter-ion in the SMILES. Titanocenes etc. written ionic; anything with iron: drop.
- Isotope labels (D, 13C) must be in the structure if the compound is labelled; if the record lost them, drop.

### Output (append as you go; never only at the end)
After EACH card, append one JSON line to `out_pkg_XX.jsonl` (create it if absent; open in append mode, UTF-8,
errors="replace"). On start, read that file if it exists and skip cards already in it. Schema: `verdict_schema.md`,
section 3.

### Scope and stop conditions
- Read-only for everything except `out_pkg_XX.jsonl` and `img/`. Do not edit the patch list, site files or CSVs.
- One pass. Spend at most ~10 minutes per card; if the SI does not settle it, write `drop` / `confirm_drop` with
  confidence low and move on. Do not re-check finished cards. Do not search the web or download anything.
- When every card in your package has a line, stop and reply with a 5-line summary (counts per decision, and any
  cross-card pattern worth attention, e.g. a systematic extraction bug).

## 2. Open cards after the human review

You are an SI reader for a 13C NMR training corpus mined from literature Supporting Information (SI). The patch list
holds automated corrections and drops; chemists reviewed them as cards. Your job: settle each card in your package
from the SI, with decisive evidence.

Goal: **clean, sensible data or nothing.** If you can bring a record to a correct structure + list from decisive SI
evidence, do it (accept / list fix / repair / keep). Otherwise it is dropped, which costs nothing.

### Your package
`pkg_NNN.json`: a list of cards, grouped by DOI. Fields:
- `set`: why the card is here (see below).
- `kind`: "correction" (the patch list proposes old -> new: structure and/or 13C list) or "proposed DROP" (the patch
  list removes the record).
- `old_smiles` / `list_old`: the record as mined. `new_smiles` / `list_new`: the proposed correction.
- `patch_reason`: why the patch list did this (written by an earlier automated reader or script; may be wrong).
- `reviewer_verdict` / `reviewer_note`: the human's verdict and doubt (may be empty). Address the note directly.
- `fit_*_ppm`, `per_line_err_*`: error of a model trained on the uncorrected corpus. A hint only, NEVER evidence.
- `si_pdfs`: SI PDF path(s). Read with the Read tool (`pages`, max 20 pages per call) or PyMuPDF (`import fitz`) to
  search text; render pages to PNG under `img/` when you need a drawing or the plotted spectrum. RDKit is available
  for formulas and carbon counts. Name-to-structure and structure-to-name tools may help check a name against a
  SMILES.

### The sets
- `A_rejected`: the human said the proposed correction is WRONG (verdict bad). Read the note: it usually says what is
  wrong (e.g. "SI has OMe in name and drawing", "deuterium missing", "multiplet removed", "ketone!!"). Find what the SI
  really shows for that compound. If you can write the correct structure and list from decisive evidence: `repair`
  (or `accept_with_list_fix` if only the proposed list needs exact edits on the proposed structure). Else `drop`.
- `A_unsure`: the human could not decide. `accept` / `accept_with_list_fix` / `repair` / `drop`.
- `B_confirm`: a correction nobody reviewed (mostly isonitrile -> nitrile swaps found by a script reading the
  compound name). Check name + drawing + list (nitrile C ~117-119 ppm, isocyanide C ~155-170 broad/triplet). `accept`
  if the SI confirms the new structure and list; otherwise repair or drop. These are usually quick.
- `D_pilot`: a sample of records the patch list DROPPED (kind "proposed DROP"), `patch_reason` says why. Many drops
  are suspected to be repairable. Decide: `keep_record` (as-mined structure + list are right for one compound),
  `repair` (correct structure and/or list from decisive evidence), or `confirm_drop`. Also fill `drop_cause`
  (one short tag: why it was or should be dropped, e.g. "real ketone line flagged impossible", "list belongs to other
  compound", "no SI data", "polymer/mixture", "unfixable typo") so we can see which drop reasons are worth reopening.
  The as-mined record being right is a fine outcome here.
- `R_reopen` (round 3): every remaining drop of a reason the pilot found mostly wrong (impossible_lines,
  duplicate_record, shared_list_unresolved, isonitrile_*, misfit_two_models, conflicting_corrections,
  unresolved_key, MIDA cages, CHO/COOH, duplist_nosi, attachment_swap_undecided). Same decisions as D_pilot
  (keep_record / repair / confirm_drop, plus drop_cause). What the pilot taught:
  - "Impossible" lines are usually real: C(CN)2 70-90, CF2=C / C-F enol ethers 80-90, C-Br/C-I, enamine and
    aminoazole C3/C4 79-90, allene centre 199-216, ketene C=O, C=S/C=Se thiones/selenoamides 185-206, C=P, triazine
    C-S 186, thiadiazole C5 189, diazaphosphole C 184-188, Te misread for a quaternary C.
  - Shared lists: the compound's own lines (OMe, C-F couplings, C-I/C-Br, tBu, ring CH2, carbon count) or its own
    labelled plot usually show who owns a list; the copy under the sibling is the error. Enantiomer / racemate pairs
    print one list legitimately: if the SAME compound is already kept under its twin record, confirm_drop
    (drop_cause "duplicate of kept twin"), else keep one with the drawn stereo.
  - Mining errors that make a record look dropped: list from the neighbouring compound (repair to the compound whose
    label the list is printed under, or give this compound its own printed list), isonitrile drawn for a nitrile /
    cyanamide / diazo, decimal comma split ("131,20" -> 131.0 + 20.0), lists cut at ", ," or a page break, footnote
    numbers or page-margin numbers read as shifts, MIDA cage garbled (rebuild from name + HRMS).
  - A list off by a constant referencing offset: confirm_drop (do not re-reference). Iron: confirm_drop.

### Decisions (exactly one per card)
- `accept`: new structure AND new list are what the SI shows for one compound.
- `accept_with_list_fix`: as accept, but the list needs exact edits proven by the plotted spectrum or an unambiguous
  second source in the SI. Give `list_edits`.
- `repair`: write the correct record yourself: `smiles` (full structure, with stereo where the SI states it) AND
  `list_final` (the complete 13C list for that compound, as printed, with any proven fixes). Needs decisive evidence
  (drawing + name + HRMS/formula agree, list printed under that compound's label).
- `keep_record` (D_pilot / R_reopen only): the as-mined record is right.
- `drop` / `confirm_drop`: anything else.

### Evidence standard (unchanged)
A non-drop decision needs decisive evidence: compound label + name + drawing agreeing, HRMS/formula, carbon count, C-F
couplings, characteristic lines (C=O, OMe, ester OCH, alkyne, nitrile...). Shift-increment reasoning, regioisomer
guesses and model fit are NOT decisive. `confidence: high` only when decisive; anything medium/low is treated as a
drop. Imprecision is not falsehood: J values, a 0.1 ppm rounding, text-layer glitches that the plot resolves are fine;
wrong compound, wrong structure, wrong list are not.

### Conventions
- Missing AND extra lines cost nothing in training (set loss). Solvent, grease, EtOAc and impurity lines may stay;
  NEVER remove a line for being an impurity; rotamer-doubled lists are fine as printed. An unreported weak carbon
  (C-F ipso, CF3/CF2/perfluoroalkyl, C-I, C-B, quaternary, C=O) is NOT a reason to drop when the constitution is
  confirmed. A missing line justifies a drop only when it shows the list belongs to another compound.
- Lines the patch list removed as "impossible" (e.g. 185-215 ppm, 90-110 ppm) are often real: ketone, hemiacetal /
  hemiketal, thioamide / S-S-N carbon, enol. If the SI structure explains the line, the line stays.
- C-F / C-P carbons: the CENTRE of the multiplet is the value we want (the model predicts the centre, couplings are
  added on top). Merging the printed legs of one J-split carbon to its centre is always a valid list fix when the pair
  is clearly one carbon (J matches). A mined midpoint of a printed range ("146.1-140.8, m") stays; do not remove it.
- SI copy-paste errors (lists swapped between compounds, list under the wrong label) MAY be fixed so each list sits on
  its compound, when decisive. "Potentially swapped" -> drop.
- SI typos: fix only when the plotted spectrum shows the true value. Otherwise drop.
- Drawn keto but measured enol / hemiketal: correct to the measured tautomer. This includes ring-chain tautomers
  (drawn ring hemiaminal/hemiketal/lactol, data show the open form, or the reverse): repair to the measured form when
  the data are decisive (C=O / CHO line present or absent, OH/NH in 1H, same formula).
- Silyl groups: TBS vs TES vs TIPS from name + drawing + carbon lines (TES: CH2 ~4-7, CH3 ~6.7-7; TBS: SiMe2 about
  -4 to -5, C(CH3)3 ~25.7-26, Cq ~18). Negative shifts are real for SiMe groups.
- E/Z or stereo: follow the SI's drawing and stated evidence. If the fix depends on our reinterpretation of the
  authors, drop. Anything that looks like a published structure revision: drop.
- Salts keep their counter-ion in the SMILES. Titanocenes etc. written ionic. Anything with iron: drop.
- Isotope labels (D, 13C) must be in the structure if the compound is labelled; write them in a repair.
- Racemates may be drawn as one enantiomer; mirrored sugars -> the named sugar.
- KNOWN BUG 2: isonitrile -> nitrile swaps can carry WRONG stereo at the carbon bearing the CN (the swap changes CIP
  priorities; also the mined stereo there is often wrong). For every swap card with a stereocentre at the CN carbon
  (or any stereo), compute the CIP labels of the new SMILES with RDKit and compare with the SI name's descriptors and
  the drawing. If they disagree and the SI is clear, `repair` with the corrected stereo; if the SI gives no stereo, the
  record may stay without it at that centre (repair with that centre unspecified).
- KNOWN BUG: an automatic `add_peak` re-extraction row often re-adds a line the as-mined list already has ("corpus
  list omits X" while list_old holds X), doubling a printed-once line. These adds are being retracted patch-list-wide.
  Do not spend time on it: if the doubled line is the only problem, give `list_edits` [{"remove": X}] (one copy) with
  the rest of your decision, and judge the card on its other changes.

### Output (append as you go; never only at the end)
After EACH card append one JSON line to `out_pkg_NNN.jsonl` (append mode, UTF-8, errors="replace"). On start, read
that file if it exists and skip cards already in it. Schema: `verdict_schema.md`, section 4. `smiles` + `list_final`
are required for `repair`. `list_final` may be given for any non-drop decision instead of edits.

### Scope and stop conditions
- Up to 10 readers run in parallel in this folder. Any helper script or temp file you write must carry your package
  number in its name (e.g. `img/helper_pkg_NNN.py`); never reuse or edit another reader's file, never write to another
  package's out file. Every out line must carry your "pkg" field.
- Read-only for everything except your `out_pkg_NNN.jsonl` and `img/`. Do not edit the patch list, site files or
  CSVs.
- One pass, cards in order. At most ~8 minutes per card; if the SI does not settle it, write drop / confirm_drop with
  confidence low and move on. Do not re-check finished cards. No web search, no downloads.
- When every card has a line, stop and reply with at most 5 lines: counts per decision, and any cross-card pattern
  worth attention (e.g. a systematic extraction bug, a drop reason that is mostly wrong).
