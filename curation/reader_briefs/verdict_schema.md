# Reader verdict schema (SI S1.8.2)

Every reader wrote exclusively its own verdict file; the files were merged by script into patch-list rows. Only
`confidence: high` decisions were applied; medium and low were turned into drops (S1.8.3).

## 1. General SI read (`reader_tools/kit.py row`, one CSV per package)

Columns, appended one row per call:

| column | content |
|---|---|
| idx | the record's index in the package (`kit.py show`) |
| doi, cansmi | the record as mined (patch-list key) |
| label, si_page, si_name | compound label, SI page and compound name the reader located |
| action | `keep` \| `structure_correction` \| `replace_list` \| `remove_peaks` \| `add_peaks` \| `drop` |
| value | the corrected SMILES (canonicalised by RDKit; an invalid SMILES is refused) or the lines (`a;b;c`) |
| formula_drawn, formula_new | molecular formulas of the mined and the new structure (written by the tool) |
| hrms_formula | the HRMS "calcd for" formula of that compound's block |
| evidence | one sentence with the deciding words/values, page and label; tags such as `REVISION SUSPECT:`, `SUPERSEDES:`, `CAGE OK:`, `DETECTOR TRUE:`, `SB REAL-MOTIF:`, `XFIT TRUE:`, `PI SKELETON:` where the package prompt asks for them |
| confidence | `high` \| `medium` \| `low` |

A record may carry two rows (structure_correction plus a list action). A row whose evidence starts with
`SUPERSEDES:` replaces the reader's earlier row for that idx.

## 2. Isocyanide / nitrile and attachment-swap packets (one CSV per packet)

`verdicts/<packet>.csv` with header `rid,verdict,source,evidence` (isocyanide/nitrile) or
`rid,verdict,source,evidence,fix_smiles` (attachment swaps); `source` = `reader`; `evidence` = the deciding words
copied from the excerpt, at most ~150 characters.

| brief | verdicts |
|---|---|
| isocyanide or nitrile | `nitrile` \| `isocyanide` \| `mixed` \| `other` \| `wrong_compound` \| `unclear` |
| second pass | `verdicts/pass2_<packet>.csv`: `rid,check,evidence`, check = `ok` \| `wrong_compound` |
| attachment swaps | `drawn` \| `isomer` \| `mixed` \| `other` \| `wrong_compound` \| `unclear`; `fix_smiles` for other/mixed when sure |

Name settlements by script carry `source` = `auto_name`; lead-review rows (`verdicts/manual_*.csv`) may carry
verdict `fix` with a hand-written `fix_smiles`. Precedence in the merge: lead review > second pass > reader > name >
spectra.

## 3. Unsure review cards (one JSON line per card)

```
{"pkg": "pkg_XX", "batch": "b22", "n": 21106, "card_id": "...",
 "decision": "accept|accept_with_list_fix|repair|drop|confirm_drop|keep_record",
 "confidence": "high|medium|low", "smiles": null,
 "list_edits": [{"from": 18.4, "to": 128.4}] or [{"merge": [x, y], "to": z}] or [],
 "evidence_type": ["label+name+drawing", "HRMS", "plot", "carbon count", "C-F coupling", "characteristic line", ...],
 "evidence": "<= 400 chars, with SI page numbers and compound labels",
 "answer_to_reviewer": "<= 200 chars, plain answer to the reviewer_note"}
```

## 4. Open cards after the human review (one JSON line per card)

```
{"pkg": "pkg_NNN", "set": "A_rejected", "batch": "b22", "n": 21106, "card_id": "...",
 "decision": "accept|accept_with_list_fix|repair|keep_record|drop|confirm_drop", "confidence": "high|medium|low",
 "smiles": null, "list_final": null,
 "list_edits": [{"from": 18.4, "to": 128.4}] or [{"merge": [x, y], "to": z}] or [{"remove": x}] or [],
 "drop_cause": null, "evidence_type": ["label+name+drawing", "HRMS", "plot", "carbon count", ...],
 "evidence": "<= 400 chars, with SI page numbers and compound labels",
 "answer_to_reviewer": "<= 200 chars, plain answer to the reviewer_note (empty if no note)"}
```
`smiles` + `list_final` are required for `repair`.
