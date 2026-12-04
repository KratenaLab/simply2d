"""Rule class "1,3-dicarbonyl tautomers" (SI S1.4, Table S1.4): drawn keto, measured (per the same paper's 1H list) as
the chelated enol. No model; 13C shift windows are not used to decide (alkyl enols put C=O and C-OH both above
188 ppm, so the 13C list misreads them).

The 1H diagnosis is an independent measurement of the same compound in the same paper: curation/h1/build_patches_1h.py
writes enol_cases.csv (drawn 1,3-dicarbonyl whose 1H list carries the chelated enol OH at 14-18 ppm; `kind`
symmetric / unsymmetrical / multiple). Every 13C record with the same (doi, cansmi) gets the 1H decision, with the
enol forms of the 1H build (enol_forms, imported), so 13C and 1H carry identical structures:
  symmetric                 structure_correction to the enol (both enols are one molecule)           enol_redrawn
  unsymmetrical / multiple  structure_correction to the first enol form, and every further form (at most 4) as an
                            ADDED record with the same list (which carbonyl enolises is not known)    enol_form_added

    python enol_tautomers.py <records.csv> <enol_cases.csv> <out_dir>
-> <out_dir>/enol_patch_rows.csv, enol_additions.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h1"))
from build_patches_1h import enol_forms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path, help="13C records: doi, cansmi, shifts, solvent, freq_mhz")
    ap.add_argument("enol_cases", type=Path, help="enol_cases.csv of curation/h1/build_patches_1h.py")
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    cases = pd.read_csv(a.enol_cases).drop_duplicates(["doi", "cansmi"])   # one 1H diagnosis per (paper, structure)
    case = {(r.doi, r.cansmi): r for r in cases.itertuples(index=False)}
    rec = pd.read_csv(a.records, low_memory=False)
    hit = rec[[(d, c) in case for d, c in zip(rec.doi, rec.cansmi)]]
    rows, adds, skipped = [], [], 0
    for r in hit.itertuples(index=False):
        c = case[(r.doi, r.cansmi)]
        forms = enol_forms(r.cansmi)
        if not forms:
            skipped += 1
            continue
        if c.kind == "symmetric" or len(forms) == 1:
            why = (f"symmetric 1,3-diketone drawn keto; the 1H list of the same compound in this paper shows the chelated "
                   f"enol (OH {c.detail} ppm): redrawn as the enol (both enols are the same molecule)")
            prov = "enol_redrawn"
        else:
            why = (f"1,3-dicarbonyl drawn keto; the 1H list of the same compound in this paper shows the chelated enol "
                   f"(OH {c.detail} ppm). Which carbonyl enolizes is not known, so each of the {len(forms)} enol forms "
                   f"carries the list")
            prov = "enol_form_added"
        rows.append(dict(doi=r.doi, cansmi=r.cansmi, action="structure_correction", value=forms[0], provenance=prov,
                         reason=why, verified_by="rule", match_shifts=r.shifts))
        for f in forms[1:]:
            adds.append(dict(doi=r.doi, smiles_raw=f, cansmi=f, solvent=r.solvent, freq_mhz=r.freq_mhz, shifts=r.shifts,
                             provenance=prov, reason=why + f"; added as enol form of {r.cansmi}", verified_by="rule"))
    led = pd.DataFrame(rows).drop_duplicates(["doi", "cansmi", "match_shifts", "action"])
    add = pd.DataFrame(adds).drop_duplicates(["doi", "cansmi"])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    led.to_csv(a.out_dir / "enol_patch_rows.csv", index=False)
    add.to_csv(a.out_dir / "enol_additions.csv", index=False)
    print(f"1H enol diagnoses (doi+structure) {len(cases):,}; 13C records with the same doi+structure {len(hit):,}")
    print(f"structure corrections {len(led):,} [symmetric {int((led.provenance == 'enol_redrawn').sum()):,} | split "
          f"{int((led.provenance == 'enol_form_added').sum()):,}]; added records {len(add):,}; skipped {skipped}")


if __name__ == "__main__":
    main()
