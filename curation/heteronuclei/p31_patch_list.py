"""Turn the reviewed 31P checks (p31_checks.py) into the 31P patch list, and apply it to the combined corpus (Table S2.3).

Same schema as the 13C and 19F patch lists plus `source` (ilm | nmrexp): for an Ilm row `doi` holds Ilm's literature
reference and `ilm_id` its compound id. Every row is pinned to its measurement by `match_shifts`.

  repair_peaks  lost minus sign, only where a replicate sits at the negated value (31P lies on both sides of zero)
  remove_peak   a bare heading digit printed as an extra line
  drop_record   everything else proposed

The hand corrections to Ilm-NMR-P31 (p31_corrections.py) were applied when the corpus was built and are not repeated
here. The SI-read decisions follow in apply_si_reads.py.

usage: python p31_patch_list.py <p31_corpus_checked.csv> <out_dir>
Writes p31_patch_list.csv, p31_records_cleaned.csv and p31_apply_report.txt to out_dir.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

WHY = {
    "window": ("p31_window", "a line lies outside the window of every P type in the drawing (types from the data, "
                             "including sp-carbon, acyl and small-ring P), and no confirmed sign fix explains it"),
    "sign": ("p31_sign_unconfirmed", "a line lies outside every window but its negation lies inside one; with 31P on both "
                                     "sides of zero this is unsure without a replicate, so it is dropped (curation rule)"),
    "replicate differs": ("p31_replicate", "at least 2 other measurements of this molecule agree within 3 ppm and this one "
                                           "is > 10 ppm from them"),
    "shared_list": ("p31_shared_list", "one 31P list is carried by two structures of this paper; ownership not established"),
    "chalcogenide value": ("p31_chalcogenide_value", "a free phosphine recorded at its own P=O/P=S/P=Se shift, which the "
                                                     "corpus holds for that chalcogenide (generalises the oxide check of the "
                                                     "13C curation)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checked", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    C = pd.read_csv(a.checked, low_memory=False, dtype={"ilm_id": str})
    C["checks"] = C["checks"].fillna("")
    C["action"] = C["action"].fillna("")
    C["ref"] = C["ref"].fillna("")          # some Ilm rows carry no literature reference
    rows = []
    for r in C[C.action != ""].itertuples():
        base = dict(source=r.source, doi=r.ref, ilm_id=r.ilm_id if isinstance(r.ilm_id, str) else "", cansmi=r.cansmi,
                    value="", verified_by="expert", match_shifts=str(r.shifts))
        if r.action.startswith("repair"):
            m = re.search(r"replicate sign: (\S+) vs (\S+) \(n=(\d+)\)", r.checks)
            v, med, n = float(m.group(1)), float(m.group(2)), m.group(3)
            rows.append(dict(base, action="repair_peaks", value=f"{-v:g}", provenance="p31_sign",
                             reason=(f"{v:g} ppm while {n} other measurements of this molecule agree at {med:g}: the "
                                     f"minus sign was lost. Model-free.")))
        elif r.action.startswith("remove line"):
            d = re.search(r"bleed: (\d)", r.checks).group(1)
            rows.append(dict(base, action="remove_peak", value=d, provenance="p31_line_removed",
                             reason="bare heading digit(s) printed as extra lines at the end of the list; every trailing one is removed. Model-free."))
        else:
            first = next(k for k in WHY if f"{k}:" in r.checks)
            prov, why = WHY[first]
            rows.append(dict(base, action="drop_record", provenance=prov,
                             reason=f"{why}. Checks: {r.checks[:200]}. Model-free."))
    cols = ["source", "doi", "ilm_id", "cansmi", "action", "value", "provenance", "reason", "verified_by", "match_shifts"]
    led = pd.DataFrame(rows)[cols].drop_duplicates()
    led.to_csv(a.out_dir / "p31_patch_list.csv", index=False)

    # ---- apply: pin = (source, ref, cansmi, shifts); identical twins all get the edit
    key = C.source + "|" + C.ref + "|" + C.cansmi + "|" + C.shifts.astype(str)
    idx = {}
    for i, k in enumerate(key):
        idx.setdefault(k, []).append(i)
    out = C.copy()
    drop = set()
    for l in led.itertuples():
        for i in idx[f"{l.source}|{l.doi}|{l.cansmi}|{l.match_shifts}"]:
            if l.action == "drop_record":
                drop.add(i)
            elif l.action == "repair_peaks":
                out.at[i, "shifts"] = l.value
            elif l.action == "remove_peak":
                ps = [p.strip() for p in str(out.at[i, "shifts"]).split(";") if p.strip()]
                while len(ps) > 1 and re.fullmatch(r"[1-9]", ps[-1]):   # "104.35;1;1": every trailing bled digit
                    ps.pop()
                out.at[i, "shifts"] = ";".join(ps)
    out = out.drop(index=sorted(drop)).drop(columns=["checks", "action"])
    out = out[out.shifts.astype(str).str.strip() != ""]
    out.to_csv(a.out_dir / "p31_records_cleaned.csv", index=False)
    rep = [f"31P patch list: {len(led):,} rows", led.groupby(["action", "provenance"]).size().to_string(), "",
           f"measurements: {len(C):,} -> {len(out):,} (dropped {len(drop):,} incl. identical twins)",
           f"by source: {out.source.value_counts().to_dict()}",
           f"in the nmrshiftdb2 hold-out (exclude from training): {int(out.nmrshiftdb2_holdout.sum()):,}"]
    (a.out_dir / "p31_apply_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
