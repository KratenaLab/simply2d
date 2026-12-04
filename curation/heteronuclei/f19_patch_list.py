"""Turn the reviewed model-free 19F flags (f19_checks.py) into the 19F patch list, and apply it (SI S2.3, Table S2.2).

Patch-list schema = the 13C one (doi, cansmi, action, value, provenance, reason, verified_by, match_shifts); every
row is pinned to its record by the record's own shifts string, because one (doi, cansmi) key can hold several records.

  repair_peaks  paper-wide reference/sign convention: every line of the record transformed (x - 164.9 for C6F6 as 0,
                x - 76.55 TFA, x - 63.72 PhCF3, -x for an inverted sign convention)
  repair_peaks  lost minus sign: only the positive out-of-window lines negated
  remove_peak   a heading digit, or the CFCl3 0.0 / internal-standard line
  drop_record   everything else the review proposed dropping

A repair is kept only if it stands on a measured value and passes verification: every repaired line inside the frozen
windows of the reviewed pass (f19_windows.json) and, for single-line records, in agreement with other papers'
replicates (raw corpus). Bare-integer lists are never transformed. A repair that fails becomes a drop (unsure records
are removed). The build is deterministic: two runs give a byte-identical patch list.

usage: python f19_patch_list.py <f19_records.csv> <f19_flags.csv> <f19_windows.json> <out_dir>
Writes f19_patch_list.csv, f19_records_cleaned.csv and f19_apply_report.txt to out_dir.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from f19_checks import environments

OFF = {"ref C6F6 as 0": -164.9, "ref TFA as 0": -76.55, "ref PhCF3 as 0": -63.72, "sign convention flipped": None}
STANDARDS = {"C6F6": -164.9, "PhCF3": -63.72, "TFA": -76.55, "C6H5F": -113.15}


def pairs(s):
    return [tuple(float(v) for v in p.split(":")) for p in str(s).split(";") if ":" in p]


def fmt(ps):
    return ";".join(f"{a:g}:{b:g}" for a, b in ps)


def mid(p):
    return (p[0] + p[1]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("flags", type=Path)
    ap.add_argument("windows", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(args.records, low_memory=False)
    F = pd.read_csv(args.flags)
    F = F[F.action != "none (info only)"]
    rows = []
    for r in F.itertuples():
        R = rec.iloc[int(r.rid)]
        assert R.doi == r.doi and R.cansmi == r.cansmi and R.shifts == r.shifts, r.rid
        ps = pairs(R.shifts)
        base = dict(doi=R.doi, cansmi=R.cansmi, value="", verified_by="expert", match_shifts=R.shifts)
        a = r.action
        if a.startswith("repair: paper-wide"):
            name = re.search(r"reference: ([^|]+)", r.flags).group(1).strip()
            off = OFF[name]
            new = [((-x) if off is None else x + off, (-y) if off is None else y + off) for x, y in ps]
            new = [tuple(sorted(p)) for p in new]
            rows.append(dict(base, action="repair_peaks", value=fmt(new), provenance="f19_reference",
                             reason=(f"the paper reports 19F shifts on a different scale ({name}); most of its records "
                                     f"fall outside every window of the F types drawn and land inside them after one "
                                     f"constant transform, the one closest to the types' medians. Model-free.")))
        elif a.startswith("repair: lost minus"):
            bad = [float(v) for v in re.search(r"(?<!replicate )sign: ([-0-9.;]+)", r.flags).group(1).split(";")]
            new = [((-x, -y) if any(abs(mid((x, y)) - b) < 1e-6 for b in bad) else (x, y)) for x, y in ps]
            new = [tuple(sorted(p)) for p in new]
            rows.append(dict(base, action="repair_peaks", value=fmt(new), provenance="f19_sign",
                             reason=(f"line(s) {';'.join(f'{b:g}' for b in bad)} are positive, outside every window of "
                                     f"the F types drawn, and their negation falls inside one: a lost minus sign. "
                                     f"Model-free.")))
        elif a.startswith("remove line"):
            gone = []
            m = re.search(r"bleed: (\d)", r.flags)
            if m:
                gone += [p for p in ps if p == (float(m.group(1)), float(m.group(1)))][-1:]
            if "CFCl3 0.0" in r.flags:
                gone += [p for p in ps if abs(mid(p)) <= 0.2]
            for k, v in STANDARDS.items():
                if re.search(rf"standard line: [^|]*\b{re.escape(k)}\b", r.flags):
                    gone += [p for p in ps if abs(mid(p) - v) <= 0.6]
            for p in dict.fromkeys(gone):
                rows.append(dict(base, action="remove_peak", value=f"{mid(p):g}", provenance="f19_line_removed",
                                 reason=("a bare heading digit at the end of the list (the next compound's locant)"
                                         if m and p[0] == float(m.group(1)) else
                                         "the reference/internal-standard line mined as a peak") + ". Model-free."))
        else:
            why = {"drop: line outside every drawn F type": ("f19_window", "a line lies outside the window of every F type the drawing contains, and no single sign or reference fix explains it: wrong structure or a foreign line"),
                   "drop: perfluoroalkyl chain drawn as CF3": ("f19_perfluoro", "the list carries a perfluoroalkyl chain (CF3 near -81/-85 plus CF2 lines at -105..-130) while the drawing has only a CF3: the chain was truncated in the drawing"),
                   "drop: one list on two structures": ("f19_shared_list", "one list of >= 3 distinct lines is carried by two structures of this paper; ownership is not established"),
                   "drop: replicates in other papers disagree": ("f19_replicate", "independent records of this molecule in other papers agree within 1 ppm and this record is > 5 ppm from them"),
                   "drop: structure unparseable": ("f19_unparseable", "the mined SMILES does not parse")}[a]
            rows.append(dict(base, action="drop_record", provenance=why[0],
                             reason=why[1] + f". Flags: {r.flags[:200]}. Model-free."))
    led = pd.DataFrame(rows)[["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by", "match_shifts"]]

    # ---- a repair must stand on a measured value and pass verification. A list of bare integers (e.g. a heading
    # digit "1" mined as every line of a paper) is never transformed: the PhCF3 offset would turn it into a plausible
    # -62.72 made from nothing. Verification uses the frozen windows of the reviewed pass and the raw-corpus
    # replicates, so that the build does not depend on its own output.
    WIN = json.loads(args.windows.read_text())
    inw = lambda x, ts: any(WIN.get(t, [-np.inf, np.inf])[0] <= x <= WIN.get(t, [-np.inf, np.inf])[1] for t in ts)
    # replicate consensus from the RAW corpus: single-environment, single-line records
    one = rec[rec.shifts.map(lambda s: len(pairs(s)) == 1)]
    cons = {}
    for smi, g in one.groupby("cansmi"):
        per = g.groupby("doi").shifts.first().map(lambda s: mid(pairs(s)[0]))
        cons[smi] = per
    def fails(row):
        if row.action != "repair_peaks":
            return False
        e = environments(row.cansmi)
        ts = set(e.values()) if e else set()
        ps = [mid(p) for p in pairs(row.value)]
        if not all(inw(x, ts) for x in ps):
            return True
        o = cons.get(row.cansmi)
        if o is not None and len(ps) == 1:
            o = o.drop(index=row.doi, errors="ignore")
            if len(o) >= 2 and o.max() - o.min() <= 1.0 and abs(ps[0] - o.median()) > 5:
                return True
        return False
    failed_mask = led.apply(fails, axis=1)
    bare = led.match_shifts.map(lambda s: all(re.fullmatch(r"-?\d+", v) for p in s.split(";") for v in p.split(":")))
    bad = (led.action == "repair_peaks") & (bare | failed_mask)
    led.loc[bad, "reason"] = ("a " + led.loc[bad, "provenance"].str.replace("f19_", "") + " repair was attempted but "
                              + np.where(bare[bad], "the record's lines are bare integers, not measured shifts",
                                         "the repaired value falls outside the reviewed windows or disagrees with other papers' replicates")
                              + "; dropped as unsure (curation rule). Original evidence: " + led.loc[bad, "reason"])
    led.loc[bad, ["action", "value"]] = ["drop_record", ""]
    led.loc[bad, "provenance"] = led.loc[bad, "provenance"] + "_failed"
    led = led.drop_duplicates()
    led.to_csv(args.out_dir / "f19_patch_list.csv", index=False)

    # ---- apply: every row is pinned to exactly one record by (doi, cansmi, shifts)
    key = rec.doi + "|" + rec.cansmi + "|" + rec.shifts
    idx = {}
    for i, k in enumerate(key):          # byte-identical twins: one measurement mined twice, edit them all
        idx.setdefault(k, []).append(i)
    out = rec.copy()
    drop = set()
    for l in led.itertuples():
        for i in idx[l.doi + "|" + l.cansmi + "|" + l.match_shifts]:
            if l.action == "drop_record":
                drop.add(i)
            elif l.action == "repair_peaks":
                out.at[i, "shifts"] = l.value
            elif l.action == "remove_peak":
                ps = pairs(out.at[i, "shifts"])
                keep = [j for j, p in enumerate(ps) if abs(mid(p) - float(l.value)) > 1e-6]
                fc = str(out.at[i, "f_counts"]).split(";") if isinstance(out.at[i, "f_counts"], str) else None
                out.at[i, "shifts"] = fmt([ps[j] for j in keep])
                if fc and len(fc) == len(ps):
                    out.at[i, "f_counts"] = ";".join(fc[j] for j in keep)
    out["n_peaks"] = out.shifts.map(lambda s: len(pairs(s)))
    out = out.drop(index=sorted(drop))
    emptied = int((out.n_peaks == 0).sum())   # the only line was a heading digit or the reference line
    out = out[out.n_peaks > 0]
    out.to_csv(args.out_dir / "f19_records_cleaned.csv", index=False)
    rep = [f"19F patch list: {len(led):,} rows over {led.doi.nunique():,} papers",
           led.groupby(["action", "provenance"]).size().to_string(), "",
           f"records: {len(rec):,} -> {len(out):,}  (dropped {len(drop):,} incl. identical twins; "
           f"{emptied:,} more had no line left after the removal)"]
    (args.out_dir / "f19_apply_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
