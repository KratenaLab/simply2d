"""Model-free outlier checks for the NMRexp 11B and 29Si records, the patch list, and its application (SI S2.5, Table S2.4).

Small corpora, no assignment step, no second source, so only checks that stand on their own:

  range      outside the physical range of the nucleus (11B -130..+110, 29Si -400..+200): a parse artefact
  window     the central atom typed from the drawing (coordination incl. H, charge, heteroatom neighbours, aryl count,
             small ring); each type's window learned from single-environment, single-line records (p1..p99 +- 10 ppm;
             fewer than 20 records: not judged)
  replicate  >= 2 other measurements of the molecule agree within 2 ppm and this one is > 8 ppm away; 'sign' if
             -value matches them
  conflict   measurements of one molecule spread by more than 8 ppm and no record has >= 2 others within 2 ppm:
             nothing says which is right, so all its records are dropped
  bleed      a bare digit 1..9 printed as an extra line at the end

Both nuclei sit on both sides of zero, so a sign is repaired only where a replicate sits at the negated value; every
other flagged record is unsure and dropped. The SI-read decisions and the MIDA normalisation follow in
apply_si_reads.py.

usage: python b11_si29_checks.py --b11 b11_records.csv --si29 si29_records.csv --out_dir <dir>
Writes per nucleus <n>_checked.csv, <n>_patch_list.csv, <n>_records_cleaned.csv, <n>_report.txt to out_dir.
"""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
RANGES = {"b11": ("B", (-130, 110)), "si29": ("Si", (-400, 200))}


def a_type(a):
    nb = Counter(x.GetSymbol() for x in a.GetNeighbors())
    het = "".join(f"{e}{nb[e]}" for e in sorted(nb) if e not in ("C", "H"))
    ar = sum(1 for x in a.GetNeighbors() if x.GetIsAromatic())
    ch = a.GetFormalCharge()
    ri = a.GetOwningMol().GetRingInfo()
    ring = min((len(r) for r in ri.AtomRings() if a.GetIdx() in r), default=0)
    return (f"{a.GetSymbol()}{a.GetDegree() + a.GetTotalNumHs()}{'+' if ch > 0 else '-' if ch < 0 else ''}"
            f"{'/' + het if het else ''}{f'/ar{ar}' if ar else ''}{f'/r{ring}' if 0 < ring <= 5 else ''}")


def lines(s):
    v = sorted(float(x) for x in str(s).split(";") if x.strip())
    out = []
    for x in v:
        if out and x - out[-1][-1] <= 0.3:
            out[-1].append(x)
        else:
            out.append([x])
    return [float(np.mean(g)) for g in out]


def run(name, el, src, rng, out_dir):
    d = pd.read_csv(src, low_memory=False)
    types = {}
    for c in d.cansmi.dropna().unique():
        m = Chem.MolFromSmiles(c)
        if m is not None:
            rk = Chem.CanonicalRankAtoms(m, breakTies=False)
            types[c] = {rk[a.GetIdx()]: a_type(a) for a in m.GetAtoms() if a.GetSymbol() == el}
    d["types"] = d.cansmi.map(lambda c: sorted(set(types[c].values())) if c in types else None)
    d["merged"] = d.shifts.map(lines)
    single = d[(d.n_envs == 1) & (d.merged.map(len) == 1) & d.types.notna()]
    by = defaultdict(list)
    for t, m in zip(single.types, single.merged):
        if rng[0] <= m[0] <= rng[1]:
            by[t[0]].append(m[0])
    win = {t: (np.percentile(v, 1) - 10, np.percentile(v, 99) + 10) for t, v in by.items() if len(v) >= 20}
    inw = lambda x, ts: any(win.get(t, (-np.inf, np.inf))[0] <= x <= win.get(t, (-np.inf, np.inf))[1] for t in ts)
    flags = defaultdict(list)
    for r in d.itertuples():
        if r.types is None:
            flags[r.Index].append("unparseable structure")
            continue
        bad = [x for x in r.merged if not rng[0] <= x <= rng[1]]
        if bad:
            flags[r.Index].append("range: " + ";".join(f"{x:g}" for x in bad))
        out = [x for x in r.merged if rng[0] <= x <= rng[1] and not inw(x, r.types)]
        if out:
            flags[r.Index].append(("sign: " if all(inw(-x, r.types) for x in out) else "window: ")
                                  + ";".join(f"{x:g}" for x in out))
        if len(r.merged) > r.n_envs:
            last = str(r.shifts).split(";")[-1].strip()
            if re.fullmatch(r"[1-9]", last):
                flags[r.Index].append(f"bleed: {last}")
    s1 = d[(d.n_envs == 1) & (d.merged.map(len) == 1)].assign(v=lambda x: x.merged.map(lambda m: m[0]))
    for smi, g in s1.groupby("cansmi"):
        if len(g) < 3:
            continue
        for r in g.itertuples():
            o = g.drop(index=r.Index).v
            if o.max() - o.min() <= 2.0 and abs(r.v - o.median()) > 8:
                tag = "sign" if abs(-r.v - o.median()) <= 2.0 else "differs"
                flags[r.Index].append(f"replicate {tag}: {r.v:g} vs {o.median():g} (n={len(o)})")
    # replicate conflict without a consensus (typically a pair): measurements of one molecule spread by more than
    # 8 ppm and no record has >= 2 others agreeing within 2 ppm -> nothing says which is right; drop all
    for smi, g in s1.groupby("cansmi"):
        if len(g) < 2 or g.v.max() - g.v.min() <= 8:
            continue
        if any((abs(g.v.drop(index=i) - v) <= 2.0).sum() >= 2 for i, v in g.v.items()):
            continue
        for r in g.itertuples():
            flags[r.Index].append(f"replicate conflict: {r.v:g} vs {';'.join(f'{x:g}' for x in g.drop(index=r.Index).v)} (no consensus)")
    d["checks"] = d.index.map(lambda i: " | ".join(flags.get(i, [])))

    def action(s):
        if not s:
            return ""
        if "replicate sign" in s and "range:" not in s:
            return "repair_sign"
        if s.startswith("bleed") and "|" not in s:
            return "remove_bleed"
        return "drop"
    d["action"] = d.checks.map(action)
    d.drop(columns=["merged"]).to_csv(out_dir / f"{name}_checked.csv", index=False)

    led = []
    for r in d[d.action != ""].itertuples():
        base = dict(doi=r.doi, cansmi=r.cansmi, value="", verified_by="expert",
                    match_shifts=str(r.shifts))
        if r.action == "repair_sign":
            m = re.search(r"replicate sign: (\S+) vs (\S+) \(n=(\d+)\)", r.checks)
            led.append(dict(base, action="repair_peaks", value=f"{-float(m.group(1)):g}", provenance=f"{name}_sign",
                            reason=f"{m.group(1)} ppm while {m.group(3)} other measurements agree at {m.group(2)}: lost "
                                   f"minus sign. Model-free."))
        elif r.action == "remove_bleed":
            led.append(dict(base, action="remove_peak", value=re.search(r"bleed: (\d)", r.checks).group(1),
                            provenance=f"{name}_line_removed", reason="a bare heading digit printed as an extra line. Model-free."))
        else:
            kind = r.checks.split(":")[0].split(" |")[0]
            led.append(dict(base, action="drop_record", provenance=f"{name}_{kind.replace(' ', '_')}",
                            reason=f"{r.checks[:220]}. Unsure records are dropped (curation rule). Model-free."))
    L = pd.DataFrame(led, columns=["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by",
                                   "match_shifts"]).drop_duplicates()
    L.to_csv(out_dir / f"{name}_patch_list.csv", index=False)

    key = d.doi + "|" + d.cansmi.fillna("") + "|" + d.shifts.astype(str)
    idx = defaultdict(list)
    for i, k in zip(d.index, key):
        idx[k].append(i)
    out = d.drop(columns=["merged", "checks", "action", "types"]).copy()
    drop = set()
    for l in L.itertuples():
        for i in idx[f"{l.doi}|{l.cansmi}|{l.match_shifts}"]:
            if l.action == "drop_record":
                drop.add(i)
            elif l.action == "repair_peaks":
                out.at[i, "shifts"] = l.value
            else:
                ps = str(out.at[i, "shifts"]).split(";")
                while len(ps) > 1 and re.fullmatch(r"[1-9]", ps[-1].strip()):
                    ps.pop()
                out.at[i, "shifts"] = ";".join(ps)
    out = out.drop(index=sorted(drop))
    out.to_csv(out_dir / f"{name}_records_cleaned.csv", index=False)
    kinds = Counter(f.split(":")[0] for s in d.checks for f in s.split(" | ") if f)
    rep = [f"{name}: {len(d):,} records -> {len(out):,} (patch list {len(L):,} rows)",
           "flags: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()),
           L.groupby(["action", "provenance"]).size().to_string() if len(L) else "(no edits)", "",
           "windows: " + "; ".join(f"{t} {lo:.0f}..{hi:.0f}" for t, (lo, hi) in sorted(win.items()))]
    (out_dir / f"{name}_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep[:3]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b11", type=Path, required=True, help="NMRexp 11B records (extract_het.py)")
    ap.add_argument("--si29", type=Path, required=True, help="NMRexp 29Si records (extract_het.py)")
    ap.add_argument("--out_dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for n, src in (("b11", a.b11), ("si29", a.si29)):
        el, rng = RANGES[n]
        run(n, el, src, rng, a.out_dir)


if __name__ == "__main__":
    main()
