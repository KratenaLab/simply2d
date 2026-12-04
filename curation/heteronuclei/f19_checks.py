"""Model-free checks on the NMRexp 19F records (SI S2.2, S2.3, Table S2.2). Nothing here consults a model.

Every F atom is typed from the drawing (CF3 on aryl/alkyl/O/S/N/C=O, CF2, CHF, aryl-F, heteroaryl-F by ring N, vinyl-F,
acyl-F, SO2F, SF5, N-F, B-F, P-F, Si-F, ...). The shift window of each type is taken from the corpus itself: records
with one F environment and one line, whose assignment is therefore unambiguous (p0.5..p99.5 of the type, widened by
10 ppm). A data-derived window cannot miss a type the data contains.

Checks per record:
  window       a line outside the union of the windows of the F types drawn
  sign         ... while its negation falls inside them (a lost minus sign)
  reference    per paper: one constant offset (C6F6 -164.9, TFA -76.55, PhCF3 -63.72, or a paper-wide sign flip) moves
               at least 90 % of its out-of-window records into window
  replicate    single-environment records: other papers' records of the same molecule agree (spread <= 1 ppm,
               >= 2 papers) and this one is > 5 ppm away; tagged 'sign' if -value matches them
  count        distinct lines (merged within 0.5 ppm) vs F environments
  standard     an extra line at a common internal standard, or the CFCl3 0.0 line
  perfluoro    a perfluoroalkyl chain (CF3 near -81/-85 plus CF2 lines at -105..-130) on a drawing with only a CF3
  shared_list  one list of >= 3 distinct lines on two structures of one paper
  bleed        last line a bare positive integer 1..9 (the next heading's locant)

The reviewed pass also writes the type windows to f19_windows.json; they stay frozen there and f19_patch_list.py
verifies every repair against them. --recheck runs the checks on a cleaned file (outputs get the suffix _recheck, the
windows are not rewritten).

usage: python f19_checks.py <f19_records.csv> <out_dir> [--recheck]
Writes f19_flags.csv (one row per flagged record), f19_report.txt and f19_windows.json to out_dir.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
MERGE = 0.5          # ppm: lines closer than this are one environment's multiplet
MARGIN = 10.0        # ppm added to each side of a type's data window
STANDARDS = {"C6F6": -164.9, "PhCF3": -63.72, "TFA": -76.55, "C6H5F": -113.15, "CFCl3": 0.0}
CAN_BE_POSITIVE = {"acylF", "SO2F", "SF5", "N-F", "S-F", "P-F", "B-F", "I-F", "O-F", "Se-F", "Xe-F", "M-F", "F-"}
OFFSETS = {"ref C6F6 as 0": -164.9, "ref TFA as 0": -76.55, "ref PhCF3 as 0": -63.72}


def f_type(atom):
    nb = atom.GetNeighbors()
    if not nb:
        return "F-"
    x = nb[0]
    s = x.GetSymbol()
    if s != "C":
        if s == "S":
            nf = sum(1 for a in x.GetNeighbors() if a.GetSymbol() == "F")
            if nf >= 5:
                return "SF5"
            if any(b.GetBondType() == Chem.BondType.DOUBLE for b in x.GetBonds()):
                return "SO2F"
            return "S-F"
        return {"N": "N-F", "B": "B-F", "P": "P-F", "Si": "Si-F", "O": "O-F", "I": "I-F",
                "Se": "Se-F", "Xe": "Xe-F"}.get(s, "M-F")
    nf = sum(1 for a in x.GetNeighbors() if a.GetSymbol() == "F")
    if x.GetIsAromatic():
        # F on a carbon flanked by ring N sits far downfield of ordinary aryl F (2-fluoropyridine ~ -68,
        # fluoropyrimidine ~ -50, fluorotriazine ~ -40): own windows by flanking N, ring N and ring size
        nN = sum(1 for a in x.GetNeighbors() if a.GetSymbol() == "N" and a.GetIsAromatic())
        if nN:
            ring_n = 0
            ri = atom.GetOwningMol().GetRingInfo()
            for ring in ri.AtomRings():
                if x.GetIdx() in ring:
                    ring_n = max(ring_n, sum(1 for i in ring if atom.GetOwningMol().GetAtomWithIdx(i).GetSymbol() == "N"))
            return f"hetArF-{nN}N-ring{ring_n}N-{len(ri.AtomRings()) and min(len(r) for r in ri.AtomRings() if x.GetIdx() in r)}"
        return "ArF"
    if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(x).GetSymbol() == "O" for b in x.GetBonds()):
        return "acylF"
    if x.GetHybridization() == Chem.HybridizationType.SP2:
        return "vinylF" if nf == 1 else "vinylCF2"
    if x.GetHybridization() == Chem.HybridizationType.SP:
        return "alkynylF"
    others = [a for a in x.GetNeighbors() if a.GetSymbol() != "F"]
    if nf == 3:
        o = others[0] if others else None
        if o is None:
            return "CF3-?"
        if o.GetSymbol() in ("O", "S", "N", "Se", "Si", "B", "P", "I"):
            return f"{o.GetSymbol()}CF3"
        if o.GetIsAromatic():
            return "ArCF3"
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(o).GetSymbol() == "O" for b in o.GetBonds()):
            return "COCF3"
        return "alkylCF3"
    if nf == 2:
        nh = x.GetTotalNumHs()
        het = any(a.GetSymbol() in ("O", "S", "N") for a in others)
        return ("CF2H" if nh else "CF2") + ("-X" if het else "")
    if nf == 1:
        return "CH2F" if x.GetTotalNumHs() == 2 else "CHF" if x.GetTotalNumHs() == 1 else "CF(tert)"
    return "C-F?"


def environments(smi):
    """{F-type of each symmetry class of F}; None if unparseable."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    rank = Chem.CanonicalRankAtoms(m, breakTies=False)
    envs = {}
    for a in m.GetAtoms():
        if a.GetSymbol() == "F":
            envs[rank[a.GetIdx()]] = f_type(a)
    return envs


def lines(s):
    v = sorted((float(a) + float(b)) / 2 for a, b in (p.split(":") for p in str(s).split(";") if ":" in p))
    out = []
    for x in v:
        if out and x - out[-1][-1] <= MERGE:
            out[-1].append(x)
        else:
            out.append([x])
    return [float(np.mean(g)) for g in out], v


def action(s):
    """One proposed action per flagged record; a repair wins over a drop where both apply."""
    if "reference:" in s:
        return "repair: paper-wide reference/sign convention"
    if "perfluoro chain" in s:
        return "drop: perfluoroalkyl chain drawn as CF3"
    if "window:" in s:
        return "drop: line outside every drawn F type"
    if "replicate differs" in s:
        return "drop: replicates in other papers disagree"
    if "shared_list" in s:
        return "drop: one list on two structures"
    if s.startswith("sign") or " sign:" in s or "replicate sign" in s:
        return "repair: lost minus sign"
    if "bleed:" in s or "standard line" in s:
        return "remove line: heading digit / reference line"
    if "unparseable" in s:
        return "drop: structure unparseable"
    return "none (info only)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--recheck", action="store_true", help="checks on a cleaned file; windows are not rewritten")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.records, low_memory=False)
    d["rid"] = np.arange(len(d))
    envs = d.cansmi.map(environments)
    d["types"] = envs.map(lambda e: sorted(set(e.values())) if e else None)
    d["n_env"] = envs.map(lambda e: len(e) if e else 0)
    L = d.shifts.map(lines)
    d["merged"] = L.map(lambda x: x[0])
    d["raw"] = L.map(lambda x: x[1])

    # ---- data-derived windows per F type: single environment, single line
    single = d[(d.n_env == 1) & (d.merged.map(len) == 1) & d.types.notna()]
    by = defaultdict(list)
    for t, m in zip(single.types, single.merged):
        by[t[0]].append(m[0])
    win, med = {}, {}
    for t, v in by.items():
        v = np.array(v)
        if t not in CAN_BE_POSITIVE:
            # carbon-bound F is negative on the CFCl3 scale; positive copies of these types are the sign errors
            # looked for here, and learning the window from them would hide them
            v = v[v < 0]
        if len(v):
            med[t] = float(np.median(v))
        if len(v) >= 20:
            win[t] = (np.percentile(v, 0.5) - MARGIN, np.percentile(v, 99.5) + MARGIN, len(v))
        else:   # too few to learn a window: do not judge this type
            win[t] = (-np.inf, np.inf, len(v))

    if not a.recheck:   # the reviewed pass: freeze its windows for verifying repairs
        (a.out_dir / "f19_windows.json").write_text(json.dumps({t: [lo, hi] for t, (lo, hi, n) in win.items()
                                                           if np.isfinite(lo)}, indent=0), encoding="utf-8")

    def inwin(x, types):
        return any(win.get(t, (-np.inf, np.inf))[0] <= x <= win.get(t, (np.inf, np.inf))[1] for t in types)

    flags = defaultdict(list)
    for r in d.itertuples():
        if not r.types:
            flags[r.rid].append("unparseable_structure")
            continue
        # the CFCl3 reference line itself, mined as a peak
        ref0 = [x for x in r.merged if abs(x) <= 0.2 and not inwin(x, r.types)]
        if ref0:
            flags[r.rid].append("standard line: CFCl3 0.0")
        out = [x for x in r.merged if not inwin(x, r.types) and x not in ref0]
        if out:
            if all(inwin(-x, r.types) for x in out) and all(x > 0 for x in out):
                flags[r.rid].append(f"sign: {';'.join(f'{x:g}' for x in out)}")
            else:
                flags[r.rid].append(f"window: {';'.join(f'{x:g}' for x in out)}")
        n = len(r.merged)
        # a CnF2n+1 chain drawn as CF3: CF3 near -81 (C3F7+) or -85 (C2F5) plus CF2 lines at -105..-130 that
        # nothing drawn can own
        cf3 = [t for t in r.types if t.endswith("CF3")]
        perfluoro = (cf3 and not any(t.startswith("CF2") for t in r.types)
                     and any(-130 <= x <= -105 and not inwin(x, r.types) for x in r.merged)
                     and any(-87 <= x <= -78 for x in r.merged))
        if perfluoro:
            flags[r.rid].append("perfluoro chain drawn as CF3: " + ";".join(f"{x:g}" for x in r.merged))
        if n > r.n_env and not perfluoro:
            std = [k for k, s in STANDARDS.items() if any(abs(x - s) <= 0.6 for x in r.merged)
                   and not inwin(s, r.types)]
            if std:
                flags[r.rid].append(f"standard line: {','.join(std)}")
            else:
                flags[r.rid].append(f"info count: {n} lines > {r.n_env} env")
        elif n < r.n_env:
            flags[r.rid].append(f"info count: {n} lines < {r.n_env} env")
        toks = str(r.shifts).split(";")
        last = toks[-1].split(":")[0] if toks else ""
        if last.isdigit() and 1 <= int(last) <= 9:
            flags[r.rid].append(f"bleed: {last}")

    # ---- per paper reference offset / paper-wide sign convention
    d["n_out"] = d.rid.map(lambda i: any(f.startswith(("window", "sign")) for f in flags.get(i, [])))
    ref = []
    for doi, g in d[d.types.notna()].groupby("doi"):
        bad = g[g.n_out]
        if len(g) < 3 or len(bad) / len(g) < 0.5:
            continue
        cands = dict(OFFSETS, **{"sign convention flipped": None})
        best = None
        for name, off in cands.items():
            tx = [[(-x if off is None else x + off) for x in m] for m in bad.merged]
            frac = np.mean([all(inwin(x, t) for x in m) for m, t in zip(tx, bad.types)])
            # several transforms can land in window (+83 -> -83 by sign, -81.9 by C6F6); the one that lands closest
            # to the types' medians wins
            dist = np.mean([min(abs(x - med.get(tt, x)) for tt in t) for m, t in zip(tx, bad.types) for x in m])
            if frac >= 0.9 and (best is None or dist < best[1]):
                best = (name, dist)
        if best is not None:
            ref.append((doi, best[0], len(g), len(bad)))
            for i in bad.rid:
                flags[i].append(f"reference: {best[0]}")

    # ---- replicates (single-environment records)
    s1 = d[(d.n_env == 1) & (d.merged.map(len) == 1)].copy()
    s1["v"] = s1.merged.map(lambda m: m[0])
    for smi, g in s1.groupby("cansmi"):
        if g.doi.nunique() < 3:
            continue
        for r in g.itertuples():
            o = g[g.doi != r.doi].groupby("doi").v.median()
            if len(o) < 2 or o.max() - o.min() > 1.0:
                continue
            med = o.median()
            if abs(r.v - med) > 5:
                tag = "sign" if abs(-r.v - med) <= 1.0 else "differs"
                flags[r.rid].append(f"replicate {tag}: {r.v:g} vs {med:g} ({len(o)} papers)")

    # ---- one list on two structures of one paper
    multi = d[d.merged.map(len) >= 3].copy()
    multi["key"] = multi.merged.map(lambda m: ";".join(f"{x:.2f}" for x in m))
    for (doi, key), g in multi.groupby(["doi", "key"]):
        if g.cansmi.nunique() > 1:
            for i in g.rid:
                flags[i].append(f"shared_list: {g.cansmi.nunique()} structures")

    rows = [dict(rid=i, doi=d.at[i, "doi"], cansmi=d.at[i, "cansmi"], solvent=d.at[i, "solvent"],
                 shifts=d.at[i, "shifts"], types=";".join(d.at[i, "types"] or []), flags=" | ".join(f))
            for i, f in sorted(flags.items())]
    F = pd.DataFrame(rows)
    F["action"] = F["flags"].map(action)
    sfx = "_recheck" if a.recheck else ""
    F.to_csv(a.out_dir / f"f19_flags{sfx}.csv", index=False)

    kind = Counter(f.split(":")[0].split(" (")[0] for fl in flags.values() for f in fl)
    act = {i for i, fl in flags.items() if any(not f.startswith("info") for f in fl)}
    rep = [f"19F records: {len(d):,} ({d.doi.nunique():,} papers); flagged records: {len(F):,}, "
           f"of which with an actionable flag (not 'info'): {len(act):,}", "",
           "flags (a record can carry several):"]
    rep += [f"  {k:<28} {v:>7,}" for k, v in kind.most_common()]
    rep += ["", f"papers with a paper-wide reference/sign fix: {len(ref)}"]
    rep += [f"  {doi}  {name}  ({nb} of {n} records out of window)" for doi, name, n, nb in ref[:40]]
    rep += ["", "data-derived windows (type: lo .. hi ppm, n single-environment records):"]
    rep += [f"  {t:<12} {lo:8.1f} .. {hi:7.1f}   n={n:,}" for t, (lo, hi, n) in sorted(win.items(), key=lambda kv: -kv[1][2])]
    (a.out_dir / f"f19_report{sfx}.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
