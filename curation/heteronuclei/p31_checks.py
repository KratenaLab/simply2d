"""One 31P corpus from Ilm-NMR-P31 + NMRexp 31P, and model-free checks on it (SI S2.2, S2.4, Table S2.3).

MERGE
  * Ilm-NMR-P31 rows (BSD-3; Hack et al., J. Cheminf. 2023) are read from its csv, and the hand corrections
    (p31_corrections.py: correct, relabel, delete, drop_outlier) are applied.
  * Every NMRexp 31P record is added, multi-environment ones included (they are trained through the set loss).
  * One row per measurement: source, ref/doi, solvent, RDKit-canonical SMILES, shift list, number of P environments,
    connectivity key and whether the molecule is in the nmrshiftdb2 hold-out (then it stays out of training).

CHECKS (no model)
  window       P typed from the drawing (coordination, charge, P=O/S/Se/N, neighbour elements, sp-carbon and acyl
               neighbours, small rings); each type's window is learned from single-environment, single-line records
               (p1..p99 +- 15 ppm). 31P is legitimately on both sides of zero, so there is no sign prior.
  sign         out of window, and the negation is in window
  replicate    the molecule has >= 2 other measurements (other paper or the other source) agreeing within 3 ppm, and
               this one is > 10 ppm off; tagged 'sign' when -value matches them
  chalcogenide a free phosphine recorded at its own P=O / P=S / P=Se shift, found in the corpus
  count        distinct lines vs P environments (info)
  bleed        bare integer 1..9 as an extra, last line of an NMRexp list
  shared       one NMRexp list of >= 2 lines on two structures of one paper

CALIBRATION: the same checks run on the Ilm rows before the hand corrections, to count how many of the corrected
molecules they would have found (p31_report.txt).

usage: python p31_checks.py --ilm Ilm-NMR-P31.csv --nmrexp p31_records.csv --corrections <dir of *.tsv>            --holdout nmrshiftdb2_split.csv --out_dir <dir>
Writes p31_corpus_checked.csv and p31_report.txt to out_dir.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from p31_corrections import load_corrections

RDLogger.DisableLog("rdApp.*")
MERGE, MARGIN = 0.3, 15.0


def canon(smi):
    m = Chem.MolFromSmiles(str(smi)) if isinstance(smi, str) and smi else None
    return (Chem.MolToSmiles(m), m) if m is not None else (None, None)


def conn_key(m):
    try:
        k = Chem.MolToInchiKey(m)
        if k:
            return k[:14]
    except Exception:
        pass
    mm = Chem.Mol(m)
    Chem.RemoveStereochemistry(mm)
    return "SMI:" + Chem.MolToSmiles(mm)


def p_type(a):
    """Coordination / charge / multiple-bond partner / neighbour elements."""
    dbl = sorted(b.GetOtherAtom(a).GetSymbol() for b in a.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
    nb = Counter(x.GetSymbol() for x in a.GetNeighbors())
    het = "".join(f"{e}{nb[e]}" for e in sorted(nb) if e not in ("C", "H"))
    ch = a.GetFormalCharge()
    # what the element census misses: sp-carbon (alkynyl, cyano) and acyl neighbours shield/deshield P by tens of
    # ppm (alkynyl P=O ~ -20, P(CN)3 ~ -190), and small rings strain it (phosphetanes ~ +50..+90)
    sp = sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "C" and x.GetHybridization() == Chem.HybridizationType.SP)
    acyl = sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "C" and any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(x).GetSymbol() == "O" for b in x.GetBonds()))
    ri = a.GetOwningMol().GetRingInfo()
    ring = min((len(r) for r in ri.AtomRings() if a.GetIdx() in r), default=0)
    extra = (f"/sp{sp}" if sp else "") + (f"/acyl{acyl}" if acyl else "") + (f"/r{ring}" if 0 < ring <= 5 else "")
    return extra and _base(a, dbl, het, ch) + extra or _base(a, dbl, het, ch)


def _base(a, dbl, het, ch):
    return f"P{a.GetDegree()}{'+' if ch > 0 else '-' if ch < 0 else ''}{'=' + ''.join(dbl) if dbl else ''}{'/' + het if het else ''}"


def p_envs(m):
    rank = Chem.CanonicalRankAtoms(m, breakTies=False)
    return {rank[a.GetIdx()]: p_type(a) for a in m.GetAtoms() if a.GetSymbol() == "P"}


def read_ilm(ILM):
    with open(ILM, newline="", encoding="utf-8") as fh:
        raw = list(csv.reader(fh, delimiter=" ", quotechar='"', skipinitialspace=True))
    rows, meta = [], {}
    for i, r in enumerate(raw[1:]):
        if len(r) < 33:
            continue
        try:
            sh = float(r[3])
        except ValueError:
            continue
        rows.append((i, r[11], sh))
        meta[i] = dict(solvent=r[5] if r[5] != "NA" else "", ref=r[13], ilm_id=r[1])
    return rows, meta


def build(ILM, NMX, CORR, SPLIT):
    rows, meta = read_ilm(ILM)
    corr = load_corrections(CORR, verbose=False)
    fixed = corr.apply_rows(rows, verbose=True)
    recs = []
    for (i, smi, sh), tag in [(r, "ilm_raw") for r in rows] + [(r, "ilm") for r in fixed]:
        c, m = canon(smi)
        if c is None:
            continue
        recs.append(dict(source=tag, ref=meta[i]["ref"], ilm_id=meta[i]["ilm_id"], solvent=meta[i]["solvent"],
                         cansmi=c, shifts=f"{sh:g}", _m=m))
    nx = pd.read_csv(NMX, low_memory=False)
    for r in nx.itertuples():
        c, m = canon(r.cansmi)
        if c is None:
            continue
        recs.append(dict(source="nmrexp", ref=r.doi, ilm_id="", solvent=r.solvent, cansmi=c,
                         shifts=str(r.shifts), _m=m))
    d = pd.DataFrame(recs)
    keys = {c: conn_key(m) for c, m in zip(d.cansmi, d._m)}
    envs = {c: p_envs(m) for c, m in zip(d.cansmi, d._m)}
    d["conn_key"] = d.cansmi.map(keys)
    d["types"] = d.cansmi.map(lambda c: sorted(set(envs[c].values())))
    d["n_env"] = d.cansmi.map(lambda c: len(envs[c]))
    ho = pd.read_csv(SPLIT)
    hold = set(ho.loc[ho.split == "holdout", "conn_key"])
    d["nmrshiftdb2_holdout"] = d.conn_key.isin(hold)
    return d.drop(columns="_m")


def lines(s):
    v = sorted(float(x) for x in str(s).split(";") if x.strip())
    out = []
    for x in v:
        if out and x - out[-1][-1] <= MERGE:
            out[-1].append(x)
        else:
            out.append([x])
    return [float(np.mean(g)) for g in out]


def check(d, label):
    d = d.reset_index(drop=True).copy()
    d["merged"] = d.shifts.map(lines)
    single = d[(d.n_env == 1) & (d.merged.map(len) == 1)]
    by = defaultdict(list)
    for t, m in zip(single.types, single.merged):
        by[t[0]].append(m[0])
    win = {t: ((np.percentile(v, 1) - MARGIN, np.percentile(v, 99) + MARGIN) if len(v) >= 20 else (-np.inf, np.inf))
           for t, v in by.items()}
    inw = lambda x, ts: any(win.get(t, (-np.inf, np.inf))[0] <= x <= win.get(t, (-np.inf, np.inf))[1] for t in ts)
    flags = defaultdict(list)
    for r in d.itertuples():
        out = [x for x in r.merged if not inw(x, r.types)]
        if out:
            if all(inw(-x, r.types) for x in out):
                flags[r.Index].append("sign: " + ";".join(f"{x:g}" for x in out))
            else:
                flags[r.Index].append("window: " + ";".join(f"{x:g}" for x in out))
        if len(r.merged) != r.n_env:
            flags[r.Index].append(f"info count: {len(r.merged)} lines vs {r.n_env} env")
        if r.source == "nmrexp" and len(r.merged) > r.n_env:   # an EXTRA line only: "9" alone can be a real phosphoramidate
            last = str(r.shifts).split(";")[-1].strip()
            if last.isdigit() and 1 <= int(last) <= 9:
                flags[r.Index].append(f"bleed: {last}")
    # replicates: single-environment, single-line measurements of one molecule
    s1 = d[(d.n_env == 1) & (d.merged.map(len) == 1)].assign(v=lambda x: x.merged.map(lambda m: m[0]))
    for smi, g in s1.groupby("cansmi"):
        if len(g) < 3:
            continue
        for r in g.itertuples():
            o = g.drop(index=r.Index).v
            if o.max() - o.min() <= 3.0 and abs(r.v - o.median()) > 10:
                tag = "sign" if abs(-r.v - o.median()) <= 2.0 else "differs"
                flags[r.Index].append(f"replicate {tag}: {r.v:g} vs {o.median():g} (n={len(o)})")
    # a free phosphine recorded at its own chalcogenide's shift: add =O/=S/=Se to the P(III) centre and look the
    # product up in the corpus
    cons = s1.groupby("cansmi").v.median()
    for r in s1[s1.types.map(lambda t: t[0].startswith("P3") and "=" not in t[0] and "+" not in t[0])].itertuples():
        m = Chem.MolFromSmiles(r.cansmi)
        p = next(a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "P")
        for el, z in (("O", 8), ("S", 16), ("Se", 34)):
            rw = Chem.RWMol(m)
            x = rw.AddAtom(Chem.Atom(z))
            rw.AddBond(p, x, Chem.BondType.DOUBLE)
            try:
                Chem.SanitizeMol(rw)
            except Exception:
                continue
            ox = Chem.MolToSmiles(rw)
            if ox in cons.index and abs(r.v - cons[ox]) <= 2.0:
                flags[r.Index].append(f"chalcogenide value: {r.v:g} matches P={el} {cons[ox]:g}")
                break
    nx = d[(d.source == "nmrexp") & (d.merged.map(len) >= 2)].assign(key=lambda x: x.merged.map(lambda m: ";".join(f"{v:.2f}" for v in m)))
    for (doi, key), g in nx.groupby(["ref", "key"]):
        if g.cansmi.nunique() > 1:
            for i in g.index:
                flags[i].append(f"shared_list: {g.cansmi.nunique()} structures")
    d["checks"] = d.index.map(lambda i: " | ".join(flags.get(i, [])))
    return d, win


def action(s):
    if not s or all(f.startswith("info") for f in s.split(" | ")):
        return ""
    # 31P lives on both sides of zero: a sign repair needs a replicate at the negated value; a window-only sign case
    # is unsure, so it is a drop
    if "replicate sign" in s:
        return "repair: lost minus sign"
    if ("window:" in s or "sign:" in s or "replicate differs" in s or "shared_list" in s
            or "chalcogenide value" in s):
        return "drop"
    if "bleed:" in s:
        return "remove line: heading digit"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ilm", type=Path, required=True, help="Ilm-NMR-P31.csv")
    ap.add_argument("--nmrexp", type=Path, required=True, help="NMRexp 31P records (extract_het.py)")
    ap.add_argument("--corrections", type=Path, required=True, help="directory of the Ilm correction tables")
    ap.add_argument("--holdout", type=Path, required=True, help="nmrshiftdb2 split (conn_key, split)")
    ap.add_argument("--out_dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d = build(a.ilm, a.nmrexp, a.corrections, a.holdout)
    corpus = d[d.source != "ilm_raw"]
    raw = d[d.source != "ilm"]
    checked, win = check(corpus, "corrected")
    checked["action"] = checked["checks"].map(action)
    checked.drop(columns=["merged"]).to_csv(a.out_dir / "p31_corpus_checked.csv", index=False)

    # calibration: would the checks have found the hand corrections?
    cr, _ = check(raw, "raw")
    ilm_raw = cr[cr.source == "ilm_raw"].reset_index(drop=True)
    ilm_fix = d[d.source == "ilm"].reset_index(drop=True)
    corr = load_corrections(a.corrections, verbose=False)
    targets = set(corr.shift) | set(corr.delete) | set(corr.relabel) | set(corr.drop_value)
    t = ilm_raw[ilm_raw.cansmi.isin(targets)]
    found = t[t["checks"].map(lambda s: action(s) != "")]

    rep = [f"31P corpus: {len(corpus):,} measurements -- Ilm {(corpus.source == 'ilm').sum():,} (hand corrections "
           f"applied), NMRexp {(corpus.source == 'nmrexp').sum():,}; molecules {corpus.cansmi.nunique():,}",
           f"in the nmrshiftdb2 hold-out (keep out of training): {corpus.nmrshiftdb2_holdout.sum():,} measurements, "
           f"{corpus[corpus.nmrshiftdb2_holdout].conn_key.nunique():,} molecules", "",
           "flags (corrected corpus):"]
    kinds = Counter(f.split(":")[0] for s in checked["checks"] for f in s.split(" | ") if f)
    rep += [f"  {k:<20} {v:>6,}" for k, v in kinds.most_common()]
    rep += ["", "proposed actions:"] + [f"  {k:<28} {v:>6,}" for k, v in checked.action.value_counts().items() if k]
    rep += ["", f"CALIBRATION on Ilm before the hand corrections: {t.cansmi.nunique()} corrected molecules present, "
                f"{found.cansmi.nunique()} flagged by these checks"]
    rep += [f"  found: {r.cansmi[:60]}  {r.shifts}  [{r.checks[:70]}]" for r in found.drop_duplicates('cansmi').itertuples()][:30]
    rep += ["", "windows (type: lo .. hi, single-environment records):"]
    rep += [f"  {k:<22} {lo:8.1f} .. {hi:7.1f}" for k, (lo, hi) in sorted(win.items()) if np.isfinite(lo)]
    (a.out_dir / "p31_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep[:40]))


if __name__ == "__main__":
    main()
