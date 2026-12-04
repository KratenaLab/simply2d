"""Heteronuclei on compounds published after every training corpus (Table S7.7, SI S7.5).

The test sets (data/heteronuclei/recent/<nucleus>_set.csv: si, smiles, key, solvent, n_lines, n_classes, peaks) hold
19F, 31P and 11B lists printed in SIs of 2025-09 to 2026-10, kept exactly as printed (peaks: json list of lines, each
{"v": value} or a range {"lo", "hi"}). Selection was model-free: the structure's formula equals the HRMS formula, not a
mixture, elements in the shared featuriser domain, <= 100 heavy atoms, every printed line inside a physical window
(19F -260..+100, 31P -250..+250, 11B -130..+110 ppm), no more printed lines than symmetry classes of the element, and
the molecule absent (connectivity key) from every model's training data: our 13C/1H stores and heteronucleus stores,
NMRNet++'s ShiftDB-Lit train and test sets of that element, and nmrshiftdb2; at most 5 molecules per SI.

Subcommands
  records  the store input for build_het_store.py: one placeholder label (0) per symmetry class of the element, so
           that every class gets predicted (then simply2d/build_pe_sidecar.py and
           training/heteronuclei/predict_het_store.py per model)
  qc       label QC with the training corpora's own model-free checks (curation/heteronuclei): every target atom typed
           from the drawing; windows: 19F the frozen windows of the reviewed pass (f19_windows.json), 31P and 11B
           re-learned from the cleaned corpora with their scripts' rule (31P p1..p99 +- 15 ppm, 11B p1..p99 +- 10 ppm,
           >= 20 values per type). Flags: sign (a line outside the drawn types' windows whose negation lies inside),
           window (outside every drawn type's window), reference (per SI with >= 3 molecules of which >= 50 % are out
           of window: one constant transform puts >= 90 % of them in window; every molecule of that SI is flagged).
           A flagged molecule is excluded from the scored set.
  score    assignment-free MAE: printed lines (a range = a window) Hungarian-matched to the element's symmetry
           classes, class prediction = mean over its atoms, error 0 inside a window; per-molecule MAE over the matched
           lines, mean over molecules, on the molecules every listed model predicts. Delta = ref - model with a 95 %
           CI from a paired bootstrap over SIs (4,000 resamples, seed 0).

usage: python recent.py records --nuc 19F --set 19F_set.csv --out records_19F.csv
       python recent.py qc --nuc 19F --set 19F_set.csv --windows f19_windows.json --out qc_19F.csv
       python recent.py qc --nuc 31P --set 31P_set.csv --corpus p31_records_cleaned.csv --out qc_31P.csv
       python recent.py score --nuc 19F --set 19F_set.csv [--qc qc_19F.csv] --ref ours --preds ours=a.csv x=b.csv ...
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "curation" / "heteronuclei"))
Z = {"19F": 9, "31P": 15, "11B": 5}
F19_OFFSETS = {"ref C6F6 as 0": -164.9, "ref TFA as 0": -76.55, "ref PhCF3 as 0": -63.72}


def classes(m, z):
    rk = np.asarray(Chem.CanonicalRankAtoms(m, breakTies=False))
    cl = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() == z:
            cl.setdefault(int(rk[a.GetIdx()]), []).append(a.GetIdx())
    return cl  # rank -> atom indices


def windows(peaks):
    lo, hi = [], []
    for q in peaks:
        if q.get("v") is None and q.get("lo") is None:
            continue
        lo.append(float(q.get("lo", q.get("v"))))
        hi.append(float(q.get("hi", q.get("v"))))
    return np.array(lo), np.array(hi)


def records(a):
    u = pd.read_csv(a.set)
    rec = []
    for r in u.itertuples():
        for rank in classes(Chem.MolFromSmiles(r.smiles), Z[a.nuc]):
            rec.append(dict(doi=r.si, smiles=r.smiles, cansmi=r.smiles, solvent=r.solvent, n_envs=1, rank=rank,
                            n_peaks=1, shifts="0"))
    pd.DataFrame(rec).to_csv(a.out, index=False)
    print(f"{a.nuc}: {len(u):,} molecules, {len(rec):,} symmetry classes -> {a.out}")


def windows_from(df, typer_col, lines_fn, lo_p, hi_p, margin, rng=None):
    by = defaultdict(list)
    for t, s in zip(df[typer_col], df.shifts):
        m = lines_fn(s)
        if len(m) != 1 or rng is not None and not rng[0] <= m[0] <= rng[1]:
            continue
        by[t].append(m[0])
    return {t: (np.percentile(v, lo_p) - margin, np.percentile(v, hi_p) + margin) for t, v in by.items() if len(v) >= 20}


def qc_setup(a):
    """-> (types_of(mol) -> set of type strings of the target atoms, windows {type: (lo, hi)}, transforms)"""
    if a.nuc == "19F":
        import f19_checks as f
        win = {t: tuple(v) for t, v in json.loads(a.windows.read_text()).items()}
        return (lambda m: {f.f_type(x) for x in m.GetAtoms() if x.GetSymbol() == "F"}), win, \
            dict(F19_OFFSETS, **{"sign convention flipped": None})
    if a.nuc == "31P":
        import p31_checks as p
        d = pd.read_csv(a.corpus, low_memory=False)
        d = d[d.n_env == 1]
        d["t"] = d.types.map(lambda s: eval(s)[0] if isinstance(s, str) and s.startswith("[") else None)
        d = d[d.t.notna()]
        win = windows_from(d, "t", p.lines, 1, 99, p.MARGIN)
        return (lambda m: {p.p_type(x) for x in m.GetAtoms() if x.GetSymbol() == "P"}), win, \
            {"sign convention flipped": None}
    import b11_si29_checks as b
    d = pd.read_csv(a.corpus, low_memory=False)
    d = d[d.n_envs == 1]
    tt = {}
    for c in d.cansmi.dropna().unique():
        m = Chem.MolFromSmiles(c)
        if m is not None:
            ts = {b.a_type(x) for x in m.GetAtoms() if x.GetSymbol() == "B"}
            tt[c] = ts.pop() if len(ts) == 1 else None
    d["t"] = d.cansmi.map(tt)
    d = d[d.t.notna()]
    win = windows_from(d, "t", b.lines, 1, 99, 10.0, rng=(-130, 110))
    return (lambda m: {b.a_type(x) for x in m.GetAtoms() if x.GetSymbol() == "B"}), win, {"sign convention flipped": None}


def qc(a):
    types_of, win, offsets = qc_setup(a)
    u = pd.read_csv(a.set)

    def inwin(x, ts):
        judged = [t for t in ts if t in win]
        if len(judged) < len(ts):      # a type too rare to have a window: the molecule is not judged
            return True
        return any(win[t][0] <= x <= win[t][1] for t in judged)

    rows = []
    for r in u.itertuples():
        m = Chem.MolFromSmiles(r.smiles)
        ts = types_of(m)
        L = [float(q.get("v", (q.get("lo", 0) + q.get("hi", 0)) / 2)) for q in json.loads(r.peaks)]
        out = [x for x in L if not inwin(x, ts)]
        flag = ""
        if out:
            flag = "sign" if all(inwin(-x, ts) for x in out) else "window"
        rows.append(dict(smiles=r.smiles, si=r.si, types=";".join(sorted(ts)), lines=";".join(f"{x:g}" for x in L),
                         flag=flag))
    q = pd.DataFrame(rows)
    ref = []
    for si, g in q.groupby("si"):
        bad = g[g.flag != ""]
        if len(g) < 3 or len(bad) / len(g) < 0.5:
            continue
        for name, off in offsets.items():
            ok = np.mean([all(inwin(-x if off is None else x + off, set(t.split(";")))
                              for x in map(float, l.split(";"))) for l, t in zip(bad.lines, bad.types)])
            if ok >= 0.9:
                ref.append((si, name, len(g), len(bad)))
                q.loc[q.si == si, "flag"] = f"reference ({name})"
                break
    q.to_csv(a.out, index=False)
    c = Counter(q.flag.replace("", "pass"))
    md = [f"# {a.nuc} test-set label QC (model-free; the training corpus' rules)", "",
          f"{len(q):,} molecules from {q.si.nunique():,} SIs; windows for {len(win)} atom types.", "",
          "| flag | molecules |", "|---|---:|"] + [f"| {k} | {v:,} |" for k, v in c.most_common()]
    if ref:
        md += ["", "SIs with a paper-wide reference/sign problem: " +
               "; ".join(f"{s} ({n}, {nb}/{ng} out of window)" for s, n, ng, nb in ref)]
    print("\n".join(md))


def cboot(x, ref, other, n=4000, seed=0):
    """paired, resampling SIs; difference of the mean per-molecule MAE"""
    g = x.groupby("si")
    s_ref, s_o, c = g[ref].sum().to_numpy(), g[other].sum().to_numpy(), g.size().to_numpy()
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(c), (n, len(c)))
    bs = (s_ref[k].sum(1) - s_o[k].sum(1)) / c[k].sum(1)
    return (s_ref.sum() - s_o.sum()) / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def score(a):
    z = Z[a.nuc]
    u = pd.read_csv(a.set)
    n_sel, qc_note = len(u), ""
    if a.qc is not None:
        f = pd.read_csv(a.qc).fillna("")
        bad = set(f.loc[f.flag != "", "smiles"])
        u = u[~u.smiles.isin(bad)]
        qc_note = f" Label QC (model-free): {n_sel - len(u):,} of {n_sel:,} excluded."
    P = {}
    for item in a.preds:
        name, path = item.split("=", 1)
        df = pd.read_csv(path)
        P[name] = {(s, int(r)): float(p) for s, r, p in zip(df.smiles, df["rank"], df.pred)}
    rows, cover = [], Counter()
    for r in u.itertuples():
        cl = classes(Chem.MolFromSmiles(r.smiles), z)
        lo, hi = windows(json.loads(r.peaks))
        row = {"si": r.si, "smiles": r.smiles, "n_classes": len(cl)}
        ok = True
        for name, pm in P.items():
            pv = [pm.get((r.smiles, rk)) for rk in cl]
            if any(v is None for v in pv):
                ok = False
                continue
            cover[name] += 1
            pv = np.array(pv)
            cost = np.maximum(0, np.maximum(lo[:, None] - pv[None, :], pv[None, :] - hi[:, None]))
            ri, ci = linear_sum_assignment(cost)
            row[name] = float(cost[ri, ci].mean())
        if ok:
            rows.append(row)
    x = pd.DataFrame(rows)
    names = sorted(P, key=lambda k: x[k].mean())
    ref = a.ref or names[0]
    out = [f"# {a.nuc}: compounds published after every training corpus (assignment-free, printed lists as published)",
           "", f"{len(u):,} molecules;{qc_note} Paired on {len(x):,} that every model predicts, from {x.si.nunique():,} "
           "SIs. Coverage: " + ", ".join(f"{k} {cover[k]:,}" for k in names) + ".", "",
           "| model | mean | median | p90 | share > 2 ppm | " + f"{ref} - model [95 % CI] | {ref} better on |",
           "|---|---:|---:|---:|---:|---|---:|"]
    for k in names:
        if k == ref:
            d, w = "–", ""
        else:
            o, lo_, hi_ = cboot(x, ref, k)
            d, w = f"{o:+.3f} [{lo_:+.3f}, {hi_:+.3f}]", f"{(x[ref] < x[k]).mean():.1%}"
        out.append(f"| {k} | {x[k].mean():.3f} | {x[k].median():.3f} | {x[k].quantile(.9):.2f} | {(x[k] > 2).mean():.1%} | {d} | {w} |")
    one = x[x.n_classes == 1]
    if len(one) and len(one) < len(x):
        out += ["", f"Single-environment molecules only ({len(one):,}): " +
                ", ".join(f"{k} {one[k].mean():.3f}" for k in names)]
    if a.out is not None:
        x.to_csv(a.out, index=False)
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["records", "qc", "score"])
    ap.add_argument("--nuc", required=True, choices=list(Z))
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--windows", type=Path, default=None, help="qc 19F: frozen f19_windows.json")
    ap.add_argument("--corpus", type=Path, default=None, help="qc 31P / 11B: the cleaned training corpus")
    ap.add_argument("--qc", type=Path, default=None, help="score: qc flags csv (flagged molecules excluded)")
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"records": records, "qc": qc, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
