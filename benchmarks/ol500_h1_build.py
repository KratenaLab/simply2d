"""OL500-1H test set (SI S7.4): model-free checks on the extracted 1H list of every OL500 compound, the reader packages
for the blind read of all 500 lists against the SI, and the merge of the reader verdicts into the released set.

Checks only flag a list for attention; every list is read against the SI by a reader who sees no prediction, and the
reader's list (exactly as printed: one entry per printed signal, its printed value or range and integration) is the
one kept. Verdicts: clean (the extracted list is the printed list), fixed (corrected from the SI), exclude. Any change
made with less than high confidence is an exclusion; every fix and exclusion was checked by the authors.

  python ol500_h1_build.py checks    <data folder> [<out folder>]   -> h1_checks.csv (flags per compound)
  python ol500_h1_build.py sameblock <data folder> <SI pdf folder> [<out folder>]   -> sameblock.csv
  python ol500_h1_build.py packages  <data folder> [<out folder>]   -> h1read_00.csv .. h1read_24.csv (reader inputs)
  python ol500_h1_build.py build     <data folder> [<out folder>] [--pdf <SI pdf folder>]   -> OL500_1H.csv + check

Inputs (data/benchmarks_build/ol500_h1/): mined_1h.jsonl (the 1H entry of each OL500 compound as extracted from its
SI: solvent, signals), sameblock.csv (output of `sameblock`, which needs the SI PDFs; these are not redistributed),
verdicts.csv (the reader verdicts in the order written; the last row per compound wins). The structures, labels,
names and 13C solvents come from data/benchmarks/OL500_13C.csv. `build` reproduces data/benchmarks/OL500_1H.csv.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

SOLV_LINE = {"CDCl3": 7.26, "DMSO": 2.50, "CD3OD": 3.31, "acetone": 2.05, "C6D6": 7.16}   # residual solvent, 1H
SOLV_OUT = {"dmso-d6": "DMSO", "dmso": "DMSO", "acetone-d6": "acetone", "cd3cocd3": "acetone", "cdcl3": "CDCl3",
            "cd3od": "CD3OD", "cd3cn": "CD3CN", "cd2cl2": "CD2Cl2", "d2o": "D2O"}
LIST = {"clean": "confirmed", "fixed": "corrected"}


def norm_solv(s):
    return (s if isinstance(s, str) else "").replace("-d6", "").replace("-d4", "").replace("d6-", "").strip()


def load(data):
    D = pd.read_csv(data / "benchmarks/OL500_13C.csv", dtype=str, keep_default_na=False)
    M = {}
    with open(data / "benchmarks_build/ol500_h1/mined_1h.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); M[r["id"]] = r
    return D, M


def h_counts(smiles):
    m = Chem.MolFromSmiles(smiles)
    return (sum(a.GetTotalNumHs() for a in m.GetAtoms()),
            sum(a.GetTotalNumHs() for a in m.GetAtoms() if a.GetSymbol() == "C"))


def checks(data):
    """count: integrals sum to all H or to the C-H count (exchangeable H not reported); ranges: numeric, -1..14 ppm;
    solvent line: a residual-solvent singlet printed as a compound signal; more signals than H atoms; the 1H solvent
    equals the 13C solvent of the record"""
    D, M = load(data); rows = []
    for r in D.itertuples():
        n1 = M[r.id]; sig = n1["signals"]; nH, nCH = h_counts(r.smiles); fl = []
        if not sig:
            fl.append("no list")
        else:
            integ = sum((s.get("nH") or 0) for s in sig)
            if abs(integ - nH) > 0.01 and abs(integ - nCH) > 0.01:
                fl.append(f"count {integ:g} vs H {nH} / CH {nCH}")
            if not all(s.get("lo") is not None and s.get("hi") is not None and -1 <= s["lo"] <= s["hi"] <= 14 for s in sig):
                fl.append("ranges")
            ref = SOLV_LINE.get(norm_solv(n1["solvent"]))
            if ref and any(s.get("lo") is not None and abs(s["lo"] - ref) < 0.005 and abs(s["hi"] - ref) < 0.005
                           and s.get("mult") == "s" and (s.get("nH") or 0) <= 1 for s in sig):
                fl.append("solvent line?")
            if len(sig) > nH:
                fl.append("more signals than H")
            if norm_solv(n1["solvent"]) and norm_solv(n1["solvent"]) != norm_solv(r.solvent):
                fl.append(f"solvent {n1['solvent']} vs 13C {r.solvent}")
        rows.append(dict(id=r.id, label=r.label, smiles=r.smiles, h1_solvent=n1["solvent"], n_signals=len(sig), nH=nH, nCH=nCH,
                         flags="; ".join(fl), raw=" | ".join(s.get("raw") or "" for s in sig)))
    T = pd.DataFrame(rows)
    print(f"{len(T)} compounds; clean by every check: {(T["flags"] == '').sum()}; flagged: {(T["flags"] != '').sum()}")
    print(Counter(f.split(" ")[0] for fs in T["flags"] for f in fs.split("; ") if f).most_common())
    return T


def sameblock(data, pdf):
    """wrong-entry check: in the SI text (whitespace removed) the compound's own name must precede its extracted 1H list
    with exactly one '1H NMR' header and no HRMS in between; a list printed twice in the SI is flagged as shared.
    Name or list not found verbatim = unverifiable (not a flag)."""
    import fitz
    D, M = load(data)
    dash = str.maketrans({"–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-", " ": " "})
    norm = lambda s: re.sub(r"\s+", "", (s or "").translate(dash)).lower()

    def digits(s):
        idx = [i for i, c in enumerate(s) if c.isdigit() or c == "."]
        return "".join(s[i] for i in idx), idx
    cache, rows = {}, []
    for r in D.itertuples():
        sig = M[r.id]["signals"]
        if not sig:
            continue
        if r.si not in cache:
            full = norm("".join(p.get_text() for p in fitz.open(pdf / f"{r.si}.pdf"))); cache[r.si] = (full, *digits(full))
        tx, ds, ix = cache[r.si]
        key = digits(norm(" ".join(s.get("raw") or "" for s in sig[:3])))[0][:40]
        nm = norm(r.name)[:40]
        q = ds.find(key) if len(key) >= 8 else -1
        p_list = ix[q] if q >= 0 else -1
        p_name = tx.rfind(nm, 0, p_list) if (nm and p_list >= 0) else -1
        if p_list < 0 or p_name < 0:
            rows.append(dict(id=r.id, verdict="unverifiable", why="list" if p_list < 0 else "name")); continue
        between = tx[p_name + len(nm):p_list]
        n1h = sum(between.count(h) for h in ("1hnmr", "¹hnmr")); nhr = between.count("hrms")
        hit = [f"{n1h} x 1H NMR, {nhr} x HRMS between name and list"] if (n1h >= 2 or nhr >= 1) else []
        if ds.count(key) > 1:
            rows.append(dict(id=r.id, verdict="flag", why=f"1H list printed {ds.count(key)}x in the SI")); continue
        rows.append(dict(id=r.id, verdict="flag" if hit else "ok", why=hit[0] if hit else ""))
    X = pd.DataFrame(rows); print(X.verdict.value_counts().to_dict())
    return X


def packages(data):
    """reader inputs for the blind read of every compound: 25 packages of 20, in OL500 order (each reader also had the
    SI PDF and the page of the entry)"""
    D, _ = load(data); S1 = checks(data).set_index("id")
    SB = pd.read_csv(data / "benchmarks_build/ol500_h1/sameblock.csv", dtype=str, keep_default_na=False).set_index("id")
    rows = []
    for r in D.itertuples():
        s = S1.loc[r.id]; b = SB.loc[r.id] if r.id in SB.index else None
        fl = [x for x in [s["flags"], (f"possible neighbour's list: {b.why}" if b is not None and b.verdict == "flag" else "")] if x]
        rows.append(dict(id=r.id, label=r.label, name=r.name, smiles=r.smiles, formula=CalcMolFormula(Chem.MolFromSmiles(r.smiles)),
                         nH=s.nH, nCH=s.nCH, h1_solvent_mined=s.h1_solvent, c13_solvent=r.solvent, flags="; ".join(fl), raw=s.raw))
    X = pd.DataFrame(rows)
    print(len(X), "compounds,", (X["flags"] != "").sum(), "flagged")
    return [X.iloc[k * 20:(k + 1) * 20] for k in range(25)]


def signals(text):
    """reader format 'lo-hi:nH;...' -> [{'lo','hi','nH'}]"""
    out = []
    for t in filter(None, text.split(";")):
        rng, n = t.rsplit(":", 1); lo, hi = rng.split("-", 1)
        out.append({"lo": float(lo), "hi": float(hi), "nH": float(n)})
    return out


def mined_signals(sig):
    """extracted signals -> sorted (lo, hi, nH)"""
    return sorted((s["lo"], s["hi"], s["nH"]) for s in sig)


def build(data, pdf=None):
    D, M = load(data); S1 = checks(data).set_index("id")
    V = pd.read_csv(data / "benchmarks_build/ol500_h1/verdicts.csv", dtype=str, keep_default_na=False)
    dec = {r["id"]: r for r in V.to_dict("records")}                  # last row per compound wins
    missing = sorted(set(D.id) - set(dec))
    st = Counter(dec[i]["status"] for i in D.id if i in dec)
    print(f"verdict rows {len(V)}, compounds {len(dec)}, missing {missing}; {dict(st)}; confidence "
          f"{dict(Counter(dec[i]['confidence'] for i in D.id if i in dec))}")
    txt, issues, rows = {}, [], []
    for r in D.itertuples():                                          # OL500 order
        d = dec[r.id]
        if d["status"] not in ("clean", "fixed"):
            continue
        S = signals(d["h1_signals"]); tot = sum(x["nH"] for x in S); nH, nCH = int(S1.at[r.id, "nH"]), int(S1.at[r.id, "nCH"])
        if abs(tot - float(d["sum_nH"] or -1)) > 0.01: issues.append((r.id, f"sum_nH {d['sum_nH']} != {tot}"))
        if not (nCH - 0.01 <= tot <= nH + 0.01): issues.append((r.id, f"sum {tot} outside nCH {nCH}..nH {nH}"))
        if any(x["lo"] > x["hi"] for x in S): issues.append((r.id, "lo > hi"))
        if d["status"] == "clean" and sorted((x["lo"], x["hi"], x["nH"]) for x in S) != mined_signals(M[r.id]["signals"]):
            issues.append((r.id, "clean but differs from the extracted list"))
        if pdf is not None:                                           # every value must be printed in the SI text
            import fitz
            if r.si not in txt:
                txt[r.si] = re.sub(r"\s+", "", "".join(p.get_text() for p in fitz.open(pdf / f"{r.si}.pdf")))
            for x in S:
                for v in {x["lo"], x["hi"]}:
                    if not any(f in txt[r.si] for f in {f"{v:.2f}", f"{v:.3f}", f"{v:.1f}" if v * 10 == int(v * 10) else "§", str(v)}):
                        issues.append((r.id, f"value {v} not found in the SI text"))
        rows.append(dict(id=r.id, smiles=r.smiles, h1_solvent=SOLV_OUT[d["h1_solvent"].strip().lower()],
                         list=LIST[d["status"]], h1_signals=json.dumps(S)))
    print("integrity issues:", len(issues)); [print(" ", a, b) for a, b in issues]
    X = pd.DataFrame(rows)
    print(f"OL500-1H: {len(X)} kept ({ {k: int(v) for k, v in X["list"].value_counts().items()} }), {len(D) - len(X)} excluded; solvents { {k: int(v) for k, v in X.h1_solvent.value_counts().items()} }")
    return X


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, data = sys.argv[1], Path(sys.argv[2])
    rest = [a for i, a in enumerate(sys.argv[3:], 3) if a != "--pdf" and sys.argv[i - 1] != "--pdf"]
    pdf = Path(sys.argv[sys.argv.index("--pdf") + 1]) if "--pdf" in sys.argv else None
    if cmd == "sameblock":
        pdf, rest = Path(rest[0]), rest[1:]
    out = Path(rest[0]) if rest else Path(".")
    if cmd == "checks":
        checks(data).to_csv(out / "h1_checks.csv", index=False)
    elif cmd == "sameblock":
        sameblock(data, pdf).to_csv(out / "sameblock.csv", index=False)
    elif cmd == "packages":
        for k, P in enumerate(packages(data)):
            P.to_csv(out / f"h1read_{k:02d}.csv", index=False)
    elif cmd == "build":
        X = build(data, pdf); X.to_csv(out / "OL500_1H.csv", index=False)
        R = pd.read_csv(data / "benchmarks/OL500_1H.csv", dtype=str, keep_default_na=False)
        same = X.astype(str).reset_index(drop=True).equals(R[X.columns].astype(str).reset_index(drop=True))
        print("identical to data/benchmarks/OL500_1H.csv:", same)
    else:
        sys.exit(__doc__)
