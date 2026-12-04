"""Literature revision benchmark, DU8ML set (SI S8.4; Tables S8.20, DU8ML rows, and S8.21).

Novitskiy & Kutateladze, J. Org. Chem. 2022, 87, 4818 (10.1021/acs.joc.2c00169) list, per compound, a table
"C-nom iGau Exp Calc diff [per conformer]" (iGau = 1-based atom index into their xyz), a 13C summary line and the xyz
of every conformer. Two steps:

  python du8ml.py parse <SI as text> <data folder>
      rebuilds each structure from conformer 1 (RDKit bond perception, charge 0, then +1, then -1; stereo from 3D)
      and maps their experimental shift and DU8ML value onto the atoms of the output SMILES
      -> <data>/revisions/du8ml_records.csv (assign = "atom:exp:calc;...", atom index in that SMILES)
  python du8ml.py score <checkpoint.pt> <data folder> <work folder> [<output folder>]
         [--overlap <corpus.csv>:<column> <nmrshiftdb2.csv>[:<column>] ...]
      -> du8ml_scores.csv, du8ml_table.md

Per record: DU8ML MAE = mean |exp - calc| over their table; Simply2D assigned MAE = our prediction for the same atom,
Hungarian only inside a group of topologically equivalent carbons (gem-dimethyl, symmetric aryl CH); Simply2D
symmetry-class MAE (in brackets in Table S8.21) = the distinct experimental values against the mean prediction of each
group, Hungarian. Pairs: original (misassigned) vs revised record of the same compound; constitutional when the
stereo-free SMILES differ, else stereochemical. Δ = assigned MAE(original) - assigned MAE(revised).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------------------------------------------- parse
TITLE = re.compile(r"^(?P<t>.*\S)\s*\(Solvent\s+(?P<s>[^)]+)\)\s*(?P<rest>.*)$")
ROW = re.compile(r"^\s*(C\S*)\s+(\d+)\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s+\[")
SUM = re.compile(r"13C chem shifts:\s*(?P<k>[A-Z-]*RMSD)=(?P<r>[\d.]+)ppm\s*\(MAE=(?P<m>[\d.]+)\)\s*N=(?P<n>\d+)")
XYZ = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
NOISE = re.compile(r"^(=== p\d+ ===|S\d+\s*)$")


def status(t):
    s = t.lower()
    if "revised structure" in s or "revised" in s.split(" - ")[-1] and "correct" not in s.split(" - ")[-1]:
        return "revised"
    if "misassigned" in s or "missassigned" in s or "missasigned" in s:
        return "original_misassigned"
    return "correct"


def blocks(lines):
    """yield (title, solvent, body lines) for every block that has a 13C table"""
    start = [i for i, l in enumerate(lines) if TITLE.match(l) and "...." not in l]
    for k, i in enumerate(start):
        end = start[k + 1] if k + 1 < len(start) else len(lines)
        body = lines[i + 1:end]
        if not any("C-nom" in l for l in body):
            continue
        m = TITLE.match(lines[i])
        t = m.group("t")
        j = i - 1          # a title wrapped over two lines: prepend the previous non-noise line
        while j >= 0 and (not lines[j].strip() or NOISE.match(lines[j].strip())):
            j -= 1
        prev = lines[j].strip() if j >= 0 else ""
        if prev and not XYZ.match(lines[j]) and not ROW.match(lines[j]) and not prev.startswith(("13C", "For Js", "Fractions", "Energy", "Conformer", "H ")) \
                and not re.match(r"^[\d.\s{}\-]+$", prev) and j >= i - 3 and len(prev) > 20:
            t = prev + " " + t
        yield t.strip(), m.group("s").strip(), body


def build(xyz):
    from rdkit.Chem import rdDetermineBonds
    blk = f"{len(xyz)}\n\n" + "\n".join(f"{e} {x} {y} {z}" for e, x, y, z in xyz)
    for q in (0, 1, -1):
        m = Chem.MolFromXYZBlock(blk)
        if m is None:
            return None, None
        try:
            rdDetermineBonds.DetermineBonds(m, charge=q)
            Chem.SanitizeMol(m)
            Chem.AssignStereochemistryFrom3D(m)
            return m, q
        except Exception:
            continue
    return None, None


def parse(si_txt, data):
    lines = open(si_txt, encoding="utf-8").read().splitlines()
    out = []
    for title, solv, body in blocks(lines):
        rows = [ROW.match(l) for l in body]
        rows = [(int(r.group(2)), float(r.group(3)), float(r.group(4))) for r in rows if r]
        sm = next((SUM.search(l) for l in body if SUM.search(l)), None)
        try:
            k = next(i for i, l in enumerate(body) if "XYZ coordinates for conf 1" in l)
        except StopIteration:
            continue
        xyz = []
        for l in body[k + 1:]:
            if NOISE.match(l.strip()) or not l.strip():   # page breaks can split a block
                continue
            x = XYZ.match(l)
            if not x:
                break
            xyz.append(x.groups())
        rec = dict(name=title, status=status(title), solvent=solv, n_rows=len(rows),
                   metric=sm.group("k") if sm else "", their_rmsd=float(sm.group("r")) if sm else None,
                   their_mae=float(sm.group("m")) if sm else None)
        m, q = build(xyz)
        if m is None:
            rec["error"] = "structure not rebuilt from xyz"
            out.append(rec)
            continue
        heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() != 1]
        pos = {a: i for i, a in enumerate(heavy)}            # xyz index -> index after RemoveHs
        mh = Chem.RemoveHs(m)
        smi = Chem.MolToSmiles(mh)
        order = list(map(int, mh.GetProp("_smilesAtomOutputOrder").strip("[],").split(",")))
        to_smi = {h: s for s, h in enumerate(order)}           # RemoveHs index -> output SMILES atom index
        assign = []
        for ig, ex, ca in rows:
            a = ig - 1
            if a >= len(xyz) or xyz[a][0] != "C":
                continue
            assign.append(f"{to_smi[pos[a]]}:{ex:g}:{ca:g}")
        rec.update(smiles=smi, charge=q, assign=";".join(assign), n_mapped=len(assign))
        out.append(rec)
    df = pd.DataFrame(out)
    (data / "revisions").mkdir(parents=True, exist_ok=True)
    df.to_csv(data / "revisions/du8ml_records.csv", index=False)
    ok = df[df.smiles.notna()] if "smiles" in df else df.iloc[:0]
    print(f"{len(df)} blocks, {len(ok)} rebuilt; status: {ok.status.value_counts().to_dict()}")
    for r in df.itertuples():
        if isinstance(getattr(r, "error", None), str) or r.n_mapped != r.n_rows:
            print("  !", r.name[:80], getattr(r, "error", None) if isinstance(getattr(r, "error", None), str) else f"mapped {r.n_mapped}/{r.n_rows}")


# ---------------------------------------------------------------------------------------------------------------- score
def clean(name):
    name = re.sub(r"^.*\.log\s+", "", name)          # greedy: some names carry two .log prefixes
    name = re.sub(r"^Table S\d+\.\d*\s.*?(?:recorded in|affected by|ratio)\s*\S*\.\s*", "", name)
    return name.strip()


def base(name):
    return re.split(r"\s+-\s+|,\s+revised", name)[0].strip().lower().replace("securinigine", "securingine")


def classes(m):
    rk = Chem.CanonicalRankAtoms(m, breakTies=False, includeChirality=True)
    cl = {}
    for a in m.GetAtoms():
        if a.GetSymbol() == "C":
            cl.setdefault(rk[a.GetIdx()], []).append(a.GetIdx())
    return cl


def assigned_mae(m, assign, pred):
    """per-atom error, Hungarian only inside groups of topologically equivalent carbons"""
    cl = classes(m)
    cls_of = {a: k for k, v in cl.items() for a in v}
    by = {}
    for a, ex, _ in assign:
        by.setdefault(cls_of[a], []).append((a, ex))
    err = []
    for k, items in by.items():
        ex = np.array([e for _, e in items])
        pv = np.array([pred[a] for a in cl[k]])
        c = np.abs(ex[:, None] - pv[None, :])
        r, cc = linear_sum_assignment(c)
        err += list(c[r, cc])
    return float(np.mean(err))


def score(ckpt, data, work, out, sources):
    from common import fit, predict_all, seen
    recs = pd.read_csv(data / "revisions/du8ml_records.csv", dtype={"assign": str}, keep_default_na=False)
    recs = recs[recs.smiles != ""].copy()
    recs["name"] = recs.name.map(clean)
    canon_solv = {}
    recs["solvent"] = [canon_solv.setdefault(s.lower(), s) for s in recs.solvent]   # one spelling per solvent
    recs["base"] = recs.name.map(base)
    want = {}
    for r in recs.itertuples():
        want.setdefault(r.solvent, set()).add(r.smiles)
    orig_solv = recs[recs.status == "original_misassigned"].drop_duplicates("base").set_index("base").solvent
    for r in recs[recs.status == "revised"].itertuples():            # revised structures also in the solvent of the
        if r.base in orig_solv.index:                                 # list of the misassigned compound
            want.setdefault(orig_solv[r.base], set()).add(r.smiles)
    pred = predict_all(ckpt, {s: sorted(v) for s, v in want.items()}, work)
    hit = seen(sorted(set(recs.smiles)), sources) if sources else set()
    rows = []
    for r in recs.itertuples():
        m = Chem.MolFromSmiles(r.smiles)
        a = [(int(x), float(e), float(c)) for x, e, c in (t.split(":") for t in r.assign.split(";") if t)]
        d = dict(name=r.name, status=r.status, solvent=r.solvent, smiles=r.smiles, n_c=len(a), seen=r.smiles in hit,
                 du8ml_mae=round(float(np.mean([abs(e - c) for _, e, c in a])), 3))
        p = pred.get((r.solvent, r.smiles))
        if p is not None and m is not None and len(p) >= m.GetNumAtoms() and a:
            d["simply2d_assigned"] = round(assigned_mae(m, a, p), 3)
            d["shifts"] = ";".join(f"{e:g}" for _, e, _ in a)
        rows.append(d)
    df = pd.DataFrame(rows)
    df["base"] = df.name.map(base)
    df.to_csv(out / "du8ml_scores.csv", index=False)

    flat = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
    o = df[df.status == "original_misassigned"].set_index("base")
    v = df[df.status == "revised"].set_index("base")
    drows = []
    for b in o.index.intersection(v.index):
        x, y = o.loc[b], v.loc[b]
        if isinstance(x, pd.DataFrame) or isinstance(y, pd.DataFrame) or pd.isna(x.get("simply2d_assigned")):
            continue
        lines = [float(t) for t in x.shifts.split(";")]     # one list for both: the one published for the misassigned compound
        po, pr = pred[(x.solvent, x.smiles)], pred[(x.solvent, y.smiles)]
        drows.append(dict(name=x["name"].split(" - ")[0].strip(), kind="constitution" if flat(x.smiles) != flat(y.smiles)
                          else "stereo", du_o=x.du8ml_mae, du_r=y.du8ml_mae, a_o=x.simply2d_assigned,
                          a_r=y.simply2d_assigned, s_o=fit(x.smiles, lines, po)[0], s_r=fit(y.smiles, lines, pr)[0],
                          same_list=x.shifts == y.shifts, seen=bool(x.seen) or bool(y.seen)))
    D = pd.DataFrame(drows).sort_values(["kind", "name"])
    D["d"] = D.a_o - D.a_r
    L = ["# Literature revision benchmark: DU8ML set", "", f"{len(df)} records rebuilt, {len(D)} original/revised pairs scored", "",
         "## Table S8.20 (DU8ML rows)", "",
         "| set | pairs scored | revised preferred | by > 0.1 ppm | within ±0.1 ppm | published preferred by > 0.1 ppm |",
         "|---|---:|---:|---:|---:|---:|"]
    for kind in ("constitution", "stereo"):
        g = D[D.kind == kind]
        L.append(f"| DU8ML (Novitskiy & Kutateladze, J. Org. Chem. 2022), {kind} | {len(g)} | {(g.d > 0).sum()} | "
                 f"{(g.d > 0.1).sum()} | {(g.d.abs() <= 0.1).sum()} | {(g.d < -0.1).sum()} |")
    L += ["", "## Table S8.21", "", "| compound | revision | DU8ML orig → rev | Simply2D orig → rev | Δ | in training |",
          "|---|---|---|---|---:|---|"]
    for r in D.itertuples():
        tr = ("yes" if r.seen else "") if sources else "(not checked)"
        L.append(f"| {r.name} | {r.kind} | {r.du_o:.2f} → {r.du_r:.2f} | {r.a_o:.2f} → {r.a_r:.2f} "
                 f"({r.s_o:.2f} → {r.s_r:.2f}) | {r.d:+.2f} | {tr} |")
    md = "\n".join(L) + "\n"
    (out / "du8ml_table.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(md)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "parse":
        parse(a[1], Path(a[2]))
    else:
        out = Path(a[4]) if len(a) > 4 and not a[4].startswith("--") else Path(".")
        src = [x for x in a[a.index("--overlap") + 1:] if not x.startswith("--")] if "--overlap" in a else []
        score(a[1], Path(a[2]), Path(a[3]), out, src)
