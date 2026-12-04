"""Literature revision benchmark, NAPROC-group sets (SI S8.4): does Simply2D fit the published 13C list better with the
revised structure? Tables S8.20 (NAPROC-group rows) and S8.22. Optionally the 13 DP5 pairs (S8.3, last paragraph).

data/revisions/naproc_group_pairs.csv: one row per structure (role P = published, R = revised, A = other alternative)
with the list as printed (exp_13C, "label:shift"; a label ending in primes + digit, e.g. C4''2, counts as that many
carbons). Per pair, P and R are scored against the same list, that of the first P row of the pair, each structure
predicted in the solvent of its row (the first token of the solvent field). Metric: every listed line against every
carbon's own prediction, Hungarian, MAE over the lines (common.fit, merge=False). Δ = MAE(P) - MAE(R); resolved when
Δ > 0.1 ppm, tie when |Δ| <= 0.1, miss when Δ < -0.1. The pyranoxanthones (no solvent in their SI) are scored a second
time with every structure in acetone-d6.

  python score_pairs.py <checkpoint.pt> <data folder> <work folder> [<output folder>] [--dp5]
         [--overlap <corpus.csv>:<column> <nmrshiftdb2.csv>[:<column>] ...]
  -> pairs_scores.csv, pairs_table.md (and dp5_scores.csv)
--overlap: flags structures whose constitution occurs in the given sources ("in training" column).
"""
import re
import sys
from pathlib import Path

import pandas as pd

from common import canon, fit, predict_all, seen

PAPER = {"JNP897": "J. Nat. Prod. 2023, 86, 897", "JNP2294": "J. Nat. Prod. 2023, 86, 2294",
         "JOC2025": "J. Org. Chem. 2025, 90, 17240"}
SOLV = {"cdcl3": "CDCl3", "chloroform-d": "CDCl3", "cd3od": "CD3OD", "methanol-d4": "CD3OD", "dmso-d6": "DMSO-d6",
        "pyridine-d5": "Pyridine-d5", "c5d5n": "Pyridine-d5", "acetone-d6": "Acetone-d6", "c6d6": "C6D6"}


def solvent(s):
    """first token of the solvent field, e.g. 'CDCl3 (1P data); ...' -> CDCl3; any other word is passed on as it is
    (the model's solvent vocabulary maps an unrecognised word to its 'other' class)"""
    t = re.split(r"[\s(;,]", s.strip())[0]
    return SOLV.get(t.lower(), t)


def shifts_mult(s):
    out = []
    for tok in str(s).split(";"):
        tok = tok.strip()
        if tok:
            lab, _, v = tok.rpartition(":")
            k = re.search(r"'+(\d)$", lab)
            out += [float(v)] * (int(k.group(1)) if k else 1)
    return out


def score(df, ckpt, work):
    """Every structure of a pair is predicted in the solvent of the list it is scored against. A pair whose published
    side holds several compounds with their own printed lists (two papers, two structures, one revision) is split
    into one pair per list (<pair_id>/<k>); drawing variants of one published structure share a list and stay together."""
    df = df.copy()
    df["can"] = df.smiles.map(canon)
    jobs = []
    for pid, g in df.groupby("pair_id", sort=False):
        P = g[(g.role == "P") & (g.exp_13C != "")]
        lists = list(dict.fromkeys(P.exp_13C)) or [g.exp_13C.iloc[0]]
        for k, exp in enumerate(lists):
            sub = pid if len(lists) == 1 else f"{pid}/{k + 1}"
            members = pd.concat([P[P.exp_13C == exp], g[g.role != "P"]]) if len(P) else g
            solv = P[P.exp_13C == exp].solvent.iloc[0] if len(P) else g.solvent.iloc[0]
            jobs.append((sub, members, exp, str(solv).split(" ")[0]))
    want = {}
    for _, members, _, solv in jobs:
        want.setdefault(solv, set()).update(c for c in members.can if c)
    pred = predict_all(ckpt, {s: sorted(v) for s, v in want.items()}, work)
    rows = []
    for sub, members, exp, solv in jobs:
        lines = shifts_mult(exp)
        for r in members.itertuples():
            p = pred.get((solv, r.can)) if r.can else None
            mae = round(fit(r.can, lines, p, merge=False)[0], 3) if p is not None and lines else None
            rows.append(dict(paper=r.paper, pair_id=sub, role=r.role, name=r.name, solvent=solv,
                             revision_type=r.revision_type, n_exp=len(lines), mae=mae, smiles=r.smiles, can=r.can))
    return pd.DataFrame(rows)


def short(name, n=48):
    name = re.sub(r"^\w+-?\w*: ", "", str(name))
    name = re.sub(r"\s*\((?:\d[A-Z]|[0-9]+[A-Z]-?\w*|ref|Misra|Ikuta|Tanaka|Katai|Li |Zhao|Fu |Giner|Gunatilaka|Pathak).*$", "", name)
    return name if len(name) <= n else name[: n - 1] + "…"


def pairs(S, ac=None, hit=frozenset()):
    rows = []
    for pid, g in S.groupby("pair_id", sort=False):
        P, R = g[g.role == "P"], g[g.role == "R"]
        if P.empty or R.empty or P.mae.isna().all() or R.mae.isna().all():
            rows.append(dict(paper=pid.split("-")[0], pid=pid, scored=False, P=short(P.name.iloc[0]) if len(P) else "",
                             R=short(R.name.iloc[0]) if len(R) else ""))
            continue
        p, r = P.iloc[0], R.iloc[0]
        da = None
        if ac is not None and pid in set(ac.pair_id):
            a = ac[ac.pair_id == pid]
            da = a[a.role == "P"].mae.iloc[0] - a[a.role == "R"].mae.iloc[0]
        rows.append(dict(paper=pid.split("-")[0], pid=pid, scored=True, P=short(p["name"]), R=short(r["name"]),
                         kind=str(r.revision_type).split(" (")[0], mP=p.mae, mR=r.mae, d=p.mae - r.mae, d_ac=da,
                         seen=("P" if p.can in hit else "") + ("R" if r.can in hit else "")))
    return pd.DataFrame(rows)


def summary(N, label):
    S = N[N.scored]
    out = []
    for src, g in S.groupby("paper", sort=False):
        out.append(f"| {label(src)} | {len(g)} | {(g.d > 0).sum()} | {(g.d > 0.1).sum()} | {(g.d.abs() <= 0.1).sum()} | "
                   f"{(g.d < -0.1).sum()} |")
    return out


def main(argv):
    ckpt, data, work = argv[0], Path(argv[1]), Path(argv[2])
    out = Path(argv[3]) if len(argv) > 3 and not argv[3].startswith("--") else Path(".")
    sources = []
    if "--overlap" in argv:
        sources = [a for a in argv[argv.index("--overlap") + 1:] if not a.startswith("--")]
    df = pd.read_csv(data / "revisions/naproc_group_pairs.csv", dtype=str, keep_default_na=False)
    df["solvent"] = df.solvent.map(solvent)
    S = score(df, ckpt, work)
    px = df[df.paper == "JOC2025"].assign(solvent="Acetone-d6")
    A = score(px, ckpt, work)
    hit = seen(sorted({c for c in S.can if c}), sources) if sources else set()
    S["in_training"] = S.can.isin(hit)
    pd.concat([S.assign(run="as listed"), A.assign(run="acetone-d6")]).drop(columns="can").to_csv(out / "pairs_scores.csv", index=False)
    N = pairs(S, A, hit)

    L = ["# Literature revision benchmark: NAPROC-group sets", "", "## Table S8.20 (NAPROC-group rows)", "",
         "| set | pairs scored | revised preferred | by > 0.1 ppm | within ±0.1 ppm | published preferred by > 0.1 ppm |",
         "|---|---:|---:|---:|---:|---:|"]
    L += summary(N, lambda s: f"NAPROC group, {PAPER[s]}")
    L += ["", "## Table S8.22", "",
          "| pair | published structure | revised structure | type | MAE published | MAE revised | Δ | Δ (acetone-d6) | in training |",
          "|---|---|---|---|---:|---:|---:|---:|---|"]
    for r in N.itertuples():
        if not r.scored:
            L.append(f"| {r.pid} | {r.P} | {r.R} | not scored | | | | | |")
            continue
        dac = f"{r.d_ac:+.2f}" if pd.notna(r.d_ac) else ""
        L.append(f"| {r.pid} | {r.P} | {r.R} | {r.kind} | {r.mP:.2f} | {r.mR:.2f} | {r.d:+.2f} | {dac} | {r.seen if sources else '(not checked)'} |")
    if "--dp5" in argv:
        d = pd.read_csv(data / "revisions/dp5_pairs.csv", dtype=str, keep_default_na=False).assign(paper="DP5")
        D = score(d, ckpt, work)
        D.drop(columns="can").to_csv(out / "dp5_scores.csv", index=False)
        ND = pairs(D)
        L += ["", "## DP5 pairs (Howarth & Goodman, Chem. Sci. 2022, 13, 3507; solvent not given, scored as unknown)", "",
              "| set | pairs scored | revised preferred | by > 0.1 ppm | within ±0.1 ppm | published preferred by > 0.1 ppm |",
              "|---|---:|---:|---:|---:|---:|"]
        L += summary(ND, lambda s: "DP5 published/revised pairs")
        sc = ND[ND.scored]
        L += ["", f"median margin Δ = {sc.d.median():+.2f} ppm", "", "| pair | type | MAE published | MAE revised | Δ |", "|---|---|---:|---:|---:|"]
        L += [f"| {r.pid} | {r.kind} | {r.mP:.2f} | {r.mR:.2f} | {r.d:+.2f} |" for r in sc.itertuples()]
    md = "\n".join(L) + "\n"
    (out / "pairs_table.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(md)


if __name__ == "__main__":
    main(sys.argv[1:])
