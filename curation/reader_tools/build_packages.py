"""Reader packages for the general SI read (SI S1.3.2, S1.8): records grouped by paper, about 40 per package.

Each package is a CSV read by `kit.py show` (idx, doi, cansmi, shifts, cls, si_pdfs, page, label, hrms, heading); the
`cls` text names the detector that flagged the record and is shown to the reader as its context line. Records whose
paper has no SI PDF on disk are left out (listed in <out_dir>/<prefix>_no_si.csv). With --matched (the output of
si_reading/block_match.py) the guessed SI block (page, label, HRMS formula, name) is filled in.

    python build_packages.py <records.csv> <si_index.csv> <out_dir> --prefix sys --cls "whole-paper misfit"
                             [--matched block_match.csv] [--per 40] [--start-idx 0]
records.csv: doi, cansmi, shifts [, cls] (a `cls` column overrides --cls per record).
-> <out_dir>/<prefix>_NNN.csv and <out_dir>/packages.csv (package, cls, records, papers)
"""
import argparse
from pathlib import Path

import pandas as pd

COLS = ["idx", "doi", "cansmi", "shifts", "cls", "si_pdfs", "page", "label", "hrms", "heading"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("si_index", type=Path, help="doi, pdf")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--cls", default="")
    ap.add_argument("--matched", type=Path)
    ap.add_argument("--per", type=int, default=40)
    ap.add_argument("--start-idx", type=int, default=0)
    a = ap.parse_args()
    v = pd.read_csv(a.records).drop_duplicates(["doi", "cansmi", "shifts"])
    if "cls" not in v or v.cls.isna().all():
        v["cls"] = a.cls
    ix = pd.read_csv(a.si_index, dtype=str).dropna(subset=["doi", "pdf"])
    si = ix.groupby(ix.doi.str.lower()).pdf.apply(lambda f: ";".join(f)).to_dict()
    v["si_pdfs"] = [si.get(x.lower(), "") for x in v.doi]
    if a.matched:
        m = pd.read_csv(a.matched).drop_duplicates(["doi", "cansmi", "shifts"])
        m = m.rename(columns={"hrms_neutral": "hrms", "name": "heading"})[["doi", "cansmi", "shifts", "page", "label",
                                                                           "hrms", "heading"]]
        v = v.merge(m, on=["doi", "cansmi", "shifts"], how="left")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    v[v.si_pdfs == ""][["doi", "cansmi", "shifts", "cls"]].to_csv(a.out_dir / f"{a.prefix}_no_si.csv", index=False)
    print("records", len(v), "no SI", int((v.si_pdfs == "").sum()))
    v = v[v.si_pdfs != ""]
    out, cur, n = [], [], 0
    for _, g in v.sort_values("doi").groupby("doi", sort=False):    # a paper's records stay in one package
        if n and n + len(g) > a.per:
            out.append(pd.concat(cur))
            cur, n = [], 0
        cur.append(g)
        n += len(g)
    if cur:
        out.append(pd.concat(cur))
    idx, built = a.start_idx, []
    for k, part in enumerate(out):
        part = part.copy()
        part["idx"] = range(idx, idx + len(part))
        idx += len(part)
        for c in COLS:
            if c not in part:
                part[c] = ""
        name = f"{a.prefix}_{k:03d}"
        part[COLS].to_csv(a.out_dir / f"{name}.csv", index=False)
        built.append(dict(package=name, cls=a.cls, records=len(part), papers=part.doi.nunique()))
    f = a.out_dir / "packages.csv"
    t = pd.concat([pd.read_csv(f), pd.DataFrame(built)]) if f.exists() else pd.DataFrame(built)
    t.to_csv(f, index=False)
    print(len(built), "packages", sum(b["records"] for b in built), "records")


if __name__ == "__main__":
    main()
