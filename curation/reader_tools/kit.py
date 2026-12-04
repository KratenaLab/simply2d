"""The SI readers' toolkit (SI S1.8.4): one command per step, so a reader does not write its own scripts.

  kit.py show PKG                      the package's records (index, doi, drawn SMILES + formula, list, SI pdf(s), and
                                       the guessed SI block: page / label / heading / HRMS)
  kit.py find PDF "v1, v2, v3"         pages whose text contains these shift values (a record's list in its SI)
  kit.py text PDF PAGE [--n 1]         page text (and the following N pages)
  kit.py render PDF PAGE [--dpi 150]   page image -> PNG path (opened by the reader to see drawings and plotted spectra)
  kit.py opsin "NAME"                  name -> SMILES (OPSIN, si_reading/opsin.py)
  kit.py check SMILES [--hrms C..] [--shifts "a;b"] [--drawn SMILES]
                                       canonical SMILES, formula, HRMS match (ion undone), carbons vs lines,
                                       same constitution / stereo-only vs the drawn structure
  kit.py lookup "NAME"                 known compounds (with stereo) by name: reference CSVs (name, smiles), then PubChem
  kit.py row PKG IDX ACTION [--value V] [--label L] [--page P] [--name N] [--hrms H] [--evidence E] [--conf C]
                                       append the verdict for record IDX to the package's output CSV
                                       ACTION: keep | structure_correction | replace_list | remove_peaks | add_peaks | drop

Configuration (environment):
  KIT_PKG_DIR   folder of the package CSVs (reader_tools/build_packages.py)       default ./reader_pkgs
  KIT_OUT_DIR   folder of the verdict CSVs (one per package) and rendered pages   default ./verdicts
  KIT_PDF_DIRS  ';'-separated folders where SI PDFs given by bare file name are looked up
  KIT_REF_CSV   ';'-separated reference CSVs for `lookup` (columns: name, smiles; optional: formula, id)
  OPSIN_JAR, JAVA   see si_reading/opsin.py
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from si_reading.opsin import opsin  # noqa: E402

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # SI text carries Greek letters etc.
PKG = Path(os.environ.get("KIT_PKG_DIR", "reader_pkgs"))
OUT = Path(os.environ.get("KIT_OUT_DIR", "verdicts"))
IMG = OUT / "img"
PDF_DIRS = [Path(p) for p in os.environ.get("KIT_PDF_DIRS", "").split(";") if p]
FIELDS = ["idx", "doi", "cansmi", "label", "si_page", "si_name", "action", "value", "formula_drawn", "formula_new",
          "hrms_formula", "evidence", "confidence"]


def resolve_pdf(p):
    """full path for a bare SI file name"""
    p = p.strip()
    if Path(p).exists():
        return p
    for d in PDF_DIRS:
        if (d / Path(p).name).exists():
            return str(d / Path(p).name)
    return p


def open_pdf(pdf):
    """open an SI by path or bare name, and fail loudly"""
    import pymupdf
    q = resolve_pdf(str(pdf))
    if not Path(q).exists():
        sys.exit(f"SI PDF NOT FOUND: {pdf}; do not treat this as 'list not in SI'")
    return pymupdf.open(q)


def pdf_text(pdf):
    return [p.get_text() for p in open_pdf(pdf)]


def formula_counts(f):
    c = Counter()
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        c[e] += int(n or 1)
    return c


def hrms_match(smi_formula, hrms):
    """the structure's formula equals the HRMS formula as printed, or with the ion undone ([M+Na], [M+K], [M+H],
    [M-H], [M+NH4])"""
    f, h = formula_counts(smi_formula), formula_counts(hrms)
    opts = [h]
    for ion in ("Na", "K", "H"):
        g = Counter(h)
        g[ion] -= 1
        if all(v >= 0 for v in g.values()):
            opts.append(+g)
    g = Counter(h)
    g["H"] += 1
    opts.append(+g)
    g = Counter(h)
    g["N"] -= 1
    g["H"] -= 4              # [M+NH4]+
    if all(v >= 0 for v in g.values()):
        opts.append(+g)
    return any(+o == +f for o in opts)


def cmd_show(a):
    p = pd.read_csv(PKG / f"{a.pkg}.csv")
    for r in p.itertuples():
        f = CalcMolFormula(Chem.MolFromSmiles(r.cansmi))
        print(f"\n[{r.idx}] {r.doi}  class {r.cls}\n  drawn {f}: {r.cansmi}\n  list ({len(str(r.shifts).split(';'))}): {r.shifts}")
        print(f"  SI: {';'.join(resolve_pdf(x) for x in str(r.si_pdfs).split(';'))}")
        if "paper_title" in p.columns:
            print(f"  paper: {getattr(r, 'paper_title', '')}")
            print(f"  first reader: {getattr(r, 'first_reader', '')}")
        if "proposed" in p.columns and isinstance(getattr(r, "proposed", None), str):
            print(f"  AUTOMATIC PROPOSAL (verify, do not trust): {r.proposed}")
            print(f"  from the SI name: {getattr(r, 'name', '')}")
        if isinstance(r.page, (int, float)) and r.page == r.page:
            print(f"  block: p.{int(r.page)} label {r.label} HRMS {r.hrms}\n  heading: ...{str(r.heading)[-220:]}")


def cmd_find(a):
    vals = [v.strip() for v in a.values.split(",") if v.strip()]
    for i, t in enumerate(pdf_text(a.pdf)):
        flat = re.sub(r"\s+", " ", t)
        if all(v in flat for v in vals):
            print("page", i + 1)


def cmd_text(a):
    T = pdf_text(a.pdf)
    for i in range(a.page - 1, min(len(T), a.page + a.n)):
        print(f"===== page {i + 1}\n{T[i]}")


def cmd_render(a):
    IMG.mkdir(parents=True, exist_ok=True)
    out = IMG / f"{Path(a.pdf).stem[:40]}_p{a.page}.png"
    open_pdf(a.pdf)[a.page - 1].get_pixmap(dpi=a.dpi).save(out)
    print(out)


def cmd_opsin(a):
    s = opsin([a.name], timeout=120)[0]
    print(Chem.MolToSmiles(Chem.MolFromSmiles(s)) if s and Chem.MolFromSmiles(s) else "OPSIN_FAILED")


def cmd_check(a):
    m = Chem.MolFromSmiles(a.smiles)
    if m is None:
        print("INVALID SMILES")
        return
    f = CalcMolFormula(m)
    nc = sum(x.GetSymbol() == "C" for x in m.GetAtoms())
    rk = Chem.CanonicalRankAtoms(m, breakTies=False)
    env = len({r for x, r in zip(m.GetAtoms(), rk) if x.GetSymbol() == "C"})
    print(f"canonical {Chem.MolToSmiles(m)}\nformula {f}  carbons {nc}  topological C environments {env}")
    if a.hrms:
        print(f"HRMS {a.hrms}: {'MATCH' if hrms_match(f, a.hrms) else 'MISMATCH'}")
    if a.shifts:
        n = len([v for v in a.shifts.split(";") if v.strip()])
        print(f"lines {n}: {'consistent' if env - 3 <= n <= nc else 'INCONSISTENT'} (env-3 <= lines <= carbons)")
    if a.drawn:
        d = Chem.MolFromSmiles(a.drawn)
        if d is None:
            print("vs drawn: --drawn is not a valid SMILES (copy it exactly from `show`)")
            return
        same = Chem.MolToInchiKey(m)[:14] == Chem.MolToInchiKey(d)[:14]
        ident = Chem.MolToSmiles(m) == Chem.MolToSmiles(d)
        print("vs drawn:", "IDENTICAL" if ident else ("same constitution, STEREO differs" if same else "DIFFERENT constitution"),
              f"(drawn {CalcMolFormula(d)})")


def cmd_lookup(a):
    """known compounds by (part of) a name, with stereo: the reference CSVs, then PubChem"""
    import urllib.parse
    import urllib.request
    q = a.name.lower()
    for f in [x for x in os.environ.get("KIT_REF_CSV", "").split(";") if x]:
        ref = pd.read_csv(f, dtype=str)
        for r in ref[ref["name"].astype(str).str.lower().str.contains(q, regex=False)].head(15).itertuples():
            print(f"{Path(f).stem} {getattr(r, 'id', '')} {r.name} {getattr(r, 'formula', '')}: {r.smiles}")
    try:
        u = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + urllib.parse.quote(a.name)
             + "/property/IsomericSMILES,MolecularFormula/JSON")
        for r in json.load(urllib.request.urlopen(u, timeout=20))["PropertyTable"]["Properties"][:3]:
            print(f"PubChem CID {r['CID']} {r.get('MolecularFormula')}: {r.get('IsomericSMILES') or r.get('SMILES')}")
    except Exception as e:
        print("PubChem: no hit", type(e).__name__)


def cmd_row(a):
    p = pd.read_csv(PKG / f"{a.pkg}.csv").set_index("idx")
    r = p.loc[a.idx]
    v = a.value or ""
    fn = ""
    if a.action == "structure_correction":
        m = Chem.MolFromSmiles(v)
        if m is None:
            sys.exit("value is not a valid SMILES; nothing written")
        v, fn = Chem.MolToSmiles(m), CalcMolFormula(m)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{a.pkg}.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(idx=a.idx, doi=r.doi, cansmi=r.cansmi, label=a.label or "", si_page=a.page or "",
                        si_name=a.name or "", action=a.action, value=v,
                        formula_drawn=CalcMolFormula(Chem.MolFromSmiles(r.cansmi)), formula_new=fn,
                        hrms_formula=a.hrms or "", evidence=a.evidence or "", confidence=a.conf or ""))
    print("written", a.idx, a.action)


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="c", required=True)
    x = s.add_parser("show"); x.add_argument("pkg"); x.set_defaults(f=cmd_show)
    x = s.add_parser("find"); x.add_argument("pdf"); x.add_argument("values"); x.set_defaults(f=cmd_find)
    x = s.add_parser("text"); x.add_argument("pdf"); x.add_argument("page", type=int)
    x.add_argument("--n", type=int, default=0); x.set_defaults(f=cmd_text)
    x = s.add_parser("render"); x.add_argument("pdf"); x.add_argument("page", type=int)
    x.add_argument("--dpi", type=int, default=150); x.set_defaults(f=cmd_render)
    x = s.add_parser("opsin"); x.add_argument("name"); x.set_defaults(f=cmd_opsin)
    x = s.add_parser("check"); x.add_argument("smiles"); x.add_argument("--hrms"); x.add_argument("--shifts")
    x.add_argument("--drawn"); x.set_defaults(f=cmd_check)
    x = s.add_parser("lookup"); x.add_argument("name"); x.set_defaults(f=cmd_lookup)
    x = s.add_parser("row"); x.add_argument("pkg"); x.add_argument("idx", type=int)
    x.add_argument("action", choices=["keep", "structure_correction", "replace_list", "remove_peaks", "add_peaks", "drop"])
    for k in ("--value", "--label", "--page", "--name", "--hrms", "--evidence", "--conf"):
        x.add_argument(k)
    x.set_defaults(f=cmd_row)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
