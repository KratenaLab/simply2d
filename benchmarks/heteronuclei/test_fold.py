"""Heteronucleus models on the test fold: Table S7.5, the Fig. 5B data, Table S7.6 and the per-nucleus notes of SI S7.5.

Every model is read from a prediction csv (smiles, rank, fold, y, pred; environment = canonical rank of the nucleus in
the store's SMILES, prediction = mean over symmetry-equivalent atoms) in <preds>/<nucleus>/<model>.csv:
  ours      the released model (13C-initialised 256/5 trunk, training/heteronuclei/train_het.py, configs/*_finetune)
  scratch   the same architecture from random weights (configs/*_scratch)
  lookup    sphere-code lookup from the store's train fold (lookup.py; carries the match radius)
  nmrnetpp  NMRNet++ retrained with its recipe on its training data minus our held-out molecules
  sdgnn     SDGNN retrained on our split (31P); nmrnet_all (NMRNet, released "All" weights) and lefshift (released
            fds-1000 model, C-F motifs only) for 19F
Pairing: the environments of the test fold (fold 2) that every model of the nucleus predicts; labels = our cleaned
labels (the y of ours.csv). Delta = model - ours with a 95 % CI from a paired bootstrap over environments (2,000
resamples; one generator, seed 0, drawn in the order of NUCLEI and MODELS below).

Also written: novel / analogue strata (lookup radius <= 2 / >= 3), the phosphorus classes of the 31P test fold, Table
S7.6 (P(III) ligand classes of single-P, neutral, three-coordinate P; with --p31_records also the split by source
corpus, molecules matched on the connectivity key), and every model on the other held-out folds (3 NMRNet++ test molecules, 4 nmrshiftdb2 hold-out, 5 Rao PFAS
hash test).

usage: python test_fold.py --preds data/heteronuclei/predictions --out het_test_fold.md [--p31_records p31_records_cleaned.csv]
       (writes het_test_fold.md and het_test_fold_fig5b.csv)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

NUCLEI = {"19F": 9, "31P": 15, "11B": 5, "29Si": 14}
MODELS = {"19F": ["lookup", "ours", "nmrnet_all", "nmrnetpp", "lefshift", "scratch"],
          "31P": ["lookup", "ours", "nmrnetpp", "sdgnn", "scratch"],
          "11B": ["lookup", "ours", "nmrnetpp", "scratch"],
          "29Si": ["lookup", "ours", "nmrnetpp", "scratch"]}
NAMES = {"ours": "Simply2D", "scratch": "from scratch", "lookup": "lookup", "nmrnetpp": "NMRNet++ (retrained)",
         "sdgnn": "SDGNN (retrained)", "nmrnet_all": "NMRNet (released)", "lefshift": "lefshift (released)", "sdgnn_released": "SDGNN (released)"}
FOLDS = {3: "NMRNet++ test molecules", 4: "nmrshiftdb2 hold-out", 5: "Rao PFAS hash test"}
METALS_OK = ("H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I")


def read(path, fold):
    d = pd.read_csv(path)
    d = d[d.fold == fold]
    return d


def paired(pdir, nuc, models, fold):
    """environments every model predicts in this fold; columns y (ours), one column per model, radius"""
    tabs = {m: read(pdir / nuc / f"{m}.csv", fold) for m in models if (pdir / nuc / f"{m}.csv").exists()}
    base = tabs["ours"][["smiles", "rank", "y"]]
    for m, d in tabs.items():
        cols = ["smiles", "rank", "pred"] + (["radius"] if m == "lookup" else [])
        base = base.merge(d[cols].rename(columns={"pred": m}), on=["smiles", "rank"], how="inner")
    return base, list(tabs)


def p_type(smi):
    """phosphorus class of a single-P molecule"""
    m = Chem.MolFromSmiles(smi)
    P = [a for a in m.GetAtoms() if a.GetAtomicNum() == 15]
    if len(P) != 1:
        return "multi-P"
    a = P[0]
    deg, q = a.GetDegree(), a.GetFormalCharge()
    dbl = [b for b in a.GetBonds() if b.GetBondTypeAsDouble() == 2]
    if any(n.GetSymbol() not in METALS_OK for n in a.GetNeighbors()):
        return "P–metal"
    if q == 1 and deg == 4 and not dbl:
        return "phosphonium"
    if dbl and deg == 4:
        partners = {b.GetOtherAtom(a).GetSymbol() for b in dbl}
        return "P=N" if "N" in partners else "P=C" if "C" in partners else "P(V)=O/S/Se"
    if deg == 3 and q == 0 and not dbl:
        return "P(III)"
    if deg in (5, 6):
        return "hypervalent P(V)"
    return "other"


def p3_class(smi):
    """Table S7.6: ligand class of single-P, neutral, three-coordinate (incl. H), singly bonded P; else None"""
    m = Chem.MolFromSmiles(smi)
    P = [a for a in m.GetAtoms() if a.GetAtomicNum() == 15]
    if len(P) != 1:
        return None
    a = P[0]
    if a.GetFormalCharge() != 0 or a.GetDegree() + a.GetTotalNumHs() != 3:
        return None
    if any(b.GetBondTypeAsDouble() != 1 for b in a.GetBonds()):
        return None
    nb = [x.GetSymbol() for x in a.GetNeighbors()]
    if any(s not in ("C", "N", "O", "S", "F", "Cl", "Br", "I") for s in nb):
        return "P(III)–other (metal/B/Si/...)"
    if a.GetTotalNumHs():
        return "primary / secondary phosphines"
    c, n, o = nb.count("C"), nb.count("N"), nb.count("O")
    if any(s in ("F", "Cl", "Br", "I") for s in nb):
        return "halophosphines"
    if c == 3:
        return "tertiary phosphines PR3"
    if o == 3:
        return "phosphites P(OR)3"
    if o >= 2 and n:
        return "phosphoramidites"
    if n:
        return "aminophosphines"
    if o:
        return "phosphonites / phosphinites"
    if "S" in nb:
        return "thiophosphines"
    return "P(III)–other (metal/B/Si/...)"


def ae(d, m):
    return (d[m] - d.y).abs()


def boot(dd, rng, n=2000):
    bs = dd[rng.integers(0, len(dd), (n, len(dd)))].mean(1)
    return f"{dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--p31_records", type=Path, default=None, help="cleaned 31P corpus (source column): Table S7.6 by corpus")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)
    md = ["# Heteronuclei on the test fold (fold 2; MAE in ppm; every model on the same environments)", ""]
    fig, t23, keep = [], [], {}
    for nuc in NUCLEI:
        d, models = paired(a.preds, nuc, MODELS[nuc], 2)
        keep[nuc] = d
        e0 = ae(d, "ours").to_numpy()
        md += [f"## {nuc}: {len(d):,} environments / {d.smiles.nunique():,} molecules", "",
               "| model | MAE | median | model - ours [95 % CI] |", "|---|---:|---:|---|"]
        cells = {}
        for m in models:
            e = ae(d, m).to_numpy()
            ci = boot(e - e0, rng)          # drawn for ours too, so that every nucleus consumes the same stream
            ci = "–" if m == "ours" else ci
            md.append(f"| {NAMES[m]} | {e.mean():.3f} | {np.median(e):.3f} | {ci} |")
            fig.append(dict(nucleus=nuc, model=m, n=len(d), mae=e.mean(), median=np.median(e), delta_ci=ci))
            cells[m] = f"{e.mean():.3f}" + (f" (med {np.median(e):.3f})" if m in ("ours", "scratch") else "") + \
                       ("" if m == "ours" else f"; {ci}")
        order = ["ours", "scratch", "nmrnetpp", "sdgnn", "nmrnet_all", "lefshift", "lookup"]
        t23.append({"nucleus (environments)": f"{nuc} ({len(d):,})", **{NAMES[m]: cells[m] for m in order if m in cells}})
        if "radius" not in d:
            md.append("")
            continue
        nov = d.radius <= 2
        md += ["", f"Strata (lookup radius): novel {int(nov.sum()):,} environments: ours {ae(d[nov], 'ours').mean():.2f} "
               f"vs lookup {ae(d[nov], 'lookup').mean():.2f}; analogue {int((~nov).sum()):,}: ours "
               f"{ae(d[~nov], 'ours').mean():.2f} vs lookup {ae(d[~nov], 'lookup').mean():.2f}", ""]
    md = md[:2] + ["## Table S7.5", "", pd.DataFrame(t23).fillna("–").to_markdown(index=False), ""] + md[2:]

    # 31P classes and Table S7.6 (paired with NMRNet++ and the scratch control)
    d = keep["31P"].copy()
    d["ptype"] = [p_type(s) for s in d.smiles]
    rows = []
    for k, g in d.groupby("ptype"):
        rows.append({"class": k, "n": len(g), **{NAMES[m]: round(ae(g, m).mean(), 1) for m in MODELS["31P"] if m in g}})
    md += ["## 31P test fold by phosphorus class (MAE)", "",
           pd.DataFrame(rows).sort_values("n", ascending=False).to_markdown(index=False), ""]
    d3, _ = paired(a.preds, "31P", ["ours", "nmrnetpp", "scratch"], 2)
    d3["cls"] = [p3_class(s) for s in d3.smiles]
    p3 = d3[d3.cls.notna()]
    rows = []
    order = ["tertiary phosphines PR3", "aminophosphines", "halophosphines", "phosphonites / phosphinites",
             "phosphites P(OR)3", "phosphoramidites", "primary / secondary phosphines", "thiophosphines",
             "P(III)–other (metal/B/Si/...)"]
    for k in order + ["all P(III)"]:
        g = p3 if k == "all P(III)" else p3[p3.cls == k]
        if len(g):
            rows.append({"class": k, "n": len(g), "ours": f"{ae(g, 'ours').mean():.2f} / {ae(g, 'ours').median():.2f}",
                         "NMRNet++ (retrained)": f"{ae(g, 'nmrnetpp').mean():.2f} / {ae(g, 'nmrnetpp').median():.2f}",
                         "from scratch": f"{ae(g, 'scratch').mean():.2f}"})
    md += ["## Table S7.6: P(III) ligand classes (MAE / median)", "", pd.DataFrame(rows).to_markdown(index=False), ""]
    if a.p31_records is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simply2d"))
        from build_store import conn_key
        rec = pd.read_csv(a.p31_records, usecols=["source", "conn_key"], low_memory=False)
        src = rec.groupby("conn_key").source.agg(lambda s: "+".join(sorted(set(s)))).to_dict()
        p3 = p3.assign(src=[src.get(conn_key(Chem.MolFromSmiles(s)), "?") for s in p3.smiles])
        md += ["P(III) by source corpus (ours vs NMRNet++; Δ = ours - NMRNet++):", ""]
        for s, g in p3.groupby("src"):
            dd = (ae(g, "ours") - ae(g, "nmrnetpp")).to_numpy()
            md.append(f"- {s}: {len(g)} environments, {ae(g, 'ours').mean():.2f} vs {ae(g, 'nmrnetpp').mean():.2f}; "
                      f"Δ {boot(dd, rng)}")
        md.append("")

    # the other held-out folds
    md += ["## Other held-out folds (paired within each row)", "", "| nucleus | fold | n | model: MAE (median) |", "|---|---|---:|---|"]
    for nuc in NUCLEI:
        for f, name in FOLDS.items():
            allm = [m for m in MODELS[nuc] + ["sdgnn_released"] if m != "lookup"]
            for group in (["ours"], ["ours", "nmrnetpp"], allm, ["ours", "scratch", "lookup"]):
                if not all((a.preds / nuc / f"{m}.csv").exists() for m in group):
                    continue
                d, models = paired(a.preds, nuc, group, f)
                if not len(d):
                    continue
                md.append(f"| {nuc} | {f} {name} | {len(d):,} | " + "; ".join(
                    f"{NAMES[m]} {ae(d, m).mean():.3f} ({ae(d, m).median():.3f})" for m in models) + " |")
    md.append("")
    a.out.write_text("\n".join(md), encoding="utf-8")
    pd.DataFrame(fig).to_csv(a.out.with_name(a.out.stem + "_fig5b.csv"), index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
