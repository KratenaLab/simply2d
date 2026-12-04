"""SI Table S6.3 (compounds not scored, per model) and the corpus coverage of the element domains (S6.4).

A compound is not scored for a model when the model returned no complete prediction for it (score.py). The reason is
read from the structure where the model's domain decides it (elements, size, solvent); every other failure (conformer
embedding, time limit, runtime error in the model's own code) has no prediction at all, and a prediction with a missing
or out-of-range carbon (failure rule, S3.4) is counted separately. The runner logs name the individual causes.

  python coverage.py <data folder> <scores folder> [--corpus <corpus records csv>]
  <scores folder>: the outputs of benchmarks/ol500.py and benchmarks/np400.py (ol500_scores.csv, np400_per_atom.csv)
  --corpus: share of the unique structures (column cansmi) outside each element domain; 4 worker processes
"""
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT / "benchmarks/competitors/magnet"))
from score import load_predictions  # noqa: E402
from run_magnet import solvent_key  # noqa: E402

RDLogger.DisableLog("rdApp.*")
RESPREDICT = {"H", "C", "N", "O", "F", "P", "S", "Cl"}          # its one-hot elements; <= 128 atoms incl. H
MACE_OFF = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}  # TL-AFE encodings
MAGNET = {"H", "C", "N", "O", "F", "Cl", "S"}
NO_MMFF = {"B", "Se"}                                            # no MMFF94 parameters (CASCADE 1.0, DP5q)


def domain(model, smiles, solvent):
    """reason a compound lies outside a model's domain, or None"""
    m = Chem.AddHs(Chem.MolFromSmiles(smiles)); el = {a.GetSymbol() for a in m.GetAtoms()}
    if model == "respredict":
        bad = sorted(el - RESPREDICT)
        if bad: return "element " + ",".join(bad)
        if m.GetNumAtoms() > 128: return "more than 128 atoms"
    if model == "tlafe" and el - MACE_OFF: return "element outside MACE-OFF " + ",".join(sorted(el - MACE_OFF))
    if model == "magnet":
        if el - MAGNET: return "element outside H C N O F Cl S"
        if solvent_key(solvent) is None: return "solvent not calibrated"
    if model in ("cascade1", "dp5q") and el & NO_MMFF: return "B or Se (no MMFF parameters)"
    return None


def table(data, scores, names):
    sets = {"OL500": (pd.read_csv(data / "benchmarks/OL500_13C.csv", dtype=str, keep_default_na=False),
                      pd.read_csv(scores / "ol500_scores.csv", index_col=0)),
            "NP400": (pd.read_csv(data / "benchmarks/NP400.csv", dtype=str, keep_default_na=False),
                      pd.read_csv(scores / "np400_per_atom.csv", index_col=0))}
    models = [m for m in names if m in sets["OL500"][1].columns and not m.startswith(("abl_", "h1", "round"))]
    L = ["# Table S6.3. Compounds not scored, per model", "",
         "| model | OL500 not scored | NP400 not scored | reasons (OL500; NP400) |", "|---|---:|---:|---|"]
    for mdl in models:
        cnt, why = {}, {}
        for st, (B, S) in sets.items():
            if mdl not in S.columns:                              # peak-set model: no per-atom NP400 score
                cnt[st], why[st] = None, "no atoms (lines matched only)"; continue
            P = load_predictions(data / "predictions" / st / f"{mdl}.jsonl")
            miss = B[B.id.isin(S.index[S[mdl].isna()])]
            c = Counter()
            for r in miss.itertuples():
                d = domain(mdl, r.smiles, r.solvent)
                c[d or ("prediction incomplete or out of range" if r.id in P else "no prediction (conformer, time limit or error)")] += 1
            cnt[st], why[st] = len(miss), ", ".join(f"{k} {v}" for k, v in c.most_common()) or "–"
        fmt = lambda v: "–" if v is None else str(v)
        L.append(f"| {names[mdl]} | {fmt(cnt['OL500'])} | {fmt(cnt['NP400'])} | {why['OL500']}; {why['NP400']} |")
    return "\n".join(L) + "\n"


def _corpus_row(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    mh = Chem.AddHs(m); el = {a.GetSymbol() for a in mh.GetAtoms()}
    return (bool(el - MAGNET), bool(el - RESPREDICT) or mh.GetNumAtoms() > 128, bool(el - MACE_OFF))


def corpus(path):
    smi = pd.read_csv(path, usecols=["cansmi"], dtype=str).cansmi.dropna().unique()
    print(f"{len(smi):,} unique structures", flush=True)
    out, n = [], 0
    with Pool(4) as p:
        for r in p.imap(_corpus_row, smi, chunksize=2000):
            out.append(r); n += 1
            if n % 200000 == 0: print(f"  {n:,}", flush=True)
    ok = [r for r in out if r is not None]
    for k, lab in enumerate(["MagNET (H C N O F Cl S, before its solvent limit)", "respredict (H C N O F P S Cl, <= 128 atoms)",
                             "TL-AFE (MACE-OFF elements)"]):
        print(f"outside the domain of {lab}: {sum(r[k] for r in ok) / len(smi):.1%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import json
    names = json.load(open(ROOT / "benchmarks/models.json", encoding="utf-8"))
    md = table(Path(sys.argv[1]), Path(sys.argv[2]), names)
    (Path(sys.argv[2]) / "coverage.md").write_text(md, encoding="utf-8"); print(md)
    if "--corpus" in sys.argv:
        corpus(sys.argv[sys.argv.index("--corpus") + 1])
