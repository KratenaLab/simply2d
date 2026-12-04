"""Map every model's raw prediction files onto the benchmark compounds.

Each tool writes its own format and indexes atoms in its own SMILES. This script finds the benchmark compound in each
raw file by canonical SMILES, maps atom indices onto the benchmark SMILES by substructure isomorphism (chirality
first), and writes one file per model and benchmark:

  <data>/predictions/<set>/<model>.jsonl     one line per compound:
      {"id": ..., "c13": {atom: ppm}}          13C, every carbon the model predicted (out-of-range values dropped)
      {"id": ..., "h1": {carbon atom: ppm}}    1H, mean H shift per carbon
      {"id": ..., "peaks": [ppm, ...]}         models that predict a peak list without atoms (PRISM)

Raw formats (the "format" field of the sources file):
  json      {smiles: {"13C" or "1H": {atom: ppm}}} or {smiles: {atom: ppm}}; keys starting with "_" are metadata
  keyed     {key: {"smiles": ..., "13C" or "1H": {atom: ppm}}}
  jsonl     one {"smiles": ..., "13C" or "1H": {atom: ppm}} per line
  pkl       {smiles: {"c13": [ppm per atom], "h1": [ppm per atom]}} (Simply2D checkpoints)
  prism     CSV with columns smiles, NMR_processed_13C (peak tuples)

usage: python collect_predictions.py <sources.json> <data folder>
sources.json: [{"set": "OL500", "model": "CSP5", "nucleus": "13C", "format": "json", "files": [...]}, ...]
"""
import ast
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from score import C13_RANGE, H1_RANGE

RDLogger.DisableLog("rdApp.*")
SETS = {"OL500": ("benchmarks/OL500_13C.csv", "id"), "OL500_1H": ("benchmarks/OL500_1H.csv", "id"), "NP400": ("benchmarks/NP400.csv", "id")}


def canon(smiles):
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m) if m is not None else None


def read_raw(fmt, files, nucleus):
    """-> {canonical SMILES: (source SMILES, {atom: ppm} or [ppm per atom] or peak array)}"""
    key = {"13C": "13C", "1H": "1H"}[nucleus]; pk = {"13C": "c13", "1H": "h1"}[nucleus]
    d = {}
    for f in files:
        f = Path(f)
        if not f.exists():
            raise FileNotFoundError(f)
        if fmt == "json":
            for s, v in json.load(open(f, encoding="utf-8")).items():
                if s.startswith("_") or not isinstance(v, dict): continue
                v = v.get(key, v if all(str(k).isdigit() for k in v) else None)
                if v: d[s] = v
        elif fmt == "keyed":
            for v in json.load(open(f, encoding="utf-8")).values():
                if isinstance(v, dict) and v.get(key) and v.get("smiles"): d[v["smiles"]] = v[key]
        elif fmt == "jsonl":
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    v = json.loads(line)
                    if v.get(key): d[v["smiles"]] = v[key]
        elif fmt == "pkl":
            for s, v in pickle.load(open(f, "rb")).items():
                if pk in v: d[s] = [float(x) for x in v[pk]]
        elif fmt == "prism":
            P = pd.read_csv(f)
            for s, t in zip(P.smiles, P.NMR_processed_13C):
                try:
                    v = np.array([float(x[0]) for x in ast.literal_eval(t) if x and x[0] is not None], float)
                except (ValueError, SyntaxError, TypeError):
                    continue
                if len(v) and C13_RANGE[0] <= v.min() and v.max() <= C13_RANGE[1]: d[s] = v
        else:
            raise ValueError(fmt)
    return {canon(s): (s, v) for s, v in d.items() if canon(s)}


def heavy_atom_values(src_smiles, v):
    """values indexed on explicit-H atoms (some 1H tools) -> mean per heavy atom"""
    m = Chem.MolFromSmiles(src_smiles)
    if isinstance(v, list) or all(int(k) < m.GetNumAtoms() for k in v):
        return v
    mh = Chem.AddHs(m); acc = {}
    for k, x in v.items():
        a = mh.GetAtomWithIdx(int(k))
        j = a.GetNeighbors()[0].GetIdx() if a.GetAtomicNum() == 1 else a.GetIdx()
        acc.setdefault(j, []).append(float(x))
    return {str(j): float(np.mean(x)) for j, x in acc.items()}


def map_atoms(bench_smiles, src_smiles, v, lo, hi):
    """{benchmark carbon atom: ppm}; atoms the model did not predict, or predicted out of range, are left out"""
    mb, ms = Chem.MolFromSmiles(bench_smiles), Chem.MolFromSmiles(src_smiles)
    mt = ms.GetSubstructMatch(mb, useChirality=True) or ms.GetSubstructMatch(mb)
    if len(mt) != mb.GetNumAtoms():
        return None
    out = {}
    for a in mb.GetAtoms():
        if a.GetSymbol() != "C": continue
        j = mt[a.GetIdx()]
        x = v[j] if isinstance(v, list) else v.get(str(j), v.get(j))
        if x is not None and lo <= float(x) <= hi:
            out[a.GetIdx()] = round(float(x), 6)
    return out


def main(sources, data):
    data = Path(data)
    groups = {}                                   # several entries for one model and set are read in order and merged
    for s in json.load(open(sources, encoding="utf-8")):
        groups.setdefault((s["set"], s["model"], s["nucleus"]), []).append(s)
    for entries in groups.values():
        s = entries[0]
        path, col = SETS[s["set"]]
        B = pd.read_csv(data / path, dtype=str, keep_default_na=False)
        raw = {}
        for e in entries:
            raw.update(read_raw(e["format"], e["files"], e["nucleus"]))
        lo, hi = C13_RANGE if s["nucleus"] == "13C" else H1_RANGE
        out = data / "predictions" / s["set"] / f"{s['model']}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(out, "w", encoding="utf-8") as f:
            for cid, smi in zip(B[col], B.smiles):
                hit = raw.get(canon(smi))
                if hit is None: continue
                if s["format"] == "prism":
                    rec = {"id": cid, "peaks": [round(float(x), 6) for x in hit[1]]}
                else:
                    v = heavy_atom_values(hit[0], hit[1]) if s["nucleus"] == "1H" else hit[1]
                    m = map_atoms(smi, hit[0], v, lo, hi)
                    if m is None: continue
                    rec = {"id": cid, "c13" if s["nucleus"] == "13C" else "h1": m}
                f.write(json.dumps(rec) + "\n"); n += 1
        print(f"{s['set']:9s} {s['model']:45s} {n:4d} compounds", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
