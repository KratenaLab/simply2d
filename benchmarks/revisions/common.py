"""Shared helpers of the structure-revision scripts (SI S8): Simply2D predictions per solvent (cached) and the
assignment-free scorer of S8.1.2.

Scorer (S8.1.2): every printed line is matched to one carbon by the Hungarian algorithm (benchmarks/score.py,
score_lines). Each carbon keeps its own column, so a group of k topologically equivalent carbons can take k printed
lines; carbons without a printed line stay unmatched at no cost. With merge=True every carbon carries the mean
prediction of its topological class (RDKit canonical ranks without tie-breaking, chirality ignored); with merge=False
every carbon carries its own prediction. Simply2D gives equivalent carbons the same prediction up to rounding, so the
two agree to the printed precision on every case of S8.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "simply2d"))
from score import score_lines  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def canon(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m) if m is not None else ""


def lines_of(text):
    """'208.8;207.3;...' -> [208.8, 207.3, ...] (every printed line, as printed)"""
    return [float(t) for t in str(text).split(";") if t.strip()]


def predict_all(ckpt, by_solvent, work, device="cpu", procs=4):
    """by_solvent: {solvent as reported: [smiles]} -> {(solvent, smiles): np.array, one value per heavy atom in the
    atom order of RDKit MolFromSmiles(smiles)}. One graph store and one prediction file per solvent under `work`; an
    existing prediction file is reused."""
    import torch
    import predict as P
    torch.set_num_threads(procs)
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    out = {}
    for solv, smis in sorted(by_solvent.items()):
        smis = sorted({s for s in smis if s and Chem.MolFromSmiles(s) is not None})
        tag = re.sub(r"\W", "", solv.lower()) or "unknown"
        pf = work / f"pred_{tag}.json"
        cache = json.load(open(pf)) if pf.exists() else {}
        if not set(smis) <= set(cache):
            print(f"  predicting {len(smis)} structures in {solv or 'unknown solvent'}", flush=True)
            st = P.build_store(smis, {s: solv for s in smis}, work / f"store_{tag}_{len(smis)}", procs=procs)
            r = P.predict(Path(ckpt), st, device)
            cache = {s: [float(x) for x in v["c13"]] for s, v in r.items()}
            json.dump(cache, open(pf, "w"))
        for s in smis:
            if s in cache:
                out[(solv, s)] = np.asarray(cache[s])
    return out


def classes(mol):
    rk = Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False)
    cl = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "C":
            cl.setdefault(rk[a.GetIdx()], []).append(a.GetIdx())
    return cl


def fit(smiles, lines, pred, merge=True, tiebreak=True, pins=None):
    """assignment-free MAE of a printed list on a structure; returns (MAE, [(line index, atom, prediction)]).
    The MAE is score.score_lines. The returned pairing is the same matching; tiebreak=False takes scipy's pairing of
    the plain absolute errors (the per-line tables of S8.2), and pins {line value: atom} then moves near-degenerate
    lines onto the authors' carbon (display only, the MAE is unchanged)."""
    from scipy.optimize import linear_sum_assignment
    m = Chem.MolFromSmiles(smiles)
    if merge:
        cols = [(a, c) for c in classes(m).values() for a in c]
    else:
        cols = [(a.GetIdx(), [a.GetIdx()]) for a in m.GetAtoms() if a.GetSymbol() == "C"]
    pv = np.array([float(np.mean([pred[i] for i in g])) for _, g in cols])
    mae = score_lines([(x, x) for x in lines], [g for _, g in cols], dict(enumerate(pred)))
    # the same matching, returned for the per-line tables (score_lines returns the mean only)
    lo = np.array(lines)
    cost = np.abs(lo[:, None] - pv[None, :]) + (1e-9 * (lo[:, None] - pv[None, :]) ** 2 if tiebreak else 0)
    ri, ci = linear_sum_assignment(cost)
    pairs = {cols[j][0]: int(i) for i, j in zip(ri, ci)}
    for val, atom in (pins or {}).items():
        i = lines.index(val)
        cur = next(a for a, k in pairs.items() if k == i)
        if cur != atom:
            pairs[cur], pairs[atom] = pairs[atom], i
    pv_of = {a: float(np.mean([pred[k] for k in g])) for a, g in cols}
    return mae, sorted((i, a, pv_of[a]) for a, i in pairs.items())


def conn_key(m):
    try:
        k = Chem.MolToInchiKey(m)
        if k:
            return k[:14]
    except Exception:
        pass
    return Chem.MolToSmiles(m, isomericSmiles=False)


def seen(smiles, sources):
    """structures whose connectivity key (InChIKey first block) occurs in any source; sources = ["file.csv:column"].
    Only source rows whose SMILES length lies within 40 characters of the targets' lengths are parsed."""
    import pandas as pd
    want = {}
    for s in smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            want.setdefault(conn_key(m), []).append(s)
    lens = {len(s) for s in smiles if s}
    lo, hi = min(lens) - 40, max(lens) + 40
    hit = set()
    for spec in sources:
        f, col = spec.rsplit(":", 1) if ":" in spec[2:] else (spec, None)
        df = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=[col] if col else None)
        col = col or df.columns[0]
        cand = df[col][df[col].str.len().between(lo, hi)]
        print(f"  overlap: {Path(f).name}: {len(cand):,} candidate rows", flush=True)
        for i, s in enumerate(cand):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                k = conn_key(m)
                if k in want:
                    hit.update(want[k])
            if i and i % 200000 == 0:
                print(f"    {i:,}", flush=True)
    return hit


def rank_paired(a, b):
    """two printed lists paired by rank (both sorted): mean and max |difference| over min(len) lines"""
    a, b = sorted(a, reverse=True), sorted(b, reverse=True)
    d = [abs(x - y) for x, y in zip(a, b)]
    return float(np.mean(d)), float(np.max(d))
