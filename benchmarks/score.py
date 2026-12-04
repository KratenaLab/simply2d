"""Scoring rules shared by every benchmark script.

13C, unassigned lists (OL500): the predicted shifts are averaged over each carbon environment (RDKit canonical ranks
without tie-breaking, stereochemistry kept). Each printed line is matched to one environment by the Hungarian
algorithm; a line printed as a range costs nothing inside it. MAE over the matched lines.
13C, assigned lists (NP400): each carbon against its own assigned shift.
1H (OL500-1H): each carbon's mean H prediction is repeated once per attached H; every printed signal is repeated
once per integrated H; Hungarian matching, a printed range costs nothing inside it; C-H only.
Failure rule: a prediction outside -50...350 ppm (13C) or -5...20 ppm (1H) counts as a failure for that compound.
Comparisons: paired over the compounds both models scored; 95 % interval from 2,000 bootstrap resamples over
compounds, seed 0, one stream per comparison; compounds are taken in order of their id, so the interval does not depend
on the order of any file.
"""
import json

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

C13_RANGE = (-50.0, 350.0)
H1_RANGE = (-5.0, 20.0)


def environments(mol, split=()):
    """carbon environments as lists of atom indices; carbons in `split` (printed as separate lines although RDKit
    counts them as one environment) are their own environment"""
    rank = np.asarray(Chem.CanonicalRankAtoms(mol, breakTies=False))
    env = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "C" and a.GetIdx() not in split:
            env.setdefault(int(rank[a.GetIdx()]), []).append(a.GetIdx())
    return list(env.values()) + [[i] for i in sorted(split)]


def parse_lines(text):
    """'171.2;128.4..128.9;...' -> printed lines; 'lo..hi' is a printed range"""
    out = []
    for tok in text.split(";"):
        if ".." in tok:
            lo, hi = map(float, tok.split(".."))
            out.append((lo, hi))
        else:
            v = float(tok)
            out.append((v, v))
    return out


def score_lines(lines, groups, pred):
    """assignment-free MAE: printed lines [(lo, hi)] against the mean prediction of each group of atoms"""
    lo = np.array([l for l, _ in lines]); hi = np.array([h for _, h in lines])
    pv = np.array([float(np.mean([pred[i] for i in g])) for g in groups])
    cost = np.maximum(0, np.maximum(lo[:, None] - pv[None, :], pv[None, :] - hi[:, None]))
    # absolute errors can tie between a crossed and an order-preserving pairing; a negligible squared term picks the
    # order-preserving one (lower line to lower prediction); it changes no score by more than 1e-6 ppm
    tb = 1e-9 * (((lo + hi) / 2)[:, None] - pv[None, :]) ** 2
    ri, ci = linear_sum_assignment(cost + tb)
    return float(cost[ri, ci].mean())


def score_c13(smiles, lines, pred, split=()):
    """OL500 13C score of one compound; pred = {atom index: ppm}. None if a carbon is missing or out of range."""
    mol = Chem.MolFromSmiles(smiles)
    carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"]
    if any(pred.get(i) is None or not C13_RANGE[0] <= pred[i] <= C13_RANGE[1] for i in carbons):
        return None
    return score_lines(lines, environments(mol, set(split)), pred)


def score_peaks(lines, peaks):
    """assignment-free MAE for a model that predicts a peak list without atoms"""
    return score_lines(lines, [[k] for k in range(len(peaks))], dict(enumerate(peaks)))


def score_per_atom(assigned, pred):
    """NP400 per-atom MAE; assigned = {atom index: ppm}. None if an assigned carbon is missing or out of range."""
    if any(pred.get(i) is None or not C13_RANGE[0] <= pred[i] <= C13_RANGE[1] for i in assigned):
        return None
    return float(np.mean([abs(pred[i] - x) for i, x in assigned.items()]))


def score_h1(smiles, signals, pred):
    """OL500-1H score; signals = [{'lo','hi','nH'}], pred = {carbon atom index: mean H shift}"""
    mol = Chem.MolFromSmiles(smiles)
    nh = {a.GetIdx(): a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetSymbol() == "C" and a.GetTotalNumHs()}
    if not nh or any(pred.get(i) is None or not H1_RANGE[0] <= pred[i] <= H1_RANGE[1] for i in nh):
        return None
    hp = np.array([pred[i] for i, n in nh.items() for _ in range(n)])
    obs = [(s["lo"], s["hi"]) for s in signals for _ in range(max(int(round(s["nH"] or 1)), 1))]
    lo = np.array([o[0] for o in obs])[:, None]; hi = np.array([o[1] for o in obs])[:, None]
    cost = np.where((hp[None, :] >= lo) & (hp[None, :] <= hi), 0.0, np.minimum(np.abs(hp[None, :] - lo), np.abs(hp[None, :] - hi)))
    ri, ci = linear_sum_assignment(cost)
    return float(cost[ri, ci].mean())


def paired(a, b, n=2000, seed=0):
    """a, b: pandas Series of per-compound MAE. Returns n, mean a, mean b, Δ = a - b, 95 % CI, share where a > b."""
    j = sorted(a.dropna().index.intersection(b.dropna().index))
    d = (a[j] - b[j]).to_numpy()
    bs = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(j), a=float(a[j].mean()), b=float(b[j].mean()), delta=float(d.mean()), lo=float(lo), hi=float(hi),
                worse=float((d > 0).mean()))


def fmt_delta(p, digits=3):
    f = f"{{:+.{digits}f}}"
    star = "*" if p["lo"] > 0 or p["hi"] < 0 else ""
    return f"{f.format(p['delta'])} [{f.format(p['lo'])}, {f.format(p['hi'])}]{star}"


def load_predictions(path):
    """data/predictions/<set>/<model>.jsonl -> {compound id: record}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out
