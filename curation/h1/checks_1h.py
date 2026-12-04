"""1H step 2: model-free checks on the as-mined NMRexp 1H records (SI S2.1, Table S2.1 step 2).

The records already passed NMRexp's integral rule (H count - exchangeable H <= integral sum <= H count), so integral
vs formula is not re-checked. Each check writes a flag with a proposed action; build_patches_1h.py turns the flags into
patch rows by the curation rules.

  impossible_high   a line > 20 ppm (no diamagnetic 1H shift goes there; a 13C value or a lost decimal point)
  high_no_exch      a line 14-20 ppm in a molecule without exchangeable H (chelated enol / H-bonded OH / NH are the
                    only owners of that region)
  enol_tautomer     the same, but the drawing has a 1,3-dicarbonyl with an sp3 CH/CH2 between: drawn keto, measured
                    as the chelated enol (OH 14-18, vinyl CH ~6). Real data, wrong tautomer -> review, not drop
  impossible_low    a line < -1 ppm in a molecule with no metal, B, Si/Ge/Sn and no macrocycle (ring >= 14 atoms:
                    porphyrin inner NH, annulenes)
  shared_list_paper one peak list (>= 4 lines) on two structures of different connectivity in the same paper:
                    ownership not established (the 13C rule); stereoisomers may share a list and are not flagged
  shared_list_cross the same list on different connectivity in different papers: info only, for the model screen
  replicate         >= 3 records of the same connectivity, solvent and isotope labels from >= 3 papers: this record's
                    distance to the others (1-Wasserstein between the integral-weighted line distributions, ppm) is
                    > 0.30 while the others agree within 0.10 among themselves AND are at least two distinct lists
                    (one list copied into follow-up papers is one source, not a majority)
  paper_offset      info: a paper with >= 3 replicate-checked records whose signed offsets agree (|median| >= 0.15,
                    all the same sign), a referencing-error candidate

Out (in --out): h1_flags.csv (rid, check, detail, proposed, doi, cansmi, solvent, shifts, integrals),
h1_flags_report.txt.
usage: python checks_1h.py --records h1_records.csv --out <dir> [--procs 4]
"""
import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simply2d"))
from solvents import normalize  # noqa: E402

SRC = OUT = None
PROCS = 4
# atoms that legitimately put a 1H line below -1 ppm (hydrides, metal/metalloid shielding)
SHIELDERS = {1: False} | {z: True for z in (3, 5, 11, 12, 13, 14, 19, 31, 32, 49, 50, 51, 81, 82, 83)} | \
    {z: True for z in range(21, 31)} | {z: True for z in range(39, 49)} | {z: True for z in range(57, 81)} | \
    {z: True for z in range(89, 93)}


DICARB = Chem.MolFromSmarts("[CX3](=O)[CX4;H1,H2][CX3](=O)")


def is_dicarbonyl(smi):
    m = Chem.MolFromSmiles(smi)
    return m is not None and m.HasSubstructMatch(DICARB)


def conn_key(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None


def low_ok(smi):
    """a line below -1 ppm is possible: metal / B / Si-type atom present, or a macrocycle (ring >= 14 atoms)"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return True
    if any(SHIELDERS.get(a.GetAtomicNum(), False) for a in m.GetAtoms()):
        return True
    return any(len(r) >= 14 for r in m.GetRingInfo().AtomRings())


def w1(a, wa, b, wb):
    """1-Wasserstein distance between two weighted point sets on a line (weights normalised to 1)"""
    xs = np.concatenate([a, b])
    order = np.argsort(xs)
    xs = xs[order]
    w = np.concatenate([wa / wa.sum(), -wb / wb.sum()])[order]
    cdf = np.cumsum(w)[:-1]
    return float(np.sum(np.abs(cdf) * np.diff(xs)))


def main():
    global SRC, OUT, PROCS
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    SRC, OUT, PROCS = a.records, a.out, a.procs
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(SRC, usecols=["doi", "cansmi", "solvent", "shifts", "integrals", "n_h_exch"], low_memory=False)
    d["rid"] = np.arange(len(d))
    L = [np.array([float(x) for x in s.split(";")]) for s in d.shifts.astype(str)]
    # a missing integral (a few records) weighs 1 H
    W = [np.array([float(x) if x.strip() else 1.0 for x in s.split(";")]) for s in d.integrals.astype(str)]
    flags = []

    def flag(i, check, detail, proposed):
        flags.append((int(i), check, detail, proposed))

    # ---- out-of-range lines
    low_idx = []
    for i, (x, ex, smi) in enumerate(zip(L, d.n_h_exch, d.cansmi)):
        if (x > 20).any():
            flag(i, "impossible_high", ";".join(f"{v:g}" for v in x[x > 20]), "drop_record")
        elif ((x > 14) & (x <= 20)).any() and ex == 0:
            hi = ";".join(f"{v:g}" for v in x[x > 14])
            if is_dicarbonyl(smi):
                flag(i, "enol_tautomer", hi, "review")
            else:
                flag(i, "high_no_exch", hi, "drop_record")
        if (x < -1).any():
            low_idx.append(i)
    with Pool(PROCS) as pool:
        ok = pool.map(low_ok, [d.cansmi.iat[i] for i in low_idx], chunksize=64)
    for i, o in zip(low_idx, ok):
        if not o:
            flag(i, "impossible_low", ";".join(f"{v:g}" for v in L[i][L[i] < -1]), "drop_record")
    print(f"range checks done: {len(flags)} flags", flush=True)

    # ---- connectivity keys
    uniq = d.cansmi.unique().tolist()
    with Pool(PROCS) as pool:
        keys = dict(zip(uniq, pool.map(conn_key, uniq, chunksize=512)))
    d["key"] = d.cansmi.map(keys)
    print(f"connectivity keys: {d.key.nunique():,} for {len(uniq):,} structures", flush=True)

    # ---- shared lists (>= 4 lines)
    sh = d[d.shifts.astype(str).str.count(";") >= 3]
    for s, g in sh.groupby("shifts"):
        if g.key.nunique() < 2:
            continue
        for doi, gp in g.groupby("doi"):
            if gp.key.nunique() >= 2:
                for i in gp.rid:
                    flag(i, "shared_list_paper", f"same list on {gp.key.nunique()} structures in this paper", "drop_record")
        if g.doi.nunique() >= 2:
            for i in g.rid:
                flag(i, "shared_list_cross", f"same list on {g.key.nunique()} structures across {g.doi.nunique()} papers",
                     "info")
    print(f"shared lists done: {len(flags)} flags", flush=True)

    # ---- replicates (same connectivity, same solvent, >= 3 records)
    d["solv"] = d.solvent.map(normalize)
    # isotopologues share the connectivity key (OCD3 vs OCH3): replicate groups also split on the isotope labels
    d["iso"] = d.cansmi.str.findall(r"\[\d+[A-Z][a-z]?").map(lambda v: ",".join(sorted(v)))
    off = defaultdict(list)
    n_groups = 0
    for (k, sv, _), g in d[d.key.notna()].groupby(["key", "solv", "iso"]):
        if len(g) < 3 or g.doi.nunique() < 3:
            continue
        n_groups += 1
        ids = g.rid.to_numpy()
        n = len(ids)
        D = np.zeros((n, n))
        S = np.zeros((n, n))
        for a in range(n):
            for b in range(a + 1, n):
                D[a, b] = D[b, a] = w1(L[ids[a]], W[ids[a]], L[ids[b]], W[ids[b]])
                ma = np.average(L[ids[a]], weights=W[ids[a]])
                mb = np.average(L[ids[b]], weights=W[ids[b]])
                S[a, b], S[b, a] = ma - mb, mb - ma
        for a in range(n):
            others = [b for b in range(n) if b != a]
            mine = np.median(D[a, others])
            sub = D[np.ix_(others, others)]
            agree = np.median(sub[np.triu_indices(len(others), 1)])
            distinct = len({d.shifts.iat[ids[b]] for b in others})
            if mine > 0.30 and agree < 0.10 and distinct >= 2:
                flag(ids[a], "replicate", f"W1 to {len(others)} replicates {mine:.2f} ppm (they agree within {agree:.2f})",
                     "drop_record")
            if agree < 0.10 and distinct >= 2:
                off[d.doi.iat[ids[a]]].append(float(np.median(S[a, others])))
    for doi, v in off.items():
        v = np.array(v)
        if len(v) >= 3 and abs(np.median(v)) >= 0.15 and (np.all(v > 0) or np.all(v < 0)):
            for i in d.rid[d.doi == doi]:
                flag(i, "paper_offset", f"{len(v)} replicate-checked records offset by median {np.median(v):+.2f} ppm", "info")
    print(f"replicates done ({n_groups:,} groups): {len(flags)} flags", flush=True)

    F = pd.DataFrame(flags, columns=["rid", "check", "detail", "proposed"])
    F = F.merge(d[["rid", "doi", "cansmi", "solvent", "shifts", "integrals"]], on="rid")
    F.to_csv(OUT / "h1_flags.csv", index=False)
    rep = [f"source {SRC.name}: {len(d):,} records, {d.doi.nunique():,} papers", "flags by check (records):"]
    for c, g in F.groupby("check"):
        rep.append(f"  {c}: {g.rid.nunique():,} records, {g.doi.nunique():,} papers, proposed {g.proposed.iat[0]}")
    drop = F[F.proposed == "drop_record"].rid.nunique()
    rep.append(f"records proposed for drop (any check): {drop:,} ({drop / len(d) * 100:.2f} %)")
    (OUT / "h1_flags_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
