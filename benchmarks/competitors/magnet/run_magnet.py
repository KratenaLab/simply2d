"""MagNET (github.com/ekwan/MagNET; weights ekwan16/MagNET on Hugging Face) 13C and 1H on a set of compounds.

Domain: elements H C N O F Cl S and one of MagNET's calibrated solvents; other compounds are not predicted.
Geometry: DP5q's embedding (10 ETKDG conformers, randomSeed 0xF00D, random coordinates, prune RMSD 0.125), MMFF94s
minimisation, the 3 lowest conformers within 10 kJ/mol re-optimised with AIMNet2 (aimnet 0.2.5, ASE LBFGS,
fmax 0.01 eV/A, 500 steps); the lowest AIMNet2 energy is kept.
Prediction: magnet.predict_shifts with the paper's solvent scaling. 13C: one shift per carbon. 1H: each H is assigned to
its nearest heavy atom and the H shifts are averaged per carbon.

Three stages (the geometry stage runs in an environment with aimnet, the prediction stage in MagNET's own environment):
  python run_magnet.py inputs  <compounds.csv> <outdir>            columns id, smiles, solvent -> <outdir>/inputs.csv
  python run_magnet.py geom    <outdir> [--workers 6] [--cap 300]  -> <outdir>/geom/<i>.npz
  python run_magnet.py predict <outdir> [--nucleus 13C|1H]         run with cwd = MagNET repository
                                                                    -> <outdir>/magnet_13C.json or magnet_1H.json,
                                                                       {i: {"smiles": ..., "13C" or "1H": {heavy atom: ppm}}}
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutTimeout
from pathlib import Path

import numpy as np
import pandas as pd

MAGNET_EL = {1, 6, 7, 8, 9, 16, 17}
NCONF, E_WINDOW_KJ, RMS_PRE, NOPT = 10, 10.0, 0.125, 3
SOLV = {"cdcl3": "chloroform", "chloroform": "chloroform", "cd3od": "methanol", "methanol": "methanol",
        "meod": "methanol", "dmso": "dimethylsulfoxide", "dmso-d6": "dimethylsulfoxide", "(cd3)2so": "dimethylsulfoxide",
        "acetone": "acetone", "acetone-d6": "acetone", "(cd3)2co": "acetone", "cd3cocd3": "acetone",
        "c6d6": "benzene", "benzene": "benzene", "cd2cl2": "dichloromethane", "dichloromethane": "dichloromethane",
        "cd3cn": "acetonitrile", "acetonitrile": "acetonitrile", "d2o": "water", "water": "water",
        "thf-d8": "tetrahydrofuran", "thf": "tetrahydrofuran", "toluene-d8": "toluene", "toluene": "toluene"}
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def solvent_key(s):
    """benchmark solvent -> MagNET solvent name, None if MagNET has no calibration for it"""
    if not isinstance(s, str):
        return None
    k = s.translate(SUB).strip().lower().replace(" ", "")
    return SOLV.get(k) or SOLV.get(k.split(",")[0]) or next((v for kk, v in SOLV.items() if kk in k), None)


def inputs(csv, outdir):
    from rdkit import Chem
    o = Path(outdir); (o / "geom").mkdir(parents=True, exist_ok=True)
    B = pd.read_csv(csv, dtype=str, keep_default_na=False)
    rows = []
    for i, r in enumerate(B.itertuples()):
        m = Chem.MolFromSmiles(r.smiles)
        el_ok = m is not None and all(a.GetAtomicNum() in MAGNET_EL for a in Chem.AddHs(m).GetAtoms())
        sv = solvent_key(r.solvent)
        rows.append(dict(idx=i, id=r.id, smiles=r.smiles, solvent_raw=r.solvent, solvent=sv, scorable=bool(el_ok and sv)))
    T = pd.DataFrame(rows); T.to_csv(o / "inputs.csv", index=False)
    print(f"{len(T)} compounds; in MagNET's domain {int(T.scorable.sum())}", flush=True)


def _confs(smi):
    """DP5q's embedding and MMFF94s step; the NOPT lowest conformers within E_WINDOW_KJ"""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    ids = list(AllChem.EmbedMultipleConfs(m, numConfs=NCONF, randomSeed=0xF00D, useRandomCoords=True, pruneRmsThresh=RMS_PRE))
    if not ids:
        return None
    prop = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    if prop is None:
        return None
    E = []
    for c in ids:
        ff = AllChem.MMFFGetMoleculeForceField(m, prop, confId=c)
        ff.Minimize(maxIts=2000)
        E.append(ff.CalcEnergy() * 4.184)
    E = np.array(E)
    order = [ids[i] for i in np.argsort(E) if E[i] - E.min() <= E_WINDOW_KJ][:NOPT]
    Z = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
    return Z, [m.GetConformer(c).GetPositions() for c in order], Chem.GetFormalCharge(m)


def geom(outdir, workers=6, cap=300):
    import torch
    torch.set_num_threads(6)
    from ase import Atoms
    from ase.optimize import LBFGS
    from aimnet.calculators.aimnet2ase import AIMNet2ASE
    o = Path(outdir) / "geom"
    T = pd.read_csv(Path(outdir) / "inputs.csv")
    todo = [(r.idx, r.smiles, r.solvent) for r in T[T.scorable].itertuples() if not (o / f"{r.idx}.npz").exists()]
    print(f"geometries to compute {len(todo)}", flush=True)
    calcs, t0 = {}, time.time()
    with ProcessPoolExecutor(workers) as pool:
        futs = [(i, smi, sv, pool.submit(_confs, smi)) for i, smi, sv in todo]
        for n, (i, smi, sv, f) in enumerate(futs):
            try:
                r = f.result(timeout=cap)
            except (FutTimeout, Exception) as e:
                print(f"  {i}: conformers failed ({type(e).__name__})", flush=True)
                continue
            if r is None:
                print(f"  {i}: no conformer", flush=True)
                continue
            Z, Xs, q = r
            calc = calcs.setdefault(q, AIMNet2ASE("aimnet2", charge=q))
            best = None
            for X in Xs:
                at = Atoms(numbers=Z, positions=X)
                at.calc = calc
                try:
                    LBFGS(at, logfile=None).run(fmax=0.01, steps=500)
                    e = float(at.get_potential_energy())
                except Exception as ex:
                    print(f"  {i}: AIMNet2 failed ({type(ex).__name__})", flush=True)
                    continue
                if best is None or e < best[0]:
                    best = (e, at.get_positions().copy())
            if best is not None:
                np.savez(o / f"{i}.npz", Z=Z, X=best[1], E=best[0], solvent=sv, smiles=smi)
            el = (time.time() - t0) / 60
            print(f"  {n + 1}/{len(futs)} [{el:.1f} min, ~{el / (n + 1) * (len(futs) - n - 1):.0f} min left]", flush=True)
    print(f"geometries now: {len(list(o.glob('*.npz')))}", flush=True)


def predict(outdir, nucleus="13C", chunk=8, max_graphs=16):
    import os
    import torch
    torch.set_num_threads(12)
    sys.path.insert(0, os.getcwd())                       # run with cwd = MagNET repository (package + checkpoints)
    import magnet
    import magnet.inference as I
    d = list(I.predict_shieldings_batch.__defaults__)
    d[-1] = max_graphs                                    # graphs per forward pass: memory only, not the answer
    I.predict_shieldings_batch.__defaults__ = tuple(d)
    out_f = Path(outdir) / f"magnet_{nucleus}.json"
    recs = [(int(p.stem), np.load(p, allow_pickle=False)) for p in sorted((Path(outdir) / "geom").glob("*.npz"), key=lambda p: int(p.stem))]
    res, t0, n_done = {}, time.time(), 0
    for sv in sorted({str(r["solvent"]) for _, r in recs}):
        rs = [(i, r) for i, r in recs if str(r["solvent"]) == sv]
        for k in range(0, len(rs), chunk):
            part = rs[k:k + chunk]
            S = magnet.predict_shifts([r["Z"] for _, r in part], [r["X"].astype(float) for _, r in part], solvent=sv,
                                      device="cuda" if torch.cuda.is_available() else "cpu")
            for (i, r), s in zip(part, S):
                Z, X = r["Z"], r["X"].astype(float)
                if nucleus == "13C":
                    v = {str(int(a)): float(s[a]) for a in np.nonzero(Z == 6)[0]}
                else:
                    heavy = np.nonzero(Z > 1)[0]; acc = {}
                    for h in np.nonzero(Z == 1)[0]:
                        j = heavy[np.argmin(np.linalg.norm(X[heavy] - X[h], axis=1))]
                        if Z[j] == 6: acc.setdefault(int(j), []).append(float(s[h]))
                    v = {str(j): float(np.mean(x)) for j, x in acc.items()}
                res[str(i)] = {"smiles": str(r["smiles"]), nucleus: v}
            n_done += len(part); el = (time.time() - t0) / 60
            print(f"{time.strftime('%H:%M:%S')} {sv} {min(k + chunk, len(rs))}/{len(rs)}; total {n_done}/{len(recs)}; "
                  f"{el:.1f} min, ~{el / n_done * (len(recs) - n_done):.0f} min left", flush=True)
    json.dump(res, open(out_f, "w"))
    print(f"{len(res)} molecules -> {out_f}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    if a[0] == "inputs":
        inputs(a[1], a[2])
    elif a[0] == "geom":
        geom(a[1], workers=int(opt("--workers", 6)), cap=int(opt("--cap", 300)))
    elif a[0] == "predict":
        predict(a[1], nucleus=opt("--nucleus", "13C"))
