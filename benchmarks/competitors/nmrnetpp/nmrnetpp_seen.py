"""Which NMRNet++ 13C fold model trained on which molecule, so benchmark predictions can be out-of-fold.

Their 13C run (script/run_C.sh, split_mode cross_valid, cv_seed 42, 5 folds):
  labelled   = data/nmrshiftdb2/All/train.lmdb, rows without a selected C dropped (FilterDataset)
  unlabelled = data/ShiftDB-Lit/C/train.lmdb, same filter
  each filtered set: keys = np.random.permutation(n) under np.random.seed(42), cut into 5 contiguous
  folds of ceil(n/5) (FoldLMDBDataset.init_random_split); model f trains on every fold except f.
  valid.lmdb of each set is never trained on (nmrshiftdb2 benchmark test / ShiftDB-Lit 20 % test).

Molecules are matched on a skeleton key (all-single-bond graph with explicit H, canonical SMILES):
the nmrshiftdb2 lmdb carries no SMILES, so its rows are keyed from their coordinates (bonds by distance).
For each benchmark molecule: allowed = folds whose model never trained on it (any row of either set);
a molecule in no train.lmdb gets all five.

The lmdb rows are pickles from a download: read with an unpickler that admits only numpy and builtins.

Also prints the stereocentre / size / element distribution of ShiftDB-Lit C, to check which literature
filter the released data actually went through.

usage: python -I nmrnetpp_seen.py <unz data dir> <out.csv> <bench anchors_13c.csv> [...]
out.csv: smiles, bench, allowed (e.g. "0|3"), n_allowed, in_db2_train, in_lit_train, in_db2_valid, in_lit_valid
"""
import io
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

if os.environ.get("UNIMOL_VENDOR"):  # a trimmed copy of unimol_tools (package __init__ imports removed) and lmdb
    sys.path.insert(0, os.environ["UNIMOL_VENDOR"])
import lmdb  # noqa: E402
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "store"))

SAFE = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"), ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.numeric", "_frombuffer"), ("builtins", "list"), ("builtins", "dict"),
        ("builtins", "tuple"), ("builtins", "set"), ("builtins", "frozenset")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def read_lmdb(path):
    """Rows in LMDB cursor order (their LMDBDataset._keys: lexicographic, '0','1','10',...).
    Returns (atoms, coords, has_selected_C, smiles or None) per row."""
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=256)
    out = []
    with env.begin() as txn:
        for _, v in txn.cursor():
            d = SafeUnpickler(io.BytesIO(v)).load()
            has_c = any(a == "C" and m for a, m in zip(d["atoms"], np.asarray(d["atoms_target_mask"]).ravel()))
            out.append((list(d["atoms"]), np.asarray(d["coordinates"], dtype=np.float64), has_c, d.get("smiles")))
    return out


def fold_of(rows):
    """row index (in the C-filtered order) -> fold, exactly as FoldLMDBDataset."""
    n = len(rows)
    np.random.seed(42)
    keys = np.random.permutation(n)
    avg = (n + 4) // 5
    fold = np.empty(n, dtype=np.int8)
    for f in range(5):
        fold[keys[f * avg:min((f + 1) * avg, n)]] = f
    return fold


def _skeleton(m):
    """Canonical SMILES of the all-single-bond graph with every H as an atom: connectivity + H
    placement, blind to bond orders, charges and stereo (roughly InChI's main layer)."""
    from rdkit import Chem
    rw = Chem.RWMol()
    for a in m.GetAtoms():
        x = Chem.Atom(a.GetAtomicNum())
        x.SetNoImplicit(True)
        rw.AddAtom(x)
    for b in m.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    g = rw.GetMol()
    g.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(g, canonical=True)


def key(s):
    """benchmark SMILES -> skeleton key"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(s)
    return _skeleton(Chem.AddHs(m)) if m is not None else None


def key_xyz(row):
    """lmdb (atoms incl. H, coordinates) -> skeleton key, bonds from distances (DetermineConnectivity)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D
    RDLogger.DisableLog("rdApp.*")
    atoms, xyz = row
    rw = Chem.RWMol()
    for a in atoms:
        rw.AddAtom(Chem.Atom(a))
    conf = Chem.Conformer(len(atoms))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    m = rw.GetMol()
    m.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(m)
    except Exception:
        return None
    return _skeleton(m)


def domain(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    m = Chem.AddHs(m)
    return (len(Chem.FindMolChiralCenters(m, includeUnassigned=True)), m.GetNumAtoms(),
            "".join(sorted({a.GetSymbol() for a in m.GetAtoms()} - set("CHONSPF") - {"Cl"})) or "-")


def main():
    data, out = Path(sys.argv[1]), sys.argv[2]
    benches = sys.argv[3:]
    sets = {"db2": data / "nmrshiftdb2/All", "lit": data / "ShiftDB-Lit/C"}
    seen = {}   # key -> set of folds whose model trained on it
    flags = {}  # key -> set of tags
    with Pool(20) as p:
        for tag, d in sets.items():
            for part in ("train", "valid"):
                rows = read_lmdb(d / f"{part}.lmdb")
                kept = [r for r in rows if r[2]]
                ks = p.map(key_xyz, [(r[0], r[1]) for r in kept], chunksize=500)
                print(f"{tag} {part}: {len(rows):,} rows, {len(kept):,} with a selected C, "
                      f"{sum(k is None for k in ks)} without a key", flush=True)
                if kept[0][3] is not None:
                    # validate the coordinate route against the row's own SMILES
                    chk = p.map(key, [r[3] for r in kept[:5000]], chunksize=200)
                    print(f"  xyz key == SMILES key on {np.mean([a == b for a, b in zip(chk, ks)]) * 100:.2f} % "
                          f"of the first 5,000 rows", flush=True)
                kept_smiles = [r[3] for r in kept]
                if part == "train":
                    fo = fold_of(kept)
                    for k, f in zip(ks, fo):
                        seen.setdefault(k, set()).update(set(range(5)) - {int(f)})
                for k in ks:
                    flags.setdefault(k, set()).add(f"{tag}_{part}")
                if tag == "lit" and part == "train":
                    dm = [x for x in p.map(domain, kept_smiles, chunksize=500) if x]
                    ch = np.array([x[0] for x in dm])
                    na = np.array([x[1] for x in dm])
                    el = pd.Series([x[2] for x in dm]).value_counts().head(8)
                    print(f"  ShiftDB-Lit C train: stereocentres max {ch.max()}, share <=1 {np.mean(ch <= 1):.4f}; "
                          f"atoms incl. H max {na.max()}, share <=70 {np.mean(na <= 70):.4f}\n"
                          f"  extra elements (beyond CHONSPFCl): {el.to_dict()}", flush=True)
        res = []
        for b in benches:
            name = Path(b).parents[1].name
            sm = pd.read_csv(b, usecols=["smiles"]).smiles.unique().tolist()
            ks = p.map(key, sm, chunksize=200)
            for s, k in zip(sm, ks):
                allowed = sorted(set(range(5)) - seen.get(k, set()))
                fl = flags.get(k, set())
                res.append({"smiles": s, "bench": name, "allowed": "|".join(map(str, allowed)),
                            "n_allowed": len(allowed), **{c: c in fl for c in
                                                          ("db2_train", "lit_train", "db2_valid", "lit_valid")}})
    r = pd.DataFrame(res)
    r.to_csv(out, index=False)
    for name, g in r.groupby("bench"):
        print(f"{name}: {len(g):,} molecules; all 5 folds clean {np.mean(g.n_allowed == 5) * 100:.1f} %, "
              f"OOF only {np.mean(g.n_allowed.between(1, 4)) * 100:.1f} %, seen by every fold "
              f"{np.mean(g.n_allowed == 0) * 100:.1f} %; in db2 train {g.db2_train.mean() * 100:.1f} %, "
              f"in lit train {g.lit_train.mean() * 100:.1f} %, in db2 valid {g.db2_valid.mean() * 100:.1f} %, "
              f"in lit valid {g.lit_valid.mean() * 100:.1f} %")


if __name__ == "__main__":
    main()
