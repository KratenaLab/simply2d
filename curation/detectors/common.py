"""Helpers shared by the detectors: list parsing, carbon predictions from simply2d/predict.py output, upfield exemption."""
import json

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# a heavy or electropositive neighbour, or a cyclopropane ring, puts an ordinary carbon below ~10 ppm
UPFIELD_ELEMENTS = {"Si", "Ge", "Sn", "Pb", "Hg", "B", "I", "Tl", "Cd", "Zn", "Al", "Li", "Mg", "Ti", "Zr", "V", "Cr",
                    "Mn", "Fe", "Co", "Ni", "Cu", "Mo", "Ru", "Rh", "Pd", "W", "Os", "Ir", "Pt", "Au"}
CYCLOPROPANE = Chem.MolFromSmarts("[CX4;r3]")


def lines(s):
    try:
        return np.sort(np.array([float(x) for x in str(s).split(";") if x not in ("", "nan")]))
    except ValueError:
        return np.array([])


def upfield_is_ordinary(smi, cache={}):
    """True when the molecule can legitimately carry a carbon below ~10 ppm (unreadable structures count as True)."""
    if smi not in cache:
        m = Chem.MolFromSmiles(smi)
        cache[smi] = m is None or any(a.GetSymbol() in UPFIELD_ELEMENTS for a in m.GetAtoms()) \
            or m.HasSubstructMatch(CYCLOPROPANE)
    return cache[smi]


def load_carbon_predictions(path):
    """{smiles: sorted array of predicted carbon shifts} from a predict.py JSON file."""
    P, out = json.load(open(path)), {}
    for smi, v in P.items():
        m = Chem.MolFromSmiles(smi)
        p = v.get("13C", {})
        if m is not None:
            out[smi] = np.sort(np.array([p[str(a.GetIdx())] for a in m.GetAtoms()
                                         if a.GetAtomicNum() == 6 and str(a.GetIdx()) in p]))
    return out


def one_way(a, b):
    """Mean distance from each value of a to the nearest value of sorted b."""
    j = np.searchsorted(b, a)
    lo, hi = b[np.clip(j - 1, 0, b.size - 1)], b[np.clip(j, 0, b.size - 1)]
    return float(np.minimum(np.abs(a - lo), np.abs(a - hi)).mean())
