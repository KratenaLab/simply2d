"""Extract the experimental, atom-assigned 1H shifts of nmrshiftdb2 (nmrshiftdb2withsignals.sd, CDK SDF export):
the input of make_anchors_h1.py (SI S7.1, nmrshiftdb2 anchors).

Signal format: "> <Spectrum 1H k>" holds "shift;intensity;atom_index|..."; the atom index names the heavy atom, with the
shift repeated once per attached proton (a methyl appears three times). That is the 1H label convention (one value per
heavy atom, the mean over its protons). About 5 % of records index the explicit hydrogen instead; such an index is
redirected to its parent atom. The mol block is parsed with removeHs=False because the indices refer to the file's
atom order.

Label space as in the training corpus: SanitizeMol -> mark_stereo -> RemoveHs -> CanonicalRankAtoms(breakTies=False).
Output: --out CSV (nmrshiftdb_id, smiles, atom_idx, canonical_rank, n_h, shift, solvent, spectrum_idx).
usage: python extract_nmrshiftdb2_1h.py --sd nmrshiftdb2withsignals.sd --out nmrshiftdb2_1h.csv
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simply2d"))
from sgnn_reference import mark_stereo  # noqa: E402

SRC = OUT = None

SPEC_RE = re.compile(
    r"> <Spectrum 1H (\d+)>\r?\n(.*?)(?=\r?\n> <|\r?\n\$\$\$\$|\Z)", re.S)
ID_RE = re.compile(r"> <nmrshiftdb2 ID>\r?\n(\d+)")
SOLV_RE = re.compile(r"> <Solvent>\r?\n(.*?)(?=\r?\n> <|\r?\n\$\$\$\$|\Z)", re.S)
SHIFT_LO, SHIFT_HI = -25.0, 25.0


def parse_solvents(block):
    """'0:Chloroform-D1 (CDCl3)\n1:...' -> {spectrum_idx: name}."""
    out = {}
    for line in (block or "").splitlines():
        line = line.strip()
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip().isdigit():
                out[int(k.strip())] = v.strip()
    return out


def main():
    global SRC, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    SRC, OUT = a.sd, a.out
    n_rec = n_spec = n_sig = 0
    n_molfail = n_badidx = n_noh = n_range = 0
    n_written = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)

    with OUT.open("w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        w.writerow(["nmrshiftdb_id", "smiles", "atom_idx", "canonical_rank",
                    "n_h", "shift", "solvent", "spectrum_idx"])

        with SRC.open("r", encoding="latin-1") as f:
            rec = []
            for line in f:
                if line.startswith("$$$$"):
                    text = "".join(rec)
                    rec = []
                    n_rec += 1
                    if "> <Spectrum 1H" not in text:
                        continue
                    idm = ID_RE.search(text)
                    sid = idm.group(1) if idm else ""
                    solvents = parse_solvents(
                        SOLV_RE.search(text).group(1)
                        if SOLV_RE.search(text) else "")

                    molblock = text.split("> <", 1)[0]
                    # removeHs=False: the signal indices are into the FILE's
                    # atom ordering, so the molecule must keep the same one.
                    mol = Chem.MolFromMolBlock(molblock, removeHs=False,
                                               sanitize=True)
                    if mol is None:
                        n_molfail += 1
                        continue
                    try:
                        Chem.SanitizeMol(mol)
                        mark_stereo(mol)
                        nohs = Chem.RemoveHs(mol)
                    except Exception:
                        n_molfail += 1
                        continue

                    # file index -> index in the H-free molecule
                    heavy = [a.GetIdx() for a in mol.GetAtoms()
                             if a.GetAtomicNum() > 1]
                    if len(heavy) != nohs.GetNumAtoms():
                        n_molfail += 1
                        continue
                    to_nohs = {fi: i for i, fi in enumerate(heavy)}
                    # The convention is not uniform: most records index the
                    # HEAVY atom, but ~5% index the explicit hydrogen itself.
                    # Both mean the same environment, so a hydrogen index is
                    # redirected to its parent rather than discarded.
                    for a in mol.GetAtoms():
                        if a.GetAtomicNum() != 1:
                            continue
                        nbrs = a.GetNeighbors()
                        if len(nbrs) == 1 and nbrs[0].GetIdx() in to_nohs:
                            to_nohs[a.GetIdx()] = to_nohs[nbrs[0].GetIdx()]
                    try:
                        ranks = Chem.CanonicalRankAtoms(nohs, breakTies=False)
                        smi = Chem.MolToSmiles(nohs)
                    except Exception:
                        n_molfail += 1
                        continue
                    nh = [a.GetTotalNumHs() for a in nohs.GetAtoms()]

                    for m in SPEC_RE.finditer(text):
                        sidx = int(m.group(1))
                        n_spec += 1
                        # one entry per PROTON; collapse to per heavy atom
                        per_atom = defaultdict(list)
                        for part in m.group(2).split("|"):
                            part = part.strip()
                            if not part:
                                continue
                            fields = part.split(";")
                            if len(fields) < 3:
                                continue
                            n_sig += 1
                            try:
                                shift = float(fields[0])
                                aidx = int(fields[2])
                            except ValueError:
                                continue
                            if not (SHIFT_LO <= shift <= SHIFT_HI):
                                n_range += 1
                                continue
                            j = to_nohs.get(aidx)
                            if j is None:
                                n_badidx += 1
                                continue
                            per_atom[j].append(shift)
                        for j, vals in per_atom.items():
                            if nh[j] <= 0:
                                # the index named an atom with no hydrogen:
                                # the surest sign the mapping is wrong, so it
                                # is counted rather than silently kept
                                n_noh += 1
                                continue
                            w.writerow([sid, smi, j, int(ranks[j]), len(vals),
                                        round(float(np.mean(vals)), 4),
                                        solvents.get(sidx, ""), sidx])
                            n_written += 1
                else:
                    rec.append(line)

    print(f"records scanned:       {n_rec}")
    print(f"1H spectra:            {n_spec}")
    print(f"raw proton signals:    {n_sig}")
    print(f"rows written:          {n_written}  -> {OUT.name}")
    print(f"  molecule failures:   {n_molfail}")
    print(f"  index out of range:  {n_badidx}")
    print(f"  indexed a hydrogen-free atom: {n_noh}   "
          f"<- a large count here means the index mapping is WRONG")
    print(f"  shift out of window: {n_range}")


if __name__ == "__main__":
    main()
