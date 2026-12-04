"""Embedding helper for run_cascade2.py --cap: reads one SMILES per stdin line, embeds it exactly as
run_cascade2.embed (the authors' notebook: AddHs, EmbedMolecule seed 42, random-coordinate retry, MMFFOptimizeMolecule)
and writes one JSON line {"mb": molblock with H and 3D coords} or {"err": reason}. Runs as a separate process so the
parent can enforce a wall-clock cap per molecule (RDKit 2023.09 has no embedding timeout) by killing and restarting it.
"""
import json, sys
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")
for line in sys.stdin:
    smi = line.strip()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        out = {"err": "unparseable"}
    else:
        m = Chem.AddHs(m)
        if AllChem.EmbedMolecule(m, randomSeed=42) != 0 and AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
            out = {"err": "embed failed"}
        else:
            try:
                AllChem.MMFFOptimizeMolecule(m)
            except Exception:
                pass
            out = {"mb": Chem.MolToMolBlock(m)}
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
