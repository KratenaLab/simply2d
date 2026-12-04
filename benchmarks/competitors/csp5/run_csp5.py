"""CSP5 (package csp5 0.2.18, Goodman group) on a SMILES list: csp5.api.predict_smiles with 10 conformers per molecule
(its stronger setting), CPU, one worker. A prediction per atom is the mean over the rows csp5 returns for that atom.
Output {smiles: {atom: ppm}}; for 1H the atom indices refer to the H atoms of the explicit-H molecule and are averaged
onto their carbon by benchmarks/collect_predictions.py.

usage: python run_csp5.py <structures.smi> <out.json> [--nucleus 13C|1H]
Run several shards in parallel by splitting the SMILES file.
"""
import json
import sys
from collections import defaultdict

import csp5.api as A


def main(smi_file, out_file, nucleus):
    smis = open(smi_file).read().split()
    res = A.predict_smiles(smis, nucleus=nucleus, num_conformers=10, num_workers=1, device="cpu")
    acc = defaultdict(list)
    for r in res.predictions.itertuples(index=False):
        acc[(r.smiles, int(r.atom_index))].append(r.shift_ppm)
    out = defaultdict(dict)
    for (s, i), v in acc.items():
        out[s][str(i)] = sum(v) / len(v)
    json.dump(out, open(out_file, "w"), indent=0)
    print(len(out), "predicted;", len(res.failures), "failures", flush=True)
    for f in res.failures:
        print("  ", f, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    nuc = a[a.index("--nucleus") + 1] if "--nucleus" in a else "13C"
    main(a[0], a[1], nuc)
