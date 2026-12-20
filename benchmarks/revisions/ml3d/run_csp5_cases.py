"""CSP5 0.2.18 on the Figure 6 case structures, same settings as benchmarks/competitors/csp5/run_csp5.py
(10 conformers, CPU, one worker; per-atom mean over the rows csp5 returns).
Runs the general model (CSP5-13C, as in the paper's benchmarks) on every structure and, where CSP5 has a
solvent-specific model for the panel's P-list solvent (C6D6, DMSO-d6), that model too.
Output: csp5_general.json, csp5_solvent.json {smiles: {atom: ppm}}; timings in csp5_timing.json.

run: PYTHONPATH=<csp5-0.2.18/src> <python of the CSP5 environment> run_csp5_cases.py
"""
import json
from pathlib import Path
import os
import time
from collections import defaultdict

import pandas as pd
import torch

torch.set_num_threads(4)
import csp5.api as A

CASES = str(Path(os.environ.get("SIMPLY2D_DATA", "data")) / "revisions" / "cases.csv")
SOLV = {"C6D6": "c6d6", "DMSO-d6": "dmso-d6"}


def run(smis, **kw):
    res = A.predict_smiles(smis, nucleus="13C", num_conformers=10, num_workers=1, device="cpu", **kw)
    acc = defaultdict(list)
    for r in res.predictions.itertuples(index=False):
        acc[(r.smiles, int(r.atom_index))].append(r.shift_ppm)
    out = defaultdict(dict)
    for (s, i), v in acc.items():
        out[s][str(i)] = sum(v) / len(v)
    print(len(out), "predicted;", len(res.failures), "failures", res.failures, flush=True)
    return out


C = pd.read_csv(CASES, dtype=str, keep_default_na=False)
smis = open("cases.smi").read().split()
timing = {}
t0 = time.time()
gen = run(smis)
timing["general_all_20"] = time.time() - t0
json.dump(gen, open("csp5_general.json", "w"), indent=0)

solv = {}
for p, g in C.groupby("panel"):
    ps = g[g.role == "P"].solvent.iloc[0]
    if ps in SOLV:
        t0 = time.time()
        solv.update(run(list(dict.fromkeys(g.smiles)), solvent=SOLV[ps]))
        timing[f"solvent_{p}_{ps}"] = time.time() - t0
json.dump(solv, open("csp5_solvent.json", "w"), indent=0)
json.dump(timing, open("csp5_timing.json", "w"), indent=1)
print(timing)
