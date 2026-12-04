"""Jonas & Kuhn 2019 respredict (nmrshiftdb2 retrain, Feb 2024; stefhk3/nmr-respredict-docker) 13C on our benchmark
SMILES, through the repo's own predict_standalone.predict_mols with the default 13C model, as the docker image runs it:
AddHs, sanitize, empty (all-zero) conformer, i.e. no 3D. Domain = the model's one-hot elements H C N O F P S Cl and
<= 128 atoms incl. H; everything else is recorded as a failure. One molecule per call so one bad input cannot sink a batch.

usage: python -u run_respredict.py <repo_dir> <structures.smi> <out.json>
out.json = {smiles: {"13C": {heavy_atom_index: ppm}}}, failures in <out>.fail.json
"""
import json, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
repo, smi_f, out_f = (Path(a) for a in sys.argv[1:4])
sys.path.insert(0, str(repo)); os.chdir(repo)
import torch
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # 2024 checkpoint is a pickled nn.Module
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import predwrap, predict_standalone as ps

meta, ckpt = ps.DEFAULT_FILES["13C"]["meta"], ps.DEFAULT_FILES["13C"]["checkpoint"]
import pickle
MAX_N = pickle.load(open(meta, "rb"))["max_n"]
pred = predwrap.PredModel(meta, ckpt, False, override_pred_config={})
OK_EL = {1, 6, 7, 8, 9, 15, 16, 17}

smis = [l.split()[0] for l in open(smi_f) if l.strip()]
res, fail = {}, {}
t0 = time.time()
for n, s in enumerate(smis, 1):
    m = Chem.MolFromSmiles(s)
    if m is None:
        fail[s] = "unparseable"; continue
    bad = {a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() not in OK_EL}
    if bad:
        fail[s] = "element " + ",".join(sorted(bad)); continue
    if Chem.AddHs(m).GetNumAtoms() > MAX_N:
        fail[s] = f"> {MAX_N} atoms"; continue
    try:
        r = ps.predict_mols([m], pred, MAX_N, "13C", add_h=True, sanitize=True)[0]
        # AddHs appends H after the heavy atoms, so heavy-atom indices equal those of the input SMILES
        res[s] = {"13C": {str(x["atom_idx"]): round(float(x["pred_mu"]), 3) for x in r["shifts_13C"]}}
    except Exception as e:
        fail[s] = f"{type(e).__name__}: {str(e)[:120]}"
    if n % 100 == 0 or n == len(smis):
        print(f"{time.strftime('%H:%M:%S')} {n}/{len(smis)}; ok {len(res)}, failed {len(fail)}; {time.time()-t0:.0f} s", flush=True)
json.dump(res, open(out_f, "w")); json.dump(fail, open(str(out_f) + ".fail.json", "w"), indent=1)
from collections import Counter
print("DONE", len(res), "predicted;", Counter(v.split(" ")[0] if v.startswith(("element", ">")) else v[:40] for v in fail.values()).most_common(8))
