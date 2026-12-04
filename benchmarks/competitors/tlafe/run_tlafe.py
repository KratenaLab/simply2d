"""TL-AFE (Ivkovic et al. 2024, zarkoivkovicc/TL-AFE-13C-NMR) 13C on our benchmark SMILES, following the repo's predict.py:
lowest-MMFF94s of 1000 ETKDGv2 conformers (their find_lowest_conformer), MACE-OFF-large and Uni-Mol atomic encodings, the
released mace_gnn + unimol_gnn checkpoints, prediction = mean of the two. Changes: chunked + resumable, molecules whose
conformer search fails are recorded instead of crashing the batch, CPU (their torch 2.2 build has no kernels for this GPU).

usage: python -u run_tlafe.py <repo_dir> <structures.smi> <out.json> [--chunk 20]
out.json = {smiles: {"13C": {heavy_atom_index: ppm}}}; failures in <out>.fail.json
"""
import json, os, sys, time, warnings, logging
from pathlib import Path
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
repo, smi_f, out_f = (Path(a) for a in sys.argv[1:4])
chunk = int(sys.argv[sys.argv.index("--chunk") + 1]) if "--chunk" in sys.argv else 20
sys.path.insert(0, str(repo)); os.chdir(repo)
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from lightning.pytorch import Trainer
from modules.models import SimpleGNN
from modules.datamodules import MolecularShiftsDatamodule
from preprocessing.preprocess import find_lowest_conformer

from torch_geometric.loader import DataLoader as _DL
MolecularShiftsDatamodule.predict_dataloader = lambda self: _DL(self.predict_data, num_workers=0, batch_size=128)  # Windows: no worker re-import
import traceback
m1 = SimpleGNN.load_from_checkpoint("models/mace_gnn/model.pt", map_location="cpu")
m2 = SimpleGNN.load_from_checkpoint("models/unimol_gnn/model.pt", map_location="cpu")

smis = [l.split()[0] for l in open(smi_f) if l.strip()]
res = json.load(open(out_f)) if out_f.exists() else {}
failf = Path(str(out_f) + ".fail.json")
fail = json.load(open(failf)) if failf.exists() else {}
todo = [s for s in smis if s not in res and s not in fail]
print(f"{len(smis)} smiles, {len(res)} done, {len(fail)} failed, {len(todo)} to do", flush=True)
t0 = time.time()


def pred(model, enc, mols):
    dm = MolecularShiftsDatamodule(train_data="NMR_FF_train", test_data="NMR_FF_test", batch_size=128, encoding=enc, predict=mols)
    tr = Trainer(devices=1, accelerator="cpu", logger=False, enable_progress_bar=False, enable_model_summary=False)
    tr.predict(model, dm)
    return tr.model.results.copy()


MACE_OFF = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}       # MACE-OFF23 element set


def run_part(part, mols):
    r = pd.merge(pred(m1, "mace_l", mols), pred(m2, "unimol", mols), how="inner", on=["mol_idx", "atom_idx"],
                 suffixes=["_mace", "_unimol"], validate="one_to_one")
    r["p"] = (r.predicted_shift_mace + r.predicted_shift_unimol) / 2
    for mi, g in r.groupby("mol_idx"):
        res[part[int(mi)]] = {"13C": {str(int(a)): round(float(v), 3) for a, v in zip(g.atom_idx, g.p)}}


for k in range(0, len(todo), chunk):
    part, mols = [], []
    for s in todo[k:k + chunk]:
        m = Chem.MolFromSmiles(s)
        bad = sorted({a.GetSymbol() for a in m.GetAtoms()} - MACE_OFF) if m is not None else []
        if bad:
            fail[s] = "element outside MACE-OFF: " + ",".join(bad); continue
        e = find_lowest_conformer(m) if m is not None else None
        if e is None:
            fail[s] = "conformer search failed"; continue
        e.SetProp("SMILES", Chem.MolToSmiles(e))
        part.append(s); mols.append(e)
    if mols:
        # AddHs inside find_lowest_conformer appends H after the heavy atoms: heavy indices = input SMILES indices
        try:
            run_part(part, mols)
        except Exception:
            for s, mm in zip(part, mols):                 # one bad molecule must not sink the batch: retry singly
                try:
                    run_part([s], [mm])
                except Exception as ex:
                    fail[s] = f"{type(ex).__name__}: {str(ex)[:150]}"
        for s in part:
            if s not in res and s not in fail: fail[s] = "no prediction returned"
    json.dump(res, open(out_f, "w")); json.dump(fail, open(failf, "w"), indent=1)
    done = min(k + chunk, len(todo)); el = time.time() - t0
    print(f"{time.strftime('%H:%M:%S')} {done}/{len(todo)}; ok {len(res)}, failed {len(fail)}; {el/60:.1f} min, "
          f"~{el / done * (len(todo) - done) / 60:.0f} min left", flush=True)
print("DONE", len(res), "predicted,", len(fail), "failed", flush=True)
