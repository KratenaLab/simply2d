"""DP5q on the Figure 6 case structures with the paper's runner (code-release/.../competitors/dp5q/run_dp5q.py, imported
unchanged): its conformer stage (10 embeddings, MMFF94s, 10 kJ/mol window, RMSD prune) and its model loader. The
predict stage is repeated here so that the full 99-quantile output per conformer is kept (needed for DP5 probabilities);
the per-carbon shift is the same Boltzmann-weighted median as run_dp5q.predict.

  python run_dp5q_cases.py            (dp5q_env)  -> dp5q.json, dp5q_quantiles.npz, dp5q_timing.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
HERE = Path.cwd()                                              # inputs and outputs: the working folder
RUNNER = str(Path(__file__).resolve().parents[2] / "competitors" / "dp5q")
REPO = os.environ["DP5_CODE"]                                   # github ruslankotl/DP5 @ b79968c
sys.path.insert(0, RUNNER)
import run_dp5q as R  # noqa: E402

R.REPO = REPO


def predict_full(smis, outdir):
    sys.path.insert(0, REPO)
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    from rdkit import Chem
    from dp5.neural_net.CNN_model import extract_representations
    model = R.load_model()
    qs = np.asarray(model.quantiles)
    med = int(np.argmin(np.abs(qs - 0.5)))
    out, full = {}, {}
    for i, smi in enumerate(smis):
        f = Path(outdir) / "sdf" / f"{i}.sdf"
        if not f.exists():
            print("NO CONFORMERS", i, smi, flush=True); continue
        cs = [c for c in Chem.SDMolSupplier(str(f), removeHs=False) if c is not None]
        cidx = np.array([a.GetIdx() for a in cs[0].GetAtoms() if a.GetSymbol() == "C"])
        df = pd.DataFrame({"Mol": cs, "atom_index": [cidx] * len(cs)})
        reps = extract_representations(model, df, 16)
        e = np.array([float(c.GetProp("E")) for c in cs])
        pop = np.exp(-(e - e.min()) * 1000 / 8.3415 / 298.15)
        pop /= pop.sum()
        shifts = (pop[:, None] * np.stack([r[:, med] for r in reps])).sum(0)
        out[smi] = {"13C": {str(int(a)): float(v) for a, v in zip(cidx, shifts)}}
        full[f"q{i}"] = np.stack(reps); full[f"pop{i}"] = pop; full[f"idx{i}"] = cidx
    full["quantiles"] = qs
    return out, full


if __name__ == "__main__":
    import numpy as np
    smis = (HERE / "cases.smi").read_text().split()
    outdir = HERE / "dp5q_work"
    t = {}
    t0 = time.time()
    R.confs(str(HERE / "cases.smi"), str(outdir), workers=4, cap=300)
    t["conformers"] = time.time() - t0
    t1 = time.time()
    out, full = predict_full(smis, outdir)
    t["predict_incl_model_load"] = time.time() - t1
    t["total"] = time.time() - t0
    json.dump(out, open(HERE / "dp5q.json", "w"), indent=0)
    np.savez(HERE / "dp5q_quantiles.npz", smiles=np.array(smis), **full)
    json.dump(t, open(HERE / "dp5q_timing.json", "w"), indent=1)
    print(len(out), "/", len(smis), "predicted", t, flush=True)
