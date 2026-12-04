"""CASCADE-2.0 (Bhadauria, Feng, Popescu, Paton 2025) 13C on our benchmark SMILES, following the authors' own
predictions_SMILES.ipynb verbatim: one RDKit conformer (EmbedMolecule, then MMFFOptimizeMolecule), pickled preprocessor,
released weights, de-standardisation 50.484337 * y + 99.798111. Only change: a random-coordinate retry when ETKDG fails,
and batching/resume for ~1000 molecules.

usage (cwd irrelevant):
  python -u run_cascade2.py <model_dir> <weights.h5> <structures.smi> <out.json> [--chunk 50]
model_dir = repo/models/Predict_SMILES_FF_GPR (GPR head) or repo/models/Predict_SMILES_FF (plain head)
out.json = {smiles: {"13C": {heavy_atom_index: ppm}}}, failures listed in <out>.fail.json
"""
import json, os, pickle, sys, time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

mdir, wts, smi_f, out_f = (Path(a) for a in sys.argv[1:5])
chunk = int(sys.argv[sys.argv.index("--chunk") + 1]) if "--chunk" in sys.argv else 50
sys.path.insert(0, str(mdir)); sys.path.insert(0, str(mdir / "modules"))
os.chdir(mdir)                                   # model.py loads inducing_index_points_250.npy by relative path

import tensorflow as tf
import tensorflow_probability as tfp
from nfp.preprocessing import GraphSequence
GP = (mdir / "model.py").exists()                 # GPR folder has model.py; the plain FF folder ships a full .h5 model
if GP:
    from model import make_model
else:                                             # imports as in that folder's notebook (registers the custom layers)
    from keras.models import load_model
    from kgcnn.layers.conv.painn_conv import PAiNNUpdate, EquivariantInitialize, PAiNNconv
    from kgcnn.layers.geom import NodeDistanceEuclidean, EdgeDirectionNormalized, CosCutOffEnvelope, NodePosition
    from kgcnn.layers.modules import LazyAdd, OptionalInputEmbedding
    from kgcnn.layers.mlp import GraphMLP, MLP
    from kgcnn.layers.casting import ChangeTensorType
    from kgcnn.layers.norm import GraphLayerNormalization, GraphBatchNormalization
    from modules.pooling import PoolingNodes
    from modules.bessel_basis import BesselBasisLayer
tf.get_logger().setLevel("ERROR")
tf.keras.backend.set_floatx("float64")


def _compute_stacked_offsets(sizes, repeats):
    return np.repeat(np.cumsum(np.hstack([0, sizes[:-1]])), repeats)


def ragged_const(a):
    return tf.ragged.constant(np.expand_dims(a, axis=0), ragged_rank=1)


class RBFSequence(GraphSequence):                 # verbatim from the notebook
    def process_data(self, batch_data):
        offset = _compute_stacked_offsets(batch_data["n_pro"], batch_data["n_atom"])
        offset = np.where(batch_data["atom_index"] >= 0, offset, 0)
        batch_data["atom_index"] += offset
        for f in ["node_attributes", "node_coordinates", "edge_indices", "atom_index", "n_pro"]:
            batch_data[f] = ragged_const(batch_data[f])
        for f in ["n_atom", "n_bond", "distance", "bond", "node_graph_indices"]:
            del batch_data[f]
        return batch_data


def atomic_number_tokenizer(atom):               # verbatim; the pickled preprocessor references it from __main__
    return atom.GetAtomicNum()


CAP = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else None   # wall-clock cap in s per molecule


class Embedder:
    """--cap: embed in a helper process (cascade2_embed_server.py, identical embedding); a molecule that takes longer
    than CAP seconds is failed as 'embed > CAP s' and the helper is restarted. Without --cap: in-process (embed() below)."""
    def __init__(self):
        import subprocess, threading, queue
        self.sp, self.th, self.qm = subprocess, threading, queue
        self.p = None

    def _start(self):
        self.p = self.sp.Popen([sys.executable, "-I", "-u", str(Path(__file__).with_name("cascade2_embed_server.py"))],
                               stdin=self.sp.PIPE, stdout=self.sp.PIPE, text=True, bufsize=1)
        self.q = self.qm.Queue()
        def rd(p, q):
            for l in p.stdout:
                q.put(l)
        self.th.Thread(target=rd, args=(self.p, self.q), daemon=True).start()

    def __call__(self, smi):
        if self.p is None or self.p.poll() is not None:
            self._start()
        self.p.stdin.write(smi + "\n"); self.p.stdin.flush()
        try:
            r = json.loads(self.q.get(timeout=CAP))
        except self.qm.Empty:
            self.p.kill(); self.p.wait(); self.p = None
            print(f"CAPPED {smi}", flush=True)
            return None, f"embed > {CAP:g} s"
        if "err" in r:
            return None, r["err"]
        return Chem.MolFromMolBlock(r["mb"], removeHs=False), None


def embed(smi):
    if CAP:
        return EMB(smi)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, "unparseable"
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42) != 0:
        if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
            return None, "embed failed"
    try:
        AllChem.MMFFOptimizeMolecule(m)
    except Exception:
        pass
    return m, None


EMB = Embedder() if CAP else None
preprocessor = pickle.load(open(mdir / "preprocessor_orig.p", "rb"))["preprocessor"]
if GP:
    model = make_model(); model.load_weights(str(wts))
    run = lambda x: model(x).mean().numpy().flatten()
else:
    model = load_model(str(wts)); run = lambda x: model(x).numpy().flatten()

smis = [l.split()[0] for l in open(smi_f) if l.strip()]
res = json.load(open(out_f)) if out_f.exists() else {}
failf = Path(str(out_f) + ".fail.json")
fail = json.load(open(failf)) if failf.exists() else {}
todo = [s for s in smis if s not in res and s not in fail]
print(f"{len(smis)} smiles, {len(res)} done, {len(fail)} failed, {len(todo)} to do", flush=True)
t0 = time.time()
for k in range(0, len(todo), chunk):
    part, mols, idxs = [], [], []
    for s in todo[k:k + chunk]:
        m, why = embed(s)
        if m is None:
            fail[s] = why; continue
        ci = np.array([a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 6]).astype(int)
        if len(ci) == 0:
            fail[s] = "no carbon"; continue
        part.append(s); mols.append(m); idxs.append(ci)
    if part:
        try:
            inp = preprocessor.predict(((m, ci) for m, ci in zip(mols, idxs)))
            seq = RBFSequence(inp, batch_size=32)
            pred = []
            for x in seq:
                pred.extend(run(x))
            pred = np.array(pred) * 50.484337 + 99.798111
            assert len(pred) == sum(len(c) for c in idxs), (len(pred), sum(len(c) for c in idxs))
            p = 0
            for s, ci in zip(part, idxs):
                res[s] = {"13C": {str(int(i)): round(float(v), 3) for i, v in zip(ci, pred[p:p + len(ci)])}}
                p += len(ci)
        except Exception as e:                       # fall back to one molecule at a time to isolate the bad one
            for s, m, ci in zip(part, mols, idxs):
                try:
                    seq = RBFSequence(preprocessor.predict(iter([(m, ci)])), batch_size=1)
                    pv = np.concatenate([run(x) for x in seq]) * 50.484337 + 99.798111
                    res[s] = {"13C": {str(int(i)): round(float(v), 3) for i, v in zip(ci, pv)}}
                except Exception as e2:
                    fail[s] = f"model error: {type(e2).__name__}: {str(e2)[:120]}"
    json.dump(res, open(out_f, "w")); json.dump(fail, open(failf, "w"), indent=1)
    done = min(k + chunk, len(todo)); el = time.time() - t0
    print(f"{time.strftime('%H:%M:%S')} {done}/{len(todo)}; ok {len(res)}, failed {len(fail)}; {el/60:.1f} min, "
          f"~{el / done * (len(todo) - done) / 60:.0f} min left", flush=True)
print("DONE", len(res), "predicted,", len(fail), "failed", flush=True)
