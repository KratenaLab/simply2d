"""CASCADE 1.0 (patonlab/CASCADE, Keras/TF1) on a SMILES list: cascade-Jupyternotebook-SMILES/models/cascade/apply.py
(predict_NMR_C / predict_NMR_H) with explicit paths, Boltzmann weights from min-subtracted energies, and output
{smiles: {"13C": {heavy atom: ppm}, "1H": {heavy atom: mean ppm}}}. Normally driven by run_cascade1.py.

usage: python -I cascade_model.py <cascade_models_dir> <c_model.hdf5> <c_rbf_delta> <h_model.hdf5> <smi> <out.json>
"""
import sys, os, json, math, pickle, contextlib, io, time

models_dir, c_model, c_delta, h_model, smi_path, out_path = sys.argv[1:7]
c_delta = float(c_delta)
sys.path.insert(0, models_dir)  # nfp + cascade packages from the CASCADE repo

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from nfp.preprocessing import GraphSequence
from keras.models import load_model
from nfp.layers import Squeeze, ReduceBondToAtom, GatherAtomToBond, ReduceAtomToPro
from nfp.models import GraphModel
from cascade.genConf import genConf

CUSTOM = {'GraphModel': GraphModel, 'ReduceAtomToPro': ReduceAtomToPro, 'Squeeze': Squeeze,
          'GatherAtomToBond': GatherAtomToBond, 'ReduceBondToAtom': ReduceBondToAtom}

with open(os.path.join(models_dir, 'cascade', 'preprocessor.p'), 'rb') as ft:
    PREPROC = pickle.load(ft)['preprocessor']


def make_seq(delta):
    class RBFSequence(GraphSequence):
        def process_data(self, batch_data):
            d = batch_data['distance']
            k = np.arange(0, 256)
            batch_data['distance_rbf'] = np.exp(-(np.atleast_2d(d).T - (delta * k)) ** 2 / delta)
            offset = np.repeat(np.cumsum(np.hstack([0, batch_data['n_pro'][:-1]])), batch_data['n_atom'])
            offset = np.where(batch_data['atom_index'] >= 0, offset, 0)
            batch_data['atom_index'] += offset
            del batch_data['n_atom']; del batch_data['n_bond']; del batch_data['distance']
            return batch_data
    return RBFSequence


def conformers(smiles):
    m = Chem.MolFromSmiles(smiles)
    n_heavy = m.GetNumAtoms()
    AllChem.EmbedMolecule(m, useRandomCoords=True, randomSeed=42)
    m = Chem.AddHs(m, addCoords=True)
    with contextlib.redirect_stdout(io.StringIO()):
        mol, ids, nr = genConf(m, rms=-1, nc=200, efilter=10.0, rmspost=0.5)
    confs = []
    for e, cid in ids:
        mi = Chem.RWMol(mol)
        c = mi.GetConformer()
        src = mol.GetConformer(cid)
        for ia in range(mol.GetNumAtoms()):
            c.SetAtomPosition(ia, src.GetAtomPosition(ia))
        confs.append((float(e), mi))
    # sanity: heavy-atom order preserved
    ref = Chem.MolFromSmiles(smiles)
    for i in range(n_heavy):
        assert mol.GetAtomWithIdx(i).GetAtomicNum() == ref.GetAtomWithIdx(i).GetAtomicNum()
    return confs, mol


def predict(confs, model, delta, elem):
    rows = []
    for e, m in confs:
        idx = np.array([a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == elem]).astype(int)
        rows.append((m, idx))
    if not rows or len(rows[0][1]) == 0:
        return {}
    inputs = PREPROC.predict(iter(rows))
    seq = make_seq(delta)(inputs, batch_size=32)
    pred = []
    for x in seq:
        out = model.predict_on_batch(x)
        pred.extend(np.concatenate(out))
    pred = np.array(pred, dtype=float).ravel()
    E = np.array([e for e, _ in confs])
    w = np.exp(-(E - E.min()) / (0.001987 * 298.15))
    n = len(rows[0][1])
    P = pred.reshape(len(confs), n)
    avg = (w[:, None] * P).sum(0) / w.sum()
    return {int(i): float(v) for i, v in zip(rows[0][1], avg)}


def main():
    mc = load_model(c_model, custom_objects=CUSTOM)
    mh = load_model(h_model, custom_objects=CUSTOM)
    smis = [l.strip().split()[0] for l in open(smi_path) if l.strip()]
    res = {}
    fails = []
    for k, s in enumerate(smis):
        t = time.time()
        try:
            confs, mol = conformers(s)
            c = predict(confs, mc, c_delta, 6)
            h = predict(confs, mh, 0.1, 1)
            hh = {}
            for hi, v in h.items():
                p = mol.GetAtomWithIdx(hi).GetNeighbors()[0].GetIdx()
                hh.setdefault(p, []).append(v)
            res[s] = {"13C": {str(i): round(v, 3) for i, v in sorted(c.items())},
                      "1H": {str(i): round(float(np.mean(v)), 3) for i, v in sorted(hh.items())}}
            print(k, s, len(confs), 'confs', '%.1fs' % (time.time() - t), flush=True)
        except Exception as ex:
            fails.append(s)
            print(k, s, 'FAILED', repr(ex), flush=True)
    json.dump(res, open(out_path, 'w'), indent=1)
    print('done', len(res), 'ok', len(fails), 'failed', fails)


main()
