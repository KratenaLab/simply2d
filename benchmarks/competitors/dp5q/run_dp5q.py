"""DP5q (Kotlyarov, Howarth, Goodman, Chem. Sci. 2026, 17, 9138) 13C predictions on a SMILES list.

Model and code: github.com/ruslankotl/DP5 @ b79968c (weights in the repository: dp5/neural_net/
NMRdb_CASCADE_99quantiles.zip, the file their DP5 workflow loads). Their conformer protocol (dp5/conformer_search/
etkdg.py) is followed call for call -- EmbedMultipleConfs(randomSeed=0xF00D, useRandomCoords=True,
pruneRmsThresh=0.125), MMFF94s minimisation, 10 kJ/mol window, 0.5 A heavy-atom RMSD post-prune, populations as in
dp5/run/data_structures.py -- with a budget of 10 embeddings per molecule (as for CSP5) instead of min(1000, 3^nrot).
Prediction per carbon = Boltzmann-weighted median (quantile 0.50 of 99); the DP5q paper's MAE uses the median too.

Two stages, so that a molecule whose embedding never returns cannot stall the run:
  confs <smi> <outdir> [--workers 8] [--cap 300]   one process per molecule, killed after --cap s -> <outdir>/sdf/<i>.sdf
  predict <smi> <outdir> <out.json>                TF, CPU -> {smiles: {"13C": {heavy atom index: ppm}}}, indices of
                                                   Chem.MolFromSmiles(smiles) (AddHs keeps heavy atoms first)
Both stages take --repo <DP5 checkout>. Environment: Python 3.11, TensorFlow 2.14.1, RDKit.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = None                                           # --repo <DP5 checkout>
NCONF, E_WINDOW_KJ, RMS_PRE, RMS_POST = 10, 10.0, 0.125, 0.5


def _embed(i, smi, outdir):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    ids = list(AllChem.EmbedMultipleConfs(m, numConfs=NCONF, randomSeed=0xF00D, useRandomCoords=True,
                                          pruneRmsThresh=RMS_PRE))
    if not ids:
        return
    prop = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    if prop is None:
        return
    diz = []
    for cid in ids:
        ff = AllChem.MMFFGetMoleculeForceField(m, prop, confId=cid)
        ff.Minimize()
        diz.append((float(ff.CalcEnergy()), cid))
    diz.sort()
    sup = diz[0][0] + E_WINDOW_KJ / 4.184
    diz = [d for d in diz if d[0] <= sup]
    nh = Chem.RemoveHs(m)
    keep = [diz[0]]
    for e, cid in diz[1:]:
        if all(AllChem.GetBestRMS(nh, nh, prbId=cid, refId=k) >= RMS_POST for _, k in keep):
            keep.append((e, cid))
    w = Chem.SDWriter(str(Path(outdir) / "sdf" / f"{i}.sdf"))
    for e, cid in keep:
        c = Chem.Mol(m, confId=cid)
        c.SetProp("E", f"{e * 4.184:.4f}")  # kJ/mol, as their .confs files
        w.write(c)
    w.close()


def confs(smi_file, outdir, workers=8, cap=300):
    smis = Path(smi_file).read_text(encoding="utf8").split()
    (Path(outdir) / "sdf").mkdir(parents=True, exist_ok=True)
    log = open(Path(outdir) / "confs.log", "a", encoding="utf8")
    todo = [i for i in range(len(smis)) if not (Path(outdir) / "sdf" / f"{i}.sdf").exists()]
    running = {}
    t0 = time.time()
    while todo or running:
        while todo and len(running) < workers:
            i = todo.pop(0)
            p = mp.Process(target=_embed, args=(i, smis[i], outdir))
            p.start()
            running[i] = (p, time.time())
        for i, (p, ts) in list(running.items()):
            if not p.is_alive():
                p.join()
                del running[i]
                if not (Path(outdir) / "sdf" / f"{i}.sdf").exists():
                    log.write(f"FAIL {i} {smis[i]}\n")
            elif time.time() - ts > cap:
                p.kill()
                p.join()
                del running[i]
                log.write(f"TIMEOUT {i} {smis[i]}\n")
        log.flush()
        time.sleep(0.2)
    done = len(list((Path(outdir) / "sdf").glob("*.sdf")))
    print(f"{done}/{len(smis)} molecules with conformers, {time.time() - t0:.0f} s", flush=True)


def load_model():
    """CASCADE_Quantile.load fails under keras 2.14 ("atom_embedding expected 1 variables, received 0"): the weights
    file keys layers by snake-cased class name + counter (embedding, dense_12, ...), not by layer name. Rebuild from
    config.json and assign the weights in that scheme, layer by layer in model order; every shape must match."""
    import io
    import zipfile
    import h5py
    import numpy as np
    import keras
    from dp5.neural_net.CNN_model import CASCADE_Quantile
    from dp5.neural_net.nfp.layers import Squeeze, GatherAtomToBond, ReduceBondToAtom, ReduceAtomToPro
    from dp5.neural_net.nfp.models import GraphModel

    z = zipfile.ZipFile(f"{REPO}/dp5/neural_net/NMRdb_CASCADE_99quantiles.zip")
    qs = np.load(io.BytesIO(z.read("array.npy")))
    k = zipfile.ZipFile(io.BytesIO(z.read("model.keras")))
    co = {"GraphModel": GraphModel, "Squeeze": Squeeze, "GatherAtomToBond": GatherAtomToBond,
          "ReduceBondToAtom": ReduceBondToAtom, "ReduceAtomToPro": ReduceAtomToPro}
    model = keras.models.model_from_json(k.read("config.json").decode(), custom_objects=co)
    h = h5py.File(io.BytesIO(k.read("model.weights.h5")), "r")["_layer_checkpoint_dependencies"]
    seen, n = {}, 0
    for layer in model.layers:
        cls = keras.src.utils.generic_utils.to_snake_case(layer.__class__.__name__)
        c = seen.get(cls, 0)
        seen[cls] = c + 1
        key = cls if c == 0 else f"{cls}_{c}"
        if not layer.weights:
            continue
        v = h[key]["vars"]
        w = [v[str(i)][()] for i in range(len(v))]
        assert [x.shape for x in w] == [tuple(x.shape) for x in layer.weights], (layer.name, key)
        layer.set_weights(w)
        n += 1
    assert n == sum(1 for g in h.values() if len(g["vars"])), "unassigned weight groups"
    return CASCADE_Quantile(model, qs)


def predict(smi_file, outdir, out_json):
    sys.path.insert(0, REPO)
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from dp5.neural_net.CNN_model import extract_representations

    model = load_model()
    qs = np.asarray(model.quantiles)
    med = int(np.argmin(np.abs(qs - 0.5)))
    smis = Path(smi_file).read_text(encoding="utf8").split()
    out = {}
    for i, smi in enumerate(smis):
        f = Path(outdir) / "sdf" / f"{i}.sdf"
        if not f.exists():
            continue
        cs = [c for c in Chem.SDMolSupplier(str(f), removeHs=False) if c is not None]
        if not cs:
            continue
        cidx = np.array([a.GetIdx() for a in cs[0].GetAtoms() if a.GetSymbol() == "C"])
        if len(cidx) == 0:
            continue
        df = pd.DataFrame({"Mol": cs, "atom_index": [cidx] * len(cs)})
        try:
            reps = extract_representations(model, df, 16)
        except Exception as ex:  # element outside their preprocessor's classes etc.
            print("PREDICT FAIL", i, smi, type(ex).__name__, ex, flush=True)
            continue
        e = np.array([float(c.GetProp("E")) for c in cs])
        # 8.3415 (as run for the paper; R = 8.3145 J mol-1 K-1, 0.3 % in RT, no visible effect on the weights)
        pop = np.exp(-(e - e.min()) * 1000 / 8.3415 / 298.15)
        pop /= pop.sum()
        shifts = (pop[:, None] * np.stack([r[:, med] for r in reps])).sum(0)
        out[smi] = {"13C": {str(int(a)): float(v) for a, v in zip(cidx, shifts)}}
        if i % 50 == 0:
            print(i, len(out), flush=True)
    json.dump(out, open(out_json, "w"), indent=0)
    print(f"{len(out)}/{len(smis)} predicted -> {out_json}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    j = a.index("--repo"); REPO = a[j + 1]; del a[j:j + 2]
    kw = {}
    for k in ("--workers", "--cap"):
        if k in a:
            j = a.index(k)
            kw[k[2:]] = int(a[j + 1])
            del a[j:j + 2]
    {"confs": lambda: confs(a[1], a[2], **kw), "predict": lambda: predict(a[1], a[2], a[3])}[a[0]]()
