"""Batched SGNN 2022 13C predictor, the round-0 assigner of the NMRexp records (SI S4.5).

Loads the published AstraZeneca SGNN 13C checkpoint (Apache-2.0,
nmr_sgnn/model/13C_sparsified_proposed_proposed_set2set_1.pt) into the
batched PAGTN class of simply2d/pagtn.py (same maths as
simply2d/sgnn_reference.py RefModel, but disjoint-union batching + segment
softmax, ~100x faster than the reference loop).

Label space: MolFromSmiles -> SanitizeMol -> mark_stereo -> RemoveHs ->
CanonicalRankAtoms(breakTies=False); per-env prediction = mean over
equivalent C nodes.

Check mode (--validate): compares against RefModel on a diverse battery;
must agree to <1e-3 ppm before the predictions are used.

Usage: python training/sgnn13c_oracle.py --validate   (set CKPT first; r0_sgnn_predict.py sets it from --ckpt)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sgnn_reference import featurize_smiles, mark_stereo, RefModel  # noqa: E402
from pagtn import PAGTN  # noqa: E402

# the published SGNN 2022 13C checkpoint (AstraZeneca nmr_sgnn, Apache-2.0); set by the caller
CKPT = None
# label normalisation of that checkpoint (mean, std of the 13C training shifts, ppm), as distributed with its code
NORM = (95.81788713060686, 51.62574884625776)


def label_mol(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.SanitizeMol(m)
    mark_stereo(m)
    return Chem.RemoveHs(m)


class Sgnn13COracle:
    def __init__(self):
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)
        model = PAGTN()
        t = model.state_dict()

        def cp(dst, src):
            t[dst] = sd[src]

        cp("atom_inp.weight", "gnn.atom_inp.weight")
        cp("atom_inp.bias", "gnn.atom_inp.bias")
        for i in range(5):
            for name in ("attn_src", "attn_dst", "attn_edg", "attn_dot",
                         "msg_dst", "msg_edg", "wgt_n"):
                cp(f"layers.{i}.{name}.weight", f"gnn.model.{i}.{name}.weight")
                cp(f"layers.{i}.{name}.bias", f"gnn.model.{i}.{name}.bias")
        for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0",
                     "bias_hh_l0"):
            cp(f"lstm.{name}", f"readout_g.lstm.{name}")
        for dst, src in (("read1", "readout_n.0"), ("read2", "readout_n.3"),
                         ("read3", "readout_n.6"), ("read4", "readout_n.9")):
            cp(f"{dst}.weight", f"{src}.weight")
            cp(f"{dst}.bias", f"{src}.bias")
        for dst, src in (("pre1", "readout_n.1"), ("pre2", "readout_n.4"),
                         ("pre3", "readout_n.7")):
            t[f"{dst}.weight"] = sd[f"{src}.weight"].reshape(1)
        model.load_state_dict(t)
        model.eval()
        self.model = model
        self.y_mean, self.y_std = float(NORM[0]), float(NORM[1])

    @torch.no_grad()
    def predict_nodes(self, smiles_list):
        """Returns {smi: (mol, pred_ppm per node) or (None, None)}."""
        out = {}
        feats, mols, ok = [], [], []
        for smi in smiles_list:
            try:
                node, src, dst, edge = featurize_smiles(smi)
                m = label_mol(smi)
                if m is None or m.GetNumAtoms() != node.shape[0]:
                    raise ValueError("node/atom mismatch")
                feats.append((node, src, dst, edge))
                mols.append(m)
                ok.append(smi)
            except Exception:
                out[smi] = (None, None)
        if not feats:
            return out
        nodes, edges, srcs, dsts, nb = [], [], [], [], []
        n_off = 0
        for gi, (node, src, dst, edge) in enumerate(feats):
            n = node.shape[0]
            nodes.append(torch.as_tensor(node, dtype=torch.float32))
            edges.append(torch.as_tensor(edge, dtype=torch.float32))
            srcs.append(torch.as_tensor(src, dtype=torch.long) + n_off)
            dsts.append(torch.as_tensor(dst, dtype=torch.long) + n_off)
            nb.append(torch.full((n,), gi, dtype=torch.long))
            n_off += n
        pred = self.model(torch.cat(nodes), torch.cat(srcs), torch.cat(dsts),
                          torch.cat(edges), torch.cat(nb), len(feats))
        pred = pred * self.y_std + self.y_mean
        pos = 0
        for smi, (node, src, dst, edge), m in zip(ok, feats, mols):
            n = node.shape[0]
            out[smi] = (m, pred[pos:pos + n].numpy())
            pos += n
        return out

    def predict_envs(self, smiles_list, elem=6):
        """{smi: {canonical_rank: ppm}} for the given element."""
        res = {}
        for smi, (m, pred) in self.predict_nodes(smiles_list).items():
            if m is None:
                res[smi] = None
                continue
            ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
            env = {}
            for a in m.GetAtoms():
                if a.GetAtomicNum() == elem:
                    env.setdefault(int(ranks[a.GetIdx()]), []).append(
                        float(pred[a.GetIdx()]))
            res[smi] = {r: float(np.mean(v)) for r, v in env.items()}
        return res


def validate():
    ref = RefModel(str(CKPT))
    oracle = Sgnn13COracle()
    battery = [
        "c1ccccc1", "Cc1ccccc1", "O=C(O)c1ccccc1", "C#CF",
        "O=[N+]([O-])c1ccc(F)c([N+](=O)[O-])c1",
        "CC(C)C", "C[C@H](O)CC", "c1ccc2ccccc2c1",
        "CC(=O)Oc1ccccc1C(=O)O", "[Na+].[Cl-]",
        "FC(F)(F)c1ccccc1", "c1cc[nH]c1", "C1CCCCC1",
        "O=C1CC[C@@H](c2ccccc2)O1", "C[S+](C)[O-]",
        "n1ccncc1", "CCOC(=O)N1CCN(CC2CC2)CC1",
        "c1ccc(P(c2ccccc2)c2ccccc2)cc1", "C[Si](C)(C)C",
        "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    ]
    max_dev = 0.0
    for smi in battery:
        node, src, dst, edge = featurize_smiles(smi)
        ref_out = ref.forward(node, src, dst, edge) * oracle.y_std \
            + oracle.y_mean
        got = oracle.predict_nodes([smi])[smi][1]
        dev = float(np.max(np.abs(ref_out - got)))
        max_dev = max(max_dev, dev)
        print(f"  {smi:45s} max|dev| = {dev:.2e} ppm")
    print(f"\nVALIDATION {'PASS' if max_dev < 1e-3 else 'FAIL'}: "
          f"max dev {max_dev:.2e} ppm over {len(battery)} molecules")
    return max_dev < 1e-3


if __name__ == "__main__":
    if "--validate" in sys.argv:
        sys.exit(0 if validate() else 1)
    print("nothing to do; use --validate")
