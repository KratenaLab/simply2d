# SGNN NMR predictor (SGNN 2022) — pure-torch reference implementation (no DGL).
#
# Reproduces:
#   1. The featurization of nmr_sgnn/data/nmrshiftdb2_get_data.py
#      (graph_representation='sparsified'): 71-d atom one-hots, 8-d bond
#      one-hots, edges = both directions of each heavy-atom bond.
#   2. The forward pass of nmr_sgnn/gnn_models/mpnn_proposed.py
#      (readout_mode='proposed_set2set'): PAGTN attention MPNN (5 layers,
#      5 heads x 256, residual to the initial embedding at every layer),
#      Set2Set (3 iters, LSTM 654->327), per-node MLP (981->512->512->512->1).
#   3. The exact data split of nmr_sgnn/train.py (fold_seed=1) to recover
#      the train_y_mean/train_y_std normalization (not stored in the .pt).
#
# Check: eval on the npz test fold must reproduce result.csv
# (1H fold 1: MAE 0.17504, RMSE 0.41007) up to MC-dropout noise.
#
# Modes:
#   recover-norm            print train_y_mean/std for both targets
#   eval --target 1H|13C    test-fold MAE/RMSE from npz features (eval mode)
#   goldens                 write reference JSON (features, layer traces, ppm) for a test SMILES set
#   featurize --smiles ..   dump features for SMILES
#   predict --smiles ..     end-to-end SMILES -> ppm
#
# Paths default to a checkout of the SGNN 2022 repository named by the environment variable SGNN_REPO
# (default ./sgnn).

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.environ.get("SGNN_REPO", "sgnn")
DATA = os.path.join(REPO, "nmr_sgnn", "data")
MODELS = os.path.join(REPO, "nmr_sgnn", "model")

# ---------------------------------------------------------------------------
# Featurization (same semantics as nmrshiftdb2_get_data.py)
# ---------------------------------------------------------------------------

ATOM_LIST = ['H', 'Li', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Al', 'Si', 'P',
             'S', 'Cl', 'K', 'Ti', 'Zn', 'Ge', 'As', 'Se', 'Br', 'Pd', 'Ag',
             'Sn', 'Sb', 'Te', 'I', 'Hg', 'Tl', 'Pb', 'Bi', 'Ga']
CHARGE_LIST = [1, 2, 3, -1, -2, -3, 0]
DEGREE_LIST = [1, 2, 3, 4, 5, 6, 0]
VALENCE_LIST = [1, 2, 3, 4, 5, 6, 0]
HYB_LIST = ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'S', 'UNSPECIFIED']
HYDROGEN_LIST = [1, 2, 3, 4, 0]
RINGSIZE_LIST = [3, 4, 5, 6, 7, 8]
BOND_LIST = ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC']

NODE_DIM = 71   # 32 + 6 + 6 + 5 + 4 + 6 + 2 + 2 + 6 + 2
EDGE_DIM = 8    # 4 + 2 + 2

_factory = None


def _feature_factory():
    global _factory
    if _factory is None:
        from rdkit import Chem, RDConfig
        from rdkit.Chem import ChemicalFeatures
        _factory = ChemicalFeatures.BuildFeatureFactory(
            os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef'))
    return _factory


def _donor_acceptor(mol):
    d_list, a_list = [], []
    for feat in _feature_factory().GetFeaturesForMol(mol):
        if feat.GetFamily() == 'Donor':
            d_list.append(feat.GetAtomIds()[0])
        if feat.GetFamily() == 'Acceptor':
            a_list.append(feat.GetAtomIds()[0])
    return d_list, a_list


def _one_hot(idx, n, drop_last=0):
    v = np.zeros(n, dtype=np.float32)
    v[idx] = 1.0
    if drop_last:
        v = v[:-drop_last]
    return v


def atom_features(mol, atom, d_list, a_list):
    """71-d one-hot, exactly as add_mol_sparsified_graph."""
    feats = [
        _one_hot(ATOM_LIST.index(atom.GetSymbol()), len(ATOM_LIST)),
        _one_hot(CHARGE_LIST.index(atom.GetFormalCharge()), len(CHARGE_LIST), 1),
        _one_hot(DEGREE_LIST.index(atom.GetDegree()), len(DEGREE_LIST), 1),
        _one_hot(HYB_LIST.index(str(atom.GetHybridization())), len(HYB_LIST), 2),
        _one_hot(HYDROGEN_LIST.index(atom.GetTotalNumHs(includeNeighbors=True)),
                 len(HYDROGEN_LIST), 1),
        _one_hot(VALENCE_LIST.index(atom.GetTotalValence()), len(VALENCE_LIST), 1),
        np.array([(atom.GetIdx() in d_list), (atom.GetIdx() in a_list)],
                 dtype=np.float32),
    ]
    if atom.HasProp('Chirality'):
        c = atom.GetProp('Chirality')
        feats.append(np.array([c == 'Tet_CW', c == 'Tet_CCW'], dtype=np.float32))
    else:
        feats.append(np.zeros(2, dtype=np.float32))
    feats.append(np.array([atom.IsInRingSize(s) for s in RINGSIZE_LIST],
                          dtype=np.float32))
    feats.append(np.array([atom.GetIsAromatic(), atom.IsInRing()],
                          dtype=np.float32))
    return np.concatenate(feats)


def bond_features(bond):
    b1 = _one_hot(BOND_LIST.index(str(bond.GetBondType())), len(BOND_LIST))
    if bond.HasProp('Stereochemistry'):
        s = bond.GetProp('Stereochemistry')
        b2 = np.array([s == 'Bond_Cis', s == 'Bond_Trans'], dtype=np.float32)
    else:
        b2 = np.zeros(2, dtype=np.float32)
    b3 = np.array([bond.IsInRing(), bond.GetIsConjugated()], dtype=np.float32)
    return np.concatenate([b1, b2, b3])


def mark_stereo(mol):
    """FindPotentialStereo -> 'Chirality'/'Stereochemistry' atom/bond props,
    exactly as nmr_sgnn preprocessing."""
    from rdkit import Chem
    si = Chem.FindPotentialStereo(mol)
    for element in si:
        if str(element.type) == 'Atom_Tetrahedral' and str(element.specified) == 'Specified':
            mol.GetAtomWithIdx(element.centeredOn).SetProp('Chirality', str(element.descriptor))
        elif str(element.type) == 'Bond_Double' and str(element.specified) == 'Specified':
            mol.GetBondWithIdx(element.centeredOn).SetProp('Stereochemistry', str(element.descriptor))


def featurize_mol(mol):
    """mol must be sanitized, stereo-marked, Hs removed. Returns
    (node_attr (V,71) f32, src (E,), dst (E,), edge_attr (E,8) f32)."""
    from rdkit import Chem
    d_list, a_list = _donor_acceptor(mol)
    node_attr = np.stack([atom_features(mol, a, d_list, a_list)
                          for a in mol.GetAtoms()]).astype(np.float32)
    n_bonds = mol.GetNumBonds()
    if n_bonds == 0:
        return node_attr, np.zeros(0, np.int64), np.zeros(0, np.int64), \
            np.zeros((0, EDGE_DIM), np.float32)
    e_rows = np.stack([bond_features(b) for b in mol.GetBonds()]).astype(np.float32)
    edge_attr = np.vstack([e_rows, e_rows])
    loc = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()]
                    for b in mol.GetBonds()], dtype=np.int64)
    src = np.hstack([loc[:, 0], loc[:, 1]])
    dst = np.hstack([loc[:, 1], loc[:, 0]])
    return node_attr, src, dst, edge_attr


def featurize_smiles(smi):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"unparseable SMILES {smi!r}")
    Chem.SanitizeMol(mol)
    mark_stereo(mol)
    mol = Chem.RemoveHs(mol)
    return featurize_mol(mol)


# ---------------------------------------------------------------------------
# Reference model (pure torch, single molecule, eval mode, no dropout)
# ---------------------------------------------------------------------------

class RefModel:
    HID = 256
    HEADS = 5
    DEPTH = 5
    PRED_HID = 512

    def __init__(self, pt_path):
        sd = torch.load(pt_path, map_location='cpu')
        self.sd = sd
        lstm = torch.nn.LSTM(2 * (self.HID + NODE_DIM), self.HID + NODE_DIM, 1)
        lstm.weight_ih_l0.data = sd['readout_g.lstm.weight_ih_l0']
        lstm.weight_hh_l0.data = sd['readout_g.lstm.weight_hh_l0']
        lstm.bias_ih_l0.data = sd['readout_g.lstm.bias_ih_l0']
        lstm.bias_hh_l0.data = sd['readout_g.lstm.bias_hh_l0']
        self.lstm = lstm

    def _lin(self, x, name):
        w = self.sd[name + '.weight']
        b = self.sd[name + '.bias']
        return x @ w.t() + b

    def forward(self, node_attr, src, dst, edge_attr, trace=None):
        V = node_attr.shape[0]
        x = torch.from_numpy(node_attr).float()
        eattr = torch.from_numpy(edge_attr).float()

        h0 = F.relu(self._lin(x, 'gnn.atom_inp')).view(V, self.HEADS, self.HID)
        h = h0
        if trace is not None:
            trace['h0'] = h0.detach().numpy()
        for i in range(self.DEPTH):
            p = f'gnn.model.{i}.'
            s = self._lin(h, p + 'attn_src')          # (V,heads,H)
            d = self._lin(h, p + 'attn_dst')
            ee = self._lin(eattr, p + 'attn_edg')     # (E,H)
            # attention logits per edge (u->v): attn_src(h_u)+attn_dst(h_v)+attn_edg(e)
            a = F.relu(s[src] + d[dst] + ee.unsqueeze(1))
            score = self._lin(a, p + 'attn_dot').squeeze(-1)   # (E,heads)
            # edge_softmax: normalize over edges into the same dst, per head
            alpha = torch.zeros_like(score)
            for v in range(V):
                m = dst == v
                if m.any():
                    alpha[m] = torch.softmax(score[m], dim=0)
            # message: msg_dst(h_u) + msg_edg(e)
            m = self._lin(h, p + 'msg_dst')[src] + \
                self._lin(eattr, p + 'msg_edg').unsqueeze(1)
            msg = alpha.unsqueeze(-1) * m
            agg = torch.zeros_like(h)
            agg.index_add_(0, torch.as_tensor(dst), msg)
            h = F.relu(agg + self._lin(h, p + 'wgt_n') + h0)
            if trace is not None:
                trace[f'h{i + 1}'] = h.detach().numpy()

        node_emb = h.mean(1)                          # (V,HID)
        nf = torch.cat([node_emb, x], 1)              # (V,HID+71)
        d_in = self.HID + NODE_DIM                    # 327

        q_star = torch.zeros(2 * d_in)
        hh = torch.zeros(1, 1, d_in)
        cc = torch.zeros(1, 1, d_in)
        for it in range(3):
            q, (hh, cc) = self.lstm(q_star.view(1, 1, 2 * d_in), (hh, cc))
            qv = q.view(d_in)
            e = (nf * qv).sum(-1)                     # (V,)
            alpha_n = torch.softmax(e, dim=0)
            r = (nf * alpha_n.unsqueeze(-1)).sum(0)   # (d_in,)
            q_star = torch.cat([qv, r])
            if trace is not None:
                trace[f'qstar{it + 1}'] = q_star.detach().numpy()
        if trace is not None:
            trace['node_emb'] = node_emb.detach().numpy()

        zin = torch.cat([nf, q_star.unsqueeze(0).expand(V, 2 * d_in)], 1)
        z = F.prelu(self._lin(zin, 'readout_n.0'),
                    self.sd['readout_n.1.weight'])
        if trace is not None:
            trace['z1'] = z.detach().numpy()
        z = F.prelu(self._lin(z, 'readout_n.3'), self.sd['readout_n.4.weight'])
        z = F.prelu(self._lin(z, 'readout_n.6'), self.sd['readout_n.7.weight'])
        out = self._lin(z, 'readout_n.9').squeeze(-1)
        if trace is not None:
            trace['out_norm'] = out.detach().numpy()
        return out.detach().numpy()


# ---------------------------------------------------------------------------
# npz dataset access + exact split replication (fold_seed=1)
# ---------------------------------------------------------------------------

def load_npz(target):
    path = os.path.join(DATA, f'nmrshiftdb2_graph_sparsified_{target}.npz')
    [mol_dict] = np.load(path, allow_pickle=True)['data']
    return mol_dict


def fold_indices(n_mols):
    """Replicates RandomSplitter.k_fold_split(k=10, random_state=27407)
    and split_dataset([0.95,0.05], shuffle, random_state=27407+fold_seed).
    Returns dict of index arrays per fold."""
    perm = np.random.RandomState(seed=27407).permutation(n_mols)
    folds = {}
    for i in range(10):
        frac = 1.0 / 10
        lengths = (n_mols * np.array([i * frac, frac, 1.0 - (i + 1) * frac])).astype(int)
        lengths[-1] = n_mols - np.sum(lengths[:-1])
        # indices_split takes consecutive chunks [offset-length:offset]
        o1, o2, o3 = lengths[0], lengths[0] + lengths[1], n_mols
        train1 = perm[:o1]
        test = perm[o1:o2]
        train2 = perm[o2:]
        trainval = np.concatenate([train1, train2]).astype(np.int64)
        # split_dataset(trainval, [0.95, 0.05], shuffle, 27407+i)
        m = len(trainval)
        perm2 = np.random.RandomState(seed=27407 + i).permutation(m)
        n_train = int(m * 0.95)
        folds[i] = {
            'train': trainval[perm2[:n_train]],
            'val': trainval[perm2[n_train:]],
            'test': test,
        }
    return folds


def mol_slices(mol_dict, idx):
    n_csum = np.concatenate([[0], np.cumsum(mol_dict['n_node'])])
    e_csum = np.concatenate([[0], np.cumsum(mol_dict['n_edge'])])
    return (n_csum[idx], n_csum[idx + 1]), (e_csum[idx], e_csum[idx + 1])


def get_mol(mol_dict, idx):
    (n0, n1), (e0, e1) = mol_slices(mol_dict, idx)
    node_attr = mol_dict['node_attr'][n0:n1].astype(np.float32)
    edge_attr = mol_dict['edge_attr'][e0:e1].astype(np.float32)
    src = mol_dict['src'][e0:e1].astype(np.int64)
    dst = mol_dict['dst'][e0:e1].astype(np.int64)
    mask = mol_dict['mask'][n0:n1].astype(bool)
    shift = mol_dict['shift'][idx] if mol_dict['shift'].dtype == object \
        else mol_dict['shift'][n0:n1]
    return node_attr, src, dst, edge_attr, mask, shift


def per_atom_targets_1h(mol_dict, idx):
    """Replicates GraphDataset.__getitem__ for 1H:
    shift (per-atom mean), numHs + flat individual shift list for masked."""
    _, _, _, _, mask, shift = get_mol(mol_dict, idx)
    rows = [np.atleast_1d(np.asarray(s, dtype=np.float64)) for s in shift]
    mean_per_atom = np.array([r.mean() for r in rows])
    num_h = np.array([len(r) for r in rows])[mask]
    flat = np.concatenate([r for r in rows])[np.repeat(mask, [len(r) for r in rows])] \
        if mask.any() else np.zeros(0)
    return mean_per_atom, mask, num_h, flat


def recover_norm():
    out = {}
    for target in ['13C', '1H']:
        mol_dict = load_npz(target)
        folds = fold_indices(len(mol_dict['n_node']))
        tr = folds[1]['train']
        ys = []
        for idx in tr:
            if target == '13C':
                _, _, _, _, mask, shift = get_mol(mol_dict, idx)
                ys.append(np.asarray(shift, dtype=np.float64)[mask])
            else:
                mean_per_atom, mask, _, _ = per_atom_targets_1h(mol_dict, idx)
                ys.append(mean_per_atom[mask])
        y = np.concatenate(ys)
        out[target] = (float(y.mean()), float(y.std()))
        print(f"{target}: train_y_mean={y.mean():.8f} train_y_std={y.std():.8f} "
              f"(n={len(y)} from {len(tr)} mols)")
    return out


def eval_test_fold(target, limit=None):
    mol_dict = load_npz(target)
    folds = fold_indices(len(mol_dict['n_node']))
    test = folds[1]['test'][:limit]
    model = RefModel(os.path.join(
        MODELS, f'{target}_sparsified_proposed_proposed_set2set_1.pt'))
    # recover norm from the train fold (as train.py does)
    tr = folds[1]['train']
    ys = []
    for idx in tr:
        if target == '13C':
            _, _, _, _, mask, shift = get_mol(mol_dict, idx)
            ys.append(np.asarray(shift, dtype=np.float64)[mask])
        else:
            mpa, mask, _, _ = per_atom_targets_1h(mol_dict, idx)
            ys.append(mpa[mask])
    y_tr = np.concatenate(ys)
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())

    preds, truths = [], []
    for idx in test:
        node_attr, src, dst, edge_attr, mask, _ = get_mol(mol_dict, idx)
        pred = model.forward(node_attr, src, dst, edge_attr) * y_std + y_mean
        if target == '13C':
            _, _, _, _, _, shift = get_mol(mol_dict, idx)
            truths.append(np.asarray(shift, dtype=np.float64)[mask])
            preds.append(pred[mask])
        else:
            _, mask2, num_h, flat = per_atom_targets_1h(mol_dict, idx)
            truths.append(flat)
            preds.append(np.repeat(pred[mask2], num_h))
    p = np.concatenate(preds)
    t = np.concatenate(truths)
    mae = float(np.mean(np.abs(p - t)))
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    print(f"{target} fold 1 test ({len(test)} mols): MAE={mae:.5f} RMSE={rmse:.5f} "
          f"(y_mean={y_mean:.4f} y_std={y_std:.4f})")
    if target == '1H':
        print("result.csv reference:    MAE=0.17505 RMSE=0.41007 (30-pass MC dropout)")
    return mae, rmse


# ---------------------------------------------------------------------------
# Reference dumps (features, per-layer traces and predictions as JSON)
# ---------------------------------------------------------------------------

GOLDEN_SMILES = [
    # simple
    "CCO", "CC(=O)O", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O",
    # stereo (tetrahedral)
    "C[C@H](O)C(=O)O", "C[C@@H](N)C(=O)O", "O=C[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
    # E/Z
    "C/C=C/C", "C/C=C\\C", "C/C=C/C(=O)O",
    # hetero + aromatic + donors/acceptors
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "c1cc[nH]c1", "Oc1ccc(cc1)C(=O)O",
    "C[N+](C)(C)CCO", "C[S+]([O-])C", "O=S(=O)(O)c1ccccc1",
    # rings / fused / larger / ring sizes 7-8
    "C1CCC2CCCCC2C1", "C1CC1", "c1ccc2ccccc2c1", "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "C1CCCCCC1", "C1CCCCCCC1",
    # halides / P / Si / S / heteroaromatic
    "CCCl", "CCBr", "CCI", "CP(C)(C)(C)", "C[Si](C)(C)C", "c1ccoc1", "c1ccsc1",
    # charged / unusual / stereo drug-like
    "[NH3+]CC(=O)[O-]", "CC(=O)[O-]", "[Na+]", "C[Se]C",
    "CN1CCC[C@H]1c1cccnc1", "C/C(=C(\\c1ccccc1)c2ccccc2)c3ccccc3",
]


def dump_goldens(norm, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for target in ['13C', '1H']:
        model = RefModel(os.path.join(
            MODELS, f'{target}_sparsified_proposed_proposed_set2set_1.pt'))
        y_mean, y_std = norm[target]
        mols = []
        for smi in GOLDEN_SMILES:
            try:
                node_attr, src, dst, edge_attr = featurize_smiles(smi)
            except Exception as ex:
                print(f"  skip {smi}: {ex}")
                continue
            trace = {}
            pred_n = model.forward(node_attr, src, dst, edge_attr, trace=trace)
            mols.append({
                'smiles': smi,
                'node_attr': node_attr.astype(int).tolist(),
                'src': src.tolist(), 'dst': dst.tolist(),
                'edge_attr': edge_attr.astype(int).tolist(),
                'pred_norm': pred_n.tolist(),
                'pred_ppm': (pred_n * y_std + y_mean).tolist(),
                'trace': {k: v.tolist() for k, v in trace.items()},
            })
        doc = {'target': target, 'y_mean': y_mean, 'y_std': y_std,
               'node_dim': NODE_DIM, 'edge_dim': EDGE_DIM, 'mols': mols}
        path = os.path.join(out_dir, f'sgnn_goldens_{target}.json')
        with open(path, 'w') as f:
            json.dump(doc, f)
        print(f"wrote {path} ({len(mols)} mols)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['recover-norm', 'eval', 'goldens',
                                     'featurize', 'predict'])
    ap.add_argument('--target', default='1H')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--smiles', default=None)
    ap.add_argument('--out', default='sgnn_reference_json')
    args = ap.parse_args()

    if args.mode == 'recover-norm':
        recover_norm()
    elif args.mode == 'eval':
        eval_test_fold(args.target, args.limit)
    elif args.mode == 'goldens':
        norm = recover_norm()
        dump_goldens(norm, args.out)
    elif args.mode in ('featurize', 'predict'):
        if not args.smiles:
            raise SystemExit("--smiles required")
        norm = recover_norm()
        for target in ['13C', '1H']:
            model = RefModel(os.path.join(
                MODELS, f'{target}_sparsified_proposed_proposed_set2set_1.pt'))
            y_mean, y_std = norm[target]
            for smi in args.smiles.split('|'):
                node_attr, src, dst, edge_attr = featurize_smiles(smi)
                if args.mode == 'featurize':
                    print(target, smi, 'node_attr:')
                    print(node_attr.astype(int))
                    print('src', src.tolist(), 'dst', dst.tolist())
                    print(edge_attr.astype(int))
                else:
                    pred = model.forward(node_attr, src, dst, edge_attr)
                    ppm = pred * y_std + y_mean
                    print(f"{target} {smi}: " +
                          " ".join(f"{v:.4f}" for v in ppm))


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    main()
