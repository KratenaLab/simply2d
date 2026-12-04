"""NMRNet (Xu et al., Nat Comput Sci 2025) liquid-state 13C / 1H inference without Uni-Core.

Model = UniMatModel (unimol_large, 15 layers, 512 dim, 64 heads, gaussian kernel, no global distance)
rebuilt from unimol_tools' pure-torch ports of the Uni-Core modules (identical parameter names).
Input pipeline mirrors uninmr/tasks/uninmr.py + utils/data_preparation/nmrshiftdb2_2024.py:
AddHs -> ETKDG embed (seed) -> MMFF opt -> all atoms incl. H as tokens -> centre coords ->
[CLS] ... [SEP], pairwise distances, edge type = ti*V + tj -> node head on selected element.
Predictions are averaged over n_conf conformers (seeds 0..n_conf-1) and all fold checkpoints given.

usage: python -I run_nmrnet.py <weights_dir> <smi> <out.json> [n_conf=5] [check]
"""
import sys, os, json, glob, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from unimol_tools.models.transformers import TransformerEncoderWithPair
from unimol_tools.models.unimol import GaussianLayer, NonLinearHead

wdir, smi_path, out_path = sys.argv[1:4]
n_conf = int(sys.argv[4]) if len(sys.argv) > 4 else 5
torch.set_grad_enabled(False)

DICT = [l.split()[0] for l in open(os.path.join(wdir, 'mol_dict.txt')) if l.strip()]
DICT.append('[MASK]')  # added as special symbol in the task, as in the notebook
TOK = {s: i for i, s in enumerate(DICT)}
PAD, BOS, EOS, UNK = TOK['[PAD]'], TOK['[CLS]'], TOK['[SEP]'], TOK['[UNK]']
V = len(DICT)


class NodeHead(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.dense = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, n)

    def forward(self, x):
        return self.out_proj(torch.tanh(self.dense(x)))


class UniMat(nn.Module):
    def __init__(self, layers=15, d=512, ffn=2048, heads=64):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, d, PAD)
        self.encoder = TransformerEncoderWithPair(encoder_layers=layers, embed_dim=d, ffn_embed_dim=ffn,
                                                  attention_heads=heads, emb_dropout=0.1, dropout=0.1,
                                                  attention_dropout=0.1, activation_dropout=0.0,
                                                  max_seq_len=1024, activation_fn='gelu',
                                                  no_final_head_layer_norm=True)
        self.gbf_proj = NonLinearHead(128, heads, 'gelu')
        self.gbf = GaussianLayer(128, V * V)
        self.node_classification_heads = nn.ModuleDict({'nmr_head': NodeHead(d, 1)})

    def forward(self, tokens, dist, et, select):
        n = tokens.size(1)
        x = self.embed_tokens(tokens)
        g = self.gbf_proj(self.gbf(dist, et))
        bias = g.permute(0, 3, 1, 2).contiguous().view(-1, n, n)
        rep = self.encoder(x, padding_mask=None, attn_mask=bias)[0]
        return self.node_classification_heads['nmr_head'](rep[select == 1])


def load_scaler(path):
    import joblib
    sc = joblib.load(path)
    return float(np.ravel(sc.mean_)[0]), float(np.ravel(sc.scale_)[0])


def load_models(prefix):
    models = []
    for p in sorted(glob.glob(os.path.join(wdir, prefix + '_fold*.pt'))):
        st = torch.load(p, map_location='cpu', weights_only=False)
        sd = {}
        for k, v in st['model'].items():
            if k.startswith('classification_heads'):
                k = k.replace('classification_heads', 'node_classification_heads')
            sd[k] = v
        a = st.get('args')
        m = UniMat(layers=getattr(a, 'encoder_layers', 15) if a else 15)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        missing = [k for k in missing]
        unexpected = [k for k in unexpected if not k.startswith(('lm_head', 'pair2coord', 'dist_head'))]
        if missing or unexpected:
            raise RuntimeError(f'{p}: missing {missing[:5]} unexpected {unexpected[:5]}')
        m.eval()
        models.append(m)
        print('loaded', os.path.basename(p), 'selected_atom=', getattr(a, 'selected_atom', None),
              'remove_h=', getattr(a, 'remove_hydrogen', None), 'global_distance=', getattr(a, 'global_distance', None),
              'gaussian=', getattr(a, 'gaussian_kernel', None), 'max_atoms=', getattr(a, 'max_atoms', None), flush=True)
    return models


def conformers(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    out = []
    for seed in range(n_conf):
        mm = Chem.Mol(m)
        if AllChem.EmbedMolecule(mm, randomSeed=seed) != 0:
            if AllChem.EmbedMolecule(mm, randomSeed=seed, useRandomCoords=True) != 0:
                continue
        try:
            AllChem.MMFFOptimizeMolecule(mm)
        except Exception:
            pass
        out.append(mm.GetConformer().GetPositions())
    return m, out


def featurize(mol, pos, elem):
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    toks = [TOK.get(s, UNK) for s in syms]
    pos = pos - pos.mean(0)
    t = np.array([BOS] + toks + [EOS])
    c = np.vstack([np.zeros(3), pos, np.zeros(3)])
    # unicore DistanceDataset on coords before prepend, then PrependAndAppend2D with 0
    d_in = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    d = np.zeros((len(t), len(t)))
    d[1:-1, 1:-1] = d_in
    et = t[:, None] * V + t[None, :]
    sel = np.zeros(len(t), dtype=np.int64)
    sel[1:-1] = (np.array(toks) == TOK[elem]).astype(np.int64)
    T = lambda a, dt: torch.tensor(a, dtype=dt).unsqueeze(0)
    return T(t, torch.long), T(d, torch.float32), T(et, torch.long), T(sel, torch.long)


def main():
    mC, mH = load_models('C'), load_models('H')
    sC, sH = load_scaler(os.path.join(wdir, 'C_target_scaler.ss')), load_scaler(os.path.join(wdir, 'H_target_scaler.ss'))
    print('scalers C', sC, 'H', sH)
    smis = [l.strip().split()[0] for l in open(smi_path) if l.strip()]
    res, fails = {}, []
    CONF = None
    if os.environ.get("TIMING_CAP"):   # speed comparison: conformers in one capped helper process (same code, same seeds)
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from capped_map import capped_imap
        CONF = {i: (r if st == "ok" else None) for i, st, r in capped_imap(conformers, smis, workers=1, cap=float(os.environ["TIMING_CAP"]))}
    for k, s in enumerate(smis):
        try:
            if CONF is not None and CONF[k] is None:
                raise RuntimeError('conformers capped or failed')
            mol, confs = CONF[k] if CONF is not None else conformers(s)
            if not confs:
                raise RuntimeError('no conformer')
            n_heavy = Chem.MolFromSmiles(s).GetNumAtoms()
            entry = {}
            for elem, models, (mu, sd), key in (('C', mC, sC, '13C'), ('H', mH, sH, '1H')):
                idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == elem]
                if not idx:
                    entry[key] = {}
                    continue
                preds = []
                for pos in confs:
                    f = featurize(mol, pos, elem)
                    for m in models:
                        preds.append(m(*f).view(-1).numpy() * sd + mu)
                p = np.mean(preds, 0)
                if elem == 'C':
                    entry[key] = {str(i): round(float(v), 3) for i, v in zip(idx, p)}
                else:
                    acc = {}
                    for i, v in zip(idx, p):
                        par = mol.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
                        acc.setdefault(par, []).append(float(v))
                    entry[key] = {str(q): round(float(np.mean(v)), 3) for q, v in sorted(acc.items())}
                    assert all(q < n_heavy for q in acc)
            res[s] = entry
            print(k, s, len(confs), 'confs', flush=True)
        except Exception as ex:
            fails.append(s)
            print(k, s, 'FAILED', repr(ex), flush=True)
    json.dump(res, open(out_path, 'w'), indent=1)
    print('done', len(res), 'ok', len(fails), 'failed', fails)


if __name__ == "__main__":
    main()
