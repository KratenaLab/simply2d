"""PAGTN (path-augmented graph transformer) used for the PAGTN ablation arms and the SGNN 2022 reference
model, with the per-environment validation metric masked_metrics."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


NODE_DIM = 71
EDGE_DIM = 8
HID = 256
HEADS = 5
DEPTH = 5
PRED_HID = 512
S2S_ITERS = 3
D_IN = HID + NODE_DIM  # 327


class AttnLayer(nn.Module):
    # hid/edge_dim are parameters ONLY so capacity can be varied without a
    # second copy of the model. The defaults are the SGNN 2022 values, so an
    # AttnLayer() built with no arguments is the SGNN 2022 layer.
    def __init__(self, hid=HID, edge_dim=EDGE_DIM):
        super().__init__()
        # per-head shared weights on the hid-d head space (RefModel semantics)
        self.attn_src = nn.Linear(hid, hid)
        self.attn_dst = nn.Linear(hid, hid)
        self.attn_edg = nn.Linear(edge_dim, hid)
        self.attn_dot = nn.Linear(hid, 1)
        self.msg_dst = nn.Linear(hid, hid)
        self.msg_edg = nn.Linear(edge_dim, hid)
        self.wgt_n = nn.Linear(hid, hid)


def seg_softmax(score, index, n):
    """Softmax of score (E, ...) within segments given by index (E,)."""
    shp = (n,) + score.shape[1:]
    idx = index.view(-1, *([1] * (score.dim() - 1))).expand_as(score)
    maxv = torch.full(shp, -1e30, device=score.device, dtype=score.dtype)
    maxv.scatter_reduce_(0, idx, score, reduce="amax", include_self=True)
    e = torch.exp(score - maxv[index])
    sums = torch.zeros(shp, device=score.device, dtype=score.dtype)
    sums.index_add_(0, index, e)
    return e / (sums[index] + 1e-16)


class PAGTN(nn.Module):
    def __init__(self, node_dim=NODE_DIM, hid=HID, heads=HEADS, depth=DEPTH,
                 pred_hid=PRED_HID):
        super().__init__()
        # node_dim is a parameter so extra per-atom feature columns can be
        # appended (pagtn_solv.py appends the solvent embedding). hid/heads/
        # depth/pred_hid are parameters so capacity can be varied: the
        # architecture was sized for the nmrshiftdb2 corpus, the training
        # corpus here is about a hundred times larger.
        #
        # EVERY DEFAULT IS THE SGNN 2022 VALUE: PAGTN() with no arguments is
        # the SGNN 2022 network.
        self.node_dim = node_dim
        self.hid, self.heads, self.depth = hid, heads, depth
        self.pred_hid = pred_hid
        self.d_in = hid + node_dim
        d_in = self.d_in
        self.atom_inp = nn.Linear(node_dim, heads * hid)
        self.layers = nn.ModuleList([AttnLayer(hid) for _ in range(depth)])
        self.lstm = nn.LSTM(2 * d_in, d_in, 1)
        self.read1 = nn.Linear(3 * d_in, pred_hid)
        self.pre1 = nn.PReLU()
        self.read2 = nn.Linear(pred_hid, pred_hid)
        self.pre2 = nn.PReLU()
        self.read3 = nn.Linear(pred_hid, pred_hid)
        self.pre3 = nn.PReLU()
        self.read4 = nn.Linear(pred_hid, 1)

    def forward(self, x, src, dst, edge_attr, node_batch, n_graphs):
        V = x.shape[0]
        h0 = F.relu(self.atom_inp(x)).view(V, self.heads, self.hid)
        h = h0
        for lay in self.layers:
            s = lay.attn_src(h)
            d = lay.attn_dst(h)
            ee = lay.attn_edg(edge_attr)
            a = F.relu(s[src] + d[dst] + ee.unsqueeze(1))
            score = lay.attn_dot(a).squeeze(-1)          # (E,heads)
            alpha = seg_softmax(score, dst, V)
            m = lay.msg_dst(h)[src] + lay.msg_edg(edge_attr).unsqueeze(1)
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, alpha.unsqueeze(-1) * m)
            h = F.relu(agg + lay.wgt_n(h) + h0)
        node_emb = h.mean(1)                             # (V,HID)
        nf = torch.cat([node_emb, x], 1)                 # (V,327)

        dev = nf.device
        q_star = torch.zeros(n_graphs, 2 * self.d_in, device=dev)
        hh = torch.zeros(1, n_graphs, self.d_in, device=dev)
        cc = torch.zeros(1, n_graphs, self.d_in, device=dev)
        for _ in range(S2S_ITERS):
            q, (hh, cc) = self.lstm(q_star.unsqueeze(0), (hh, cc))
            qv = q.squeeze(0)                            # (G,327)
            e = (nf * qv[node_batch]).sum(-1)            # (V,)
            alpha_n = seg_softmax(e, node_batch, n_graphs)
            r = torch.zeros(n_graphs, self.d_in, device=dev)
            r.index_add_(0, node_batch, nf * alpha_n.unsqueeze(-1))
            q_star = torch.cat([qv, r], -1)
        zin = torch.cat([nf, q_star[node_batch]], 1)
        z = self.pre1(self.read1(zin))
        z = self.pre2(self.read2(z))
        z = self.pre3(self.read3(z))
        return self.read4(z).squeeze(-1)                 # (V,)


# ---------------------------------------------------------------------------
# Validation metric (per environment)
# ---------------------------------------------------------------------------


def masked_metrics(model, store, gids, y_mean, y_std, batch=64):
    model.eval()
    preds, truths = [], []
    for i in range(0, len(gids), batch):
        sub = gids[i:i + batch]
        node, edge, src, dst, y, mask, nb, G = store.batch(sub)
        out = model(node, src, dst, edge, nb, G) * y_std + y_mean
        p, t = out[mask].cpu(), y[mask].cpu()
        # Collapse symmetry-equivalent nuclei, which carry the SAME label, to
        # one environment. The key must include the graph: at 300k envs two
        # different molecules in the same batch routinely share a rounded
        # shift, and collapsing on the value alone would merge them and
        # silently under-report the environment count.
        nbm = nb[mask].cpu()
        key = torch.stack([nbm.to(t.dtype), t])
        uniq, inv = torch.unique(key, dim=1, return_inverse=True)
        pc = torch.zeros(uniq.shape[1], dtype=p.dtype).index_add_(0, inv, p)
        pc = pc / torch.bincount(inv, minlength=uniq.shape[1]).to(p.dtype)
        preds.append(pc)
        truths.append(uniq[1])
    p = torch.cat(preds).numpy()
    t = torch.cat(truths).numpy()
    err = np.abs(p - t)
    return (float(err.mean()), float(np.sqrt(((p - t) ** 2).mean())),
            float(np.median(err)), len(p))


# ---------------------------------------------------------------------------

