"""GraphGPS network of Simply2D (SI S4.3, Table S4.3).

A block is pre-LayerNorm: a bond-conditioned message-passing update, a global self-attention update with a learned
per-head bias on the shortest-path distance (SPD, capped at 20; separate fragments = 255), and a feed-forward update:
    h = h + MPNN(LN(h), edge_feat);  h = h + Attn(LN(h), spd_bias, pad_mask);  h = h + FFN(LN(h))
Nodes are kept concatenated for message passing and scattered into a padded (B, N, d) view only for attention. Atom
inputs are the store features plus the random-walk structural encoding (RWSE, k = 16, build_pe_sidecar.py) and a
learned embedding of the reported solvent class (solvents.py). The model is 2D (no conformers).
`hetero=True` adds a separate per-atom log-sigma head; the paper models use hetero=False. collate() builds a batch from
a store; load_pe() reads the encodings.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPD_UNREACHABLE = 255
SPD_CAP = 20
# 3D channel: interatomic distance -> code. 0 = no 3D / pad / self (a zero
# embedding), 1..DIST_BINS = 0.25 A bins up to DIST_MAX, DIST_BINS+1 = beyond.
DIST_BIN_A = 0.25
DIST_MAX_A = 10.0
DIST_BINS = int(DIST_MAX_A / DIST_BIN_A)   # 40
N_SOLVENTS = 13                              # solvents.py
N_TOPICITY = 4                               # topicity classes: 0 none, 1 pro-R, 2 pro-S, 3 unnamed (unused by the paper models)


class GPSBlock(nn.Module):
    def __init__(self, hid, heads, edge_dim, ffn_mult=2, dropout=0.0):
        super().__init__()
        self.hid, self.heads = hid, heads
        self.hd = hid // heads
        assert hid % heads == 0, "hid must divide by heads"

        # --- local: bond-conditioned message passing -----------------------
        self.ln_local = nn.LayerNorm(hid)
        self.msg_src = nn.Linear(hid, hid)
        self.msg_edge = nn.Linear(edge_dim, hid)
        self.msg_out = nn.Linear(hid, hid)

        # --- global: multi-head attention ----------------------------------
        self.ln_attn = nn.LayerNorm(hid)
        self.qkv = nn.Linear(hid, 3 * hid)
        self.attn_out = nn.Linear(hid, hid)

        # --- feed-forward ---------------------------------------------------
        self.ln_ffn = nn.LayerNorm(hid)
        self.ffn = nn.Sequential(
            nn.Linear(hid, ffn_mult * hid), nn.GELU(),
            nn.Linear(ffn_mult * hid, hid))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst, e, slot, batch, spd_bias, pad_mask, B, N):
        # ---- local ---------------------------------------------------------
        x = self.ln_local(h)
        m = self.msg_src(x)[src] * torch.sigmoid(self.msg_edge(e))
        # NOT zeros_like(x): under autocast LayerNorm returns fp32 while the
        # Linears return bf16, and index_add_ demands matching scalar types.
        agg = torch.zeros(x.shape, dtype=m.dtype, device=m.device)
        agg.index_add_(0, dst, m)
        h = h + self.drop(self.msg_out(F.gelu(agg)))

        # ---- global --------------------------------------------------------
        x = self.ln_attn(h)
        dense = x.new_zeros(B * N, self.hid)
        dense[slot] = x
        dense = dense.view(B, N, self.hid)

        qkv = self.qkv(dense).view(B, N, 3, self.heads, self.hd)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)          # (B, heads, N, hd)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        att = att + spd_bias                          # (B, heads, N, N)
        # padded columns must never receive mass
        att = att.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        att = att.softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, N, self.hid)

        h = h + self.drop(self.attn_out(out.reshape(B * N, self.hid)[slot]))

        # ---- ffn -----------------------------------------------------------
        return h + self.drop(self.ffn(self.ln_ffn(h)))


class GraphGPS(nn.Module):
    def __init__(self, node_dim=71, edge_dim=8, rwse_k=16, hid=512, heads=8,
                 depth=8, pred_hid=512, dropout=0.0, spd_cap=SPD_CAP,
                 hetero=False, solvent=False, dist3d=False, topicity=False):
        super().__init__()
        self.hid, self.heads, self.depth = hid, heads, depth
        self.hetero = hetero
        self.inp = nn.Linear(node_dim + rwse_k, hid)
        # CONDITIONING, both ZERO-INITIALISED so that a checkpoint without
        # these tables loads (strict=False) and predicts identically, and so
        # that solvent 0 ("unknown") and dist code 0
        # ("no 3D") are exactly the unconditioned model. Row 0 of each table
        # is kept at zero by masking, not by hoping the optimiser leaves it.
        self.use_solvent, self.use_dist3d = bool(solvent), bool(dist3d)
        if self.use_solvent:
            self.solv_emb = nn.Embedding(N_SOLVENTS, hid)
            nn.init.zeros_(self.solv_emb.weight)
        if self.use_dist3d:
            self.dist_emb = nn.Embedding(DIST_BINS + 2, heads)
            nn.init.zeros_(self.dist_emb.weight)
        self.use_topicity = bool(topicity)
        if self.use_topicity:
            self.topo_emb = nn.Embedding(N_TOPICITY, hid)
            nn.init.zeros_(self.topo_emb.weight)
            self.twin_head = nn.Sequential(nn.Linear(hid, pred_hid), nn.GELU(), nn.Linear(pred_hid, 1))
            nn.init.zeros_(self.twin_head[-1].weight)
            nn.init.zeros_(self.twin_head[-1].bias)
            self.twin_dmin = 0.0            # normalised units; set by the trainer
            self.twin_b0 = 0.0              # softplus bias giving the initial opening
            self.twin_detach = False
        # one learned scalar per (bond-distance, head); +2 slots for
        # "unreachable" and "self", so a separate fragment is a learned
        # relationship rather than an accidental zero.
        self.spd_emb = nn.Embedding(spd_cap + 3, heads)
        self.blocks = nn.ModuleList(
            [GPSBlock(hid, heads, edge_dim, dropout=dropout)
             for _ in range(depth)])
        self.ln_out = nn.LayerNorm(hid)
        self.head = nn.Sequential(
            nn.Linear(hid, pred_hid), nn.GELU(),
            nn.Linear(pred_hid, pred_hid), nn.GELU(),
            nn.Linear(pred_hid, 1))
        if hetero:
            self.sig_head = nn.Sequential(
                nn.Linear(hid, pred_hid), nn.GELU(),
                nn.Linear(pred_hid, 1))
            nn.init.zeros_(self.sig_head[-1].weight)
            nn.init.constant_(self.sig_head[-1].bias, -2.0)

    def encode(self, nf, rwse, src, dst, ef, slot, batch, spd_idx,
               pad_mask, B, N, solvent=None, dist_idx=None, topo=None):
        """The trunk: everything up to and including the output LayerNorm.
        Exposed so a separate head can be fitted on a FROZEN mean model (the
        post-hoc uncertainty head of the sigma-margin control, SI S5);
        `forward` is exactly encode -> head(s).
        `solvent`: (B,) int ids or None; `dist_idx`: (B, N, N) distance codes
        or None -- None is identical to all-zero (unconditioned)."""
        h = self.inp(torch.cat([nf, rwse], -1))
        if self.use_solvent and solvent is not None:
            se = self.solv_emb(solvent) * (solvent > 0).unsqueeze(-1).to(h.dtype)   # row 0 stays zero
            h = h + se[batch]
        if self.use_topicity and topo is not None:
            named = ((topo == 1) | (topo == 2)).unsqueeze(-1).to(h.dtype)
            h = h + self.topo_emb(topo) * named
        # (B, N, N) distance codes -> (B, heads, N, N) additive logit bias
        spd_bias = self.spd_emb(spd_idx).permute(0, 3, 1, 2)
        if self.use_dist3d and dist_idx is not None:
            de = self.dist_emb(dist_idx) * (dist_idx > 0).unsqueeze(-1).to(spd_bias.dtype)  # code 0 stays zero
            spd_bias = spd_bias + de.permute(0, 3, 1, 2)
        for blk in self.blocks:
            h = blk(h, src, dst, ef, slot, batch, spd_bias, pad_mask, B, N)
        return self.ln_out(h)

    def forward(self, nf, rwse, src, dst, ef, slot, batch, spd_idx,
                pad_mask, B, N, return_sigma=False, solvent=None, dist_idx=None, topo=None):
        z = self.encode(nf, rwse, src, dst, ef, slot, batch, spd_idx,
                        pad_mask, B, N, solvent=solvent, dist_idx=dist_idx, topo=topo)
        mu = self.head(z).squeeze(-1)
        if self.use_topicity and topo is not None:
            sgn = (topo == 1).to(mu.dtype) - (topo == 2).to(mu.dtype)      # +1 pro-R, -1 pro-S, 0 else
            zt = z.detach() if getattr(self, "twin_detach", False) else z
            delta = self.twin_dmin + torch.nn.functional.softplus(self.twin_head(zt).squeeze(-1) + self.twin_b0)
            mu = mu + sgn * delta
        if return_sigma:
            assert self.hetero, "model was built without a sigma head"
            return mu, self.sig_head(z).squeeze(-1)   # log-sigma, normalised
        return mu


def _ranges(starts, lens):
    """Concatenated arange(s, s+L) without a Python-level list comprehension."""
    total = int(lens.sum())
    out = np.ones(total, dtype=np.int64)
    ends = np.cumsum(lens)
    out[0] = starts[0]
    out[ends[:-1]] = starts[1:] - (starts[:-1] + lens[:-1]) + 1
    return np.cumsum(out)


def _within(lens):
    """Concatenated arange(L) for each L."""
    total = int(lens.sum())
    out = np.ones(total, dtype=np.int64)
    ends = np.cumsum(lens)
    out[0] = 0
    out[ends[:-1]] = 1 - lens[:-1]
    return np.cumsum(out)


def dist_codes(xyz, n):
    """(n, 3) float coordinates -> (n, n) int16 distance codes (self = 0)."""
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
    c = np.minimum((d / DIST_BIN_A).astype(np.int64) + 1, DIST_BINS + 1).astype(np.int16)
    np.fill_diagonal(c, 0)
    return c


def load_conf(store_path):
    """The optional 3D conformer sidecar (<store>/conf), or None if the store has none
    (the paper models are 2D and use none)."""
    from pathlib import Path
    p = Path(store_path) / "conf"
    if not (p / "xyz.npy").exists():
        return None
    return {"xyz": np.load(p / "xyz.npy", mmap_mode="r"), "ptr": np.load(p / "ptr.npy"),
            "k": np.load(p / "k.npy"), "pop": np.load(p / "pop.npy"), "pptr": np.load(p / "pptr.npy")}


def sample_conformers(conf, gids, rng, p_drop=0.0):
    """One conformer index per graph, drawn by Boltzmann population; -1 = no
    3D (no ensemble, or 3D-dropout with probability p_drop). Done by the
    CALLER so collate stays deterministic given (gids, conf_k)."""
    out = np.full(len(gids), -1, dtype=np.int64)
    if conf is None:
        return out
    k, pop, pptr = conf["k"], conf["pop"], conf["pptr"]
    for i, g in enumerate(gids):
        K = int(k[g])
        if K <= 0 or (p_drop > 0 and rng.random() < p_drop):
            continue
        w = np.asarray(pop[pptr[g]:pptr[g] + K], dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.full(K, 1.0 / K)
        out[i] = int(rng.choice(K, p=w))
    return out


def collate(store, pe, gids, device, conf=None, conf_k=None):
    """Pack graphs into the flat+padded pair the model consumes.
    With `conf` (load_conf) and `conf_k` (sample_conformers) the batch also
    carries `dist_idx` (B, N, N) distance codes; with a store that has
    solvent.npy it carries `solvent` (B,). Absent either, the model sees the
    unconditioned inputs (codes 0).

    `slot` is the whole trick: it maps each flat node onto its position in the
    dense (B*N) grid, so scatter is `dense[slot] = x` and gather is
    `dense[slot]`. Nothing else needs to know the padding exists.
    """
    nptr, sptr = store.nptr, pe["spd_ptr"]
    lens = (nptr[gids + 1] - nptr[gids]).astype(np.int64)
    B, N = len(gids), int(lens.max())

    node_idx = _ranges(nptr[gids], lens)
    within = _within(lens)
    batch_np = np.repeat(np.arange(B), lens)
    slot_np = batch_np * N + within

    # Edges, remapped from global node ids into this batch's flat numbering.
    # NOT via a full-size scatter array: `gids` is sorted so `node_idx` is
    # sorted, and searchsorted answers the same question in O(E log n) without
    # allocating and memsetting a node-count-sized int64 array on EVERY batch.
    eptr = store.eptr
    elens = (eptr[gids + 1] - eptr[gids]).astype(np.int64)
    has_e = elens > 0
    e_idx = (_ranges(eptr[gids][has_e], elens[has_e]) if has_e.any()
             else np.zeros(0, dtype=np.int64))

    t = lambda a, d=torch.long: torch.as_tensor(a, dtype=d, device=device)
    ni, ei = t(node_idx), t(e_idx)
    src_g = store.src[ei].long().cpu().numpy()
    dst_g = store.dst[ei].long().cpu().numpy()
    src = t(np.searchsorted(node_idx, src_g))
    dst = t(np.searchsorted(node_idx, dst_g))

    # SPD: per-graph n*n blocks -> a padded (B, N, N) code grid, assembled in
    # NUMPY and shipped in ONE transfer (a per-graph GPU op would cost B kernel
    # launches per batch for arrays of a few hundred bytes).
    # SELF gets its own code and PAD another, so the model never confuses
    # "same atom" with "one bond apart" or with padding.
    spd_np = np.full((B, N, N), SPD_CAP + 2, dtype=np.int64)
    for b, g in enumerate(gids):
        n = int(lens[b])
        blk = np.asarray(pe["spd"][sptr[g]:sptr[g + 1]],
                         dtype=np.int64).reshape(n, n)
        # codes: 1..SPD_CAP = distance in bonds, capped; atoms in separate fragments (SPD_UNREACHABLE) also get
        # SPD_CAP; the atom itself SPD_CAP + 1; padding SPD_CAP + 2. The released models were trained with this coding.
        np.minimum(blk, SPD_CAP, out=blk)
        np.fill_diagonal(blk, SPD_CAP + 1)
        spd_np[b, :n, :n] = blk
    spd = t(spd_np)

    pad_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    pad_mask[t(batch_np), t(within)] = True

    extra = {}
    solv = getattr(store, "solvent", None)
    if solv is not None:
        extra["solvent"] = t(solv[gids])
    topo = getattr(store, "topicity", None)
    if topo is not None:
        extra["topo"] = t(topo[node_idx])
    if conf is not None and conf_k is not None:
        dist_np = np.zeros((B, N, N), dtype=np.int16)
        for b, g in enumerate(gids):
            kk = int(conf_k[b])
            if kk < 0:
                continue
            n = int(lens[b])
            base = conf["ptr"][g] + kk * n
            xyz = np.asarray(conf["xyz"][base:base + n], dtype=np.float32)
            dist_np[b, :n, :n] = dist_codes(xyz, n)
        extra["dist_idx"] = torch.as_tensor(dist_np, device=device).long()

    return dict(
        nf=store.node[ni].float(), ef=store.edge[ei].float(),
        rwse=torch.as_tensor(np.asarray(pe["rwse"][node_idx]),
                             device=device).float(),
        src=src, dst=dst, slot=t(slot_np), batch=t(batch_np),
        spd_idx=spd, pad_mask=pad_mask, B=B, N=N,
        y=store.y[ni], mask=store.mask[ni], **extra)


def load_pe(store_path, mmap=False):
    """Load the PE sidecar. RESIDENT BY DEFAULT, and that is not a luxury:
    mmap makes every batch page-fault against disk for scattered rows, which
    on a 791 MB SPD array and a 947 MB RWSE array is a per-step disk read in
    the training loop. Together they are ~1.7 GB of host RAM, which is
    nothing next to what it costs to starve the GPU."""
    from pathlib import Path
    p = Path(store_path) / "pe"
    mode = "r" if mmap else None
    return {"rwse": np.load(p / "rwse.npy", mmap_mode=mode),
            "spd": np.load(p / "spd.npy", mmap_mode=mode),
            "spd_ptr": np.load(p / "spd_ptr.npy")}


def n_params(m):
    return sum(p.numel() for p in m.parameters())
