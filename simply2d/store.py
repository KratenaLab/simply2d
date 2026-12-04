"""On-disk graph store (node/edge arrays, labels, split) and batch assembly for training and prediction."""
from pathlib import Path

import numpy as np
import torch


class Store:
    """Graph store on the GPU: uint8 features cast to float per batch."""

    def __init__(self, device, path, split_file="split.npy"):
        # split_file defaults to the molecule-grouped split (split.npy) every
        # reported number was computed on; another split file in the store
        # folder can be selected explicitly.
        p = Path(path)
        self.device = device
        self.node = torch.from_numpy(np.load(p / "node_feat.npy")).to(device)
        self.edge = torch.from_numpy(np.load(p / "edge_feat.npy")).to(device)
        self.src = torch.from_numpy(np.load(p / "edge_src.npy")).to(device)
        self.dst = torch.from_numpy(np.load(p / "edge_dst.npy")).to(device)
        self.y = torch.from_numpy(np.load(p / "y.npy")).to(device)
        self.mask = torch.from_numpy(np.load(p / "mask.npy")).to(device)
        self.nptr = np.load(p / "node_ptr.npy")
        self.eptr = np.load(p / "edge_ptr.npy")
        self.split = np.load(p / split_file)
        self.split_file = split_file
        # per-graph solvent id (solvent.npy, written by build_store.py); None
        # when the store has none -- collate then emits no `solvent` key
        self.solvent = (np.load(p / "solvent.npy") if (p / "solvent.npy").exists()
                        else None)
        # optional per-node diastereotopic-twin flag (topicity.npy; not used by
        # the paper models), or None
        self.topicity = (np.load(p / "topicity.npy") if (p / "topicity.npy").exists()
                         else None)
        self.n_nodes = np.diff(self.nptr)
        self.n_edges = np.diff(self.eptr)
        gb = (self.node.nbytes + self.edge.nbytes + self.src.nbytes
              + self.dst.nbytes + self.y.nbytes + self.mask.nbytes) / 1e9
        print(f"store: {len(self.split):,} graphs, {self.node.shape[0]:,} nodes, "
              f"{int(self.mask.sum()):,} labelled, {gb:.2f} GB on {device}"
              f"  [split {split_file}]", flush=True)

    def graphs_of_split(self, sid):
        if isinstance(sid, (list, tuple, set, np.ndarray)):
            return np.where(np.isin(self.split, list(sid)))[0]
        return np.where(self.split == sid)[0]

    def y_stats(self, gids):
        idx = torch.from_numpy(self._node_index(gids)).to(self.device)
        m = self.mask[idx]
        ys = self.y[idx][m]
        return float(ys.mean()), float(ys.std())

    @staticmethod
    def _ragged(starts, lens):
        """Concatenation of arange(start, start+len) for every (start, len)."""
        total = int(lens.sum())
        if total == 0:
            return np.empty(0, np.int64)
        off = np.zeros(len(lens), np.int64)
        np.cumsum(lens[:-1], out=off[1:])
        return np.repeat(starts - off, lens) + np.arange(total, dtype=np.int64)

    def _node_index(self, gids):
        return self._ragged(self.nptr[gids], self.n_nodes[gids])

    def batch(self, gids):
        dev = self.device
        ns = self.n_nodes[gids]
        es = self.n_edges[gids]
        nidx = self._node_index(gids)
        eidx = self._ragged(self.eptr[gids], es)
        # batch-local node id = global id - graph node start + graph offset
        n_off = np.zeros(len(gids), np.int64)
        np.cumsum(ns[:-1], out=n_off[1:])
        shift = np.repeat(n_off - self.nptr[gids], es)

        nidx_t = torch.from_numpy(nidx).to(dev, non_blocking=True)
        eidx_t = torch.from_numpy(eidx).to(dev, non_blocking=True)
        shift_t = torch.from_numpy(shift).to(dev, non_blocking=True)
        node = self.node[nidx_t].float()
        edge = self.edge[eidx_t].float()
        src = self.src[eidx_t].long() + shift_t
        dst = self.dst[eidx_t].long() + shift_t
        nb = torch.from_numpy(
            np.repeat(np.arange(len(gids)), ns)).to(dev, non_blocking=True)
        return (node, edge, src, dst, self.y[nidx_t], self.mask[nidx_t], nb,
                len(gids))
