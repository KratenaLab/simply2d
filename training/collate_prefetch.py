"""Background collate for GraphGPS training: the numpy part of graphgps_het.collate (index ranges, edge
remap, RWSE gather, padded SPD grid) runs in worker processes for the next batches while the GPU trains on the current
one; the main thread does the on-device gathers. Batches are identical to graphgps_het.collate.
"""
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
from graphgps_het import _ranges, _within, SPD_CAP, SPD_UNREACHABLE, collate, dist_codes  # noqa: E402

_W = {}


def _load_tables(store_path):
    p = Path(store_path)
    return {"nptr": np.load(p / "node_ptr.npy"), "eptr": np.load(p / "edge_ptr.npy"),
            "src": np.load(p / "edge_src.npy", mmap_mode="r"),
            "dst": np.load(p / "edge_dst.npy", mmap_mode="r"),
            "rwse": np.load(p / "pe" / "rwse.npy", mmap_mode="r"),
            "spd": np.load(p / "pe" / "spd.npy", mmap_mode="r"),
            "sptr": np.load(p / "pe" / "spd_ptr.npy"),
            "solvent": np.load(p / "solvent.npy") if (p / "solvent.npy").exists() else None,
            "topicity": np.load(p / "topicity.npy") if (p / "topicity.npy").exists() else None,
            "cxyz": np.load(p / "conf" / "xyz.npy", mmap_mode="r") if (p / "conf" / "xyz.npy").exists() else None,
            "cptr": np.load(p / "conf" / "ptr.npy") if (p / "conf" / "ptr.npy").exists() else None}


def _init(store_path):
    """Process-pool worker initialiser (one store per pool)."""
    _W.update(_load_tables(store_path))


def _build(gids, w=None, conf_k=None):
    """The numpy half of collate, for one sorted gid array. `w` = the store's
    tables (per Prefetcher instance in thread mode; the module global in a
    worker process). `conf_k`: per-graph conformer index (-1 = no 3D) from
    sample_conformers, or None for no 3D channel."""
    W = w if w is not None else _W
    nptr, eptr, sptr = W["nptr"], W["eptr"], W["sptr"]
    lens = (nptr[gids + 1] - nptr[gids]).astype(np.int64)
    B, N = len(gids), int(lens.max())
    node_idx = _ranges(nptr[gids], lens)
    within = _within(lens)
    batch_np = np.repeat(np.arange(B), lens)
    slot = batch_np * N + within
    elens = (eptr[gids + 1] - eptr[gids]).astype(np.int64)
    has_e = elens > 0
    e_idx = (_ranges(eptr[gids][has_e], elens[has_e]) if has_e.any()
             else np.zeros(0, dtype=np.int64))
    src_g = np.asarray(W["src"][e_idx], dtype=np.int64)
    dst_g = np.asarray(W["dst"][e_idx], dtype=np.int64)
    src = np.searchsorted(node_idx, src_g)
    dst = np.searchsorted(node_idx, dst_g)
    spd = np.full((B, N, N), SPD_CAP + 2, dtype=np.int16)
    spd_all = W["spd"]
    for b, g in enumerate(gids):
        n = int(lens[b])
        blk = np.asarray(spd_all[sptr[g]:sptr[g + 1]], dtype=np.int16).reshape(n, n)
        np.minimum(blk, SPD_CAP, out=blk)
        blk[blk == SPD_UNREACHABLE] = SPD_CAP + 1
        np.fill_diagonal(blk, SPD_CAP + 1)
        spd[b, :n, :n] = blk
    rwse = np.asarray(W["rwse"][node_idx])           # float16 rows, as stored
    out = dict(node_idx=node_idx, e_idx=e_idx, src=src, dst=dst, slot=slot,
               batch=batch_np, within=within, spd=spd, rwse=rwse, B=B, N=N)
    if W.get("solvent") is not None:
        out["solvent"] = W["solvent"][gids]
    if W.get("topicity") is not None:
        out["topo"] = W["topicity"][node_idx]
    if conf_k is not None and W.get("cxyz") is not None:
        dist = np.zeros((B, N, N), dtype=np.int16)
        for b, g in enumerate(gids):
            kk = int(conf_k[b])
            if kk < 0:
                continue
            n = int(lens[b])
            base = W["cptr"][g] + kk * n
            dist[b, :n, :n] = dist_codes(np.asarray(W["cxyz"][base:base + n], dtype=np.float32), n)
        out["dist"] = dist
    return out


def _finish(raw, store, device):
    """The on-device half: gathers from the store + host->device copies."""
    t = lambda a, d=torch.long: torch.as_tensor(a, dtype=d, device=device)
    ni, ei = t(raw["node_idx"]), t(raw["e_idx"])
    sdev = store.node.device
    ni_s = ni if sdev == ni.device else ni.to(sdev)
    ei_s = ei if sdev == ei.device else ei.to(sdev)
    B, N = raw["B"], raw["N"]
    pad_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    pad_mask[t(raw["batch"]), t(raw["within"])] = True
    extra = {}
    if "solvent" in raw:
        extra["solvent"] = t(raw["solvent"])
    if "topo" in raw:
        extra["topo"] = t(raw["topo"])
    if "dist" in raw:
        extra["dist_idx"] = torch.as_tensor(raw["dist"], device=device).long()
    return dict(
        nf=store.node[ni_s].float().to(device), ef=store.edge[ei_s].float().to(device),
        rwse=torch.as_tensor(raw["rwse"], device=device).float(),
        src=t(raw["src"]), dst=t(raw["dst"]), slot=t(raw["slot"]), batch=t(raw["batch"]),
        spd_idx=torch.as_tensor(raw["spd"], device=device).long(),
        pad_mask=pad_mask, B=B, N=N,
        y=store.y[ni_s].to(device), mask=store.mask[ni_s].to(device), **extra)


class Prefetcher:
    """mode="thread" (default): one background thread runs `_build` for the next
    `depth` batches -- no pickling, the numpy gathers release the GIL, and the
    3-4 ms of build hides behind the ~100 ms GPU step. mode="process": a pool
    of `procs` workers (pays ~2 MB of pickling per batch across Windows pipes
    and starves under other CPU load; measured slower here). procs=0: the
    synchronous reference collate."""

    def __init__(self, store_path, procs=1, depth=8, mode="thread"):
        self.store_path = str(store_path)
        self.procs, self.depth, self.mode = int(procs), int(depth), mode
        self.pool = None
        self.w = None                                   # per-instance tables (thread mode)
        if self.procs > 0 and mode == "process":
            self.pool = ProcessPoolExecutor(self.procs, initializer=_init, initargs=(self.store_path,))
        elif self.procs > 0:
            self.w = _load_tables(self.store_path)

    @staticmethod
    def _split(item):
        """A batch item is a gid array or a (gids, conf_k) pair."""
        if isinstance(item, tuple):
            return np.asarray(item[0], dtype=np.int64), (None if item[1] is None else np.asarray(item[1], dtype=np.int64))
        return np.asarray(item, dtype=np.int64), None

    def _iterate_thread(self, batches, store, device):
        import queue
        import threading
        q = queue.Queue(maxsize=self.depth)
        stop = object()

        def worker():
            try:
                for item in batches:
                    gids, ck = self._split(item)
                    q.put(_build(gids, self.w, ck))
            except Exception as e:          # surface worker errors in the consumer
                q.put(e)
            q.put(stop)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        while True:
            raw = q.get()
            if raw is stop:
                break
            if isinstance(raw, Exception):
                raise raw
            yield _finish(raw, store, device)
        th.join()

    def iterate(self, batches, store, device, pe=None):
        """Yield collated batches for `batches` (an iterable of sorted gid arrays), in order."""
        if self.procs <= 0:                                    # synchronous fallback
            from graphgps_het import load_pe
            from graphgps_het import load_conf
            pe = pe if pe is not None else load_pe(self.store_path)
            conf = load_conf(self.store_path)
            for item in batches:
                gids, ck = self._split(item)
                yield collate(store, pe, gids, device, conf=conf, conf_k=ck)
            return
        if self.pool is None:
            yield from self._iterate_thread(batches, store, device)
            return
        it = iter(batches)
        q = deque()

        def submit():
            try:
                item = next(it)
            except StopIteration:
                return False
            gids, ck = self._split(item)
            q.append(self.pool.submit(_build, gids, None, ck))
            return True

        for _ in range(self.depth):
            if not submit():
                break
        while q:
            raw = q.popleft().result()
            submit()
            yield _finish(raw, store, device)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None


def test_prefetch(store_path, n_batches=12, batch=192, procs=4, seed=0):
    """Tensor-for-tensor equality against the reference collate, plus timing."""
    from graphgps_het import load_pe
    from train_c13 import Store
    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = Store(device, store_path)
    pe = load_pe(store_path)
    rng = np.random.default_rng(seed)
    nn_ = store.n_nodes
    ok = np.flatnonzero((nn_ <= 128) & (np.diff(store.eptr) > 0))
    batches = [np.sort(rng.choice(ok, batch, replace=False)) for _ in range(n_batches)]
    from graphgps_het import load_conf, sample_conformers
    conf = load_conf(store_path)
    items = [(g, sample_conformers(conf, g, rng, p_drop=0.2)) for g in batches]
    pf = Prefetcher(store_path, procs=procs, depth=8)
    bad = 0
    for (gids, ck), b in zip(items, pf.iterate(items, store, device)):
        ref = collate(store, pe, gids, device, conf=conf, conf_k=ck)
        if conf is not None and "dist_idx" not in b:
            print("  MISMATCH: prefetched batch has no dist_idx"); bad += 1
        for k in ref:
            if k in ("B", "N"):
                same = ref[k] == b[k]
            else:
                same = (ref[k].shape == b[k].shape and ref[k].dtype == b[k].dtype
                        and bool(torch.equal(ref[k], b[k])))
            if not same:
                bad += 1
                print(f"  MISMATCH {k}: ref {getattr(ref[k], 'shape', ref[k])} {getattr(ref[k], 'dtype', '')}"
                      f" vs {getattr(b[k], 'shape', b[k])} {getattr(b[k], 'dtype', '')}")
    print(f"equality: {n_batches} batches x {len(ref)} keys, {bad} mismatches", flush=True)
    # timing: reference vs prefetched, 60 batches each, with a sync per batch
    tb = [np.sort(rng.choice(ok, batch, replace=False)) for _ in range(60)]
    t0 = time.time()
    for g in tb:
        collate(store, pe, g, device)
    if device == "cuda":
        torch.cuda.synchronize()
    t_ref = (time.time() - t0) / len(tb)
    t0 = time.time()
    for _ in pf.iterate(tb, store, device):
        pass
    if device == "cuda":
        torch.cuda.synchronize()
    t_pf = (time.time() - t0) / len(tb)
    pf.close()
    print(f"timing per batch of {batch}: reference collate {1000*t_ref:.1f} ms | "
          f"prefetched ({procs} procs) {1000*t_pf:.1f} ms (main-thread cost incl. waiting)", flush=True)
    return bad


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="store")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--batches", type=int, default=12)
    a = ap.parse_args()
    raise SystemExit(1 if test_prefetch(a.store, a.batches, procs=a.procs) else 0)
