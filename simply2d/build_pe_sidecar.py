"""Positional / structural encodings of a store (SI S4.1): per atom the random-walk return probabilities for
k = 1..16 (RWSE) and per graph the shortest-path distance matrix in bonds (SPD, capped; unreachable = 255), written to
<store>/pe/. Neither needs conformers.

  python build_pe_sidecar.py --store <store> [--k 16 --cap 20]
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

STORE = Path("store")
K_DEFAULT = 16
SPD_CAP = 20          # distances above this saturate; 255 stays "unreachable"
UNREACHABLE = 255


def _rwse_and_spd(args):
    """One graph: (N, edges local) -> (rwse [N,K] float16, spd [N*N] uint8)."""
    n, src, dst, K, cap = args
    A = np.zeros((n, n), dtype=np.float64)
    A[src, dst] = 1.0
    A[dst, src] = 1.0          # symmetrise; the store may hold one direction
    np.fill_diagonal(A, 0.0)

    deg = A.sum(1)
    # An isolated atom has no walk to return on. Its RWSE is zero, which is a
    # true statement about it, and 1/0 is not.
    inv = np.zeros(n)
    nz = deg > 0
    inv[nz] = 1.0 / deg[nz]
    P = A * inv[:, None]

    rwse = np.zeros((n, K), dtype=np.float32)
    M = P.copy()
    for k in range(K):
        rwse[:, k] = np.diag(M)
        if k + 1 < K:
            M = M @ P

    # BFS from every atom, vectorised as a frontier expansion over the whole
    # adjacency at once: N rounds of an N x N boolean matmul beats N separate
    # BFS traversals at these sizes (mean N is 24).
    spd = np.full((n, n), UNREACHABLE, dtype=np.uint8)
    Ab = A > 0
    reach = np.eye(n, dtype=bool)
    spd[reach] = 0
    frontier = reach.copy()
    for d in range(1, cap + 1):
        frontier = (frontier @ Ab) & ~reach
        if not frontier.any():
            break
        spd[frontier] = d
        reach |= frontier
    return rwse.astype(np.float16), spd.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--out", type=Path, default=None,
                    help="default <store>/pe")
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--cap", type=int, default=SPD_CAP)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = a.out or (a.store / "pe")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    nptr = np.load(a.store / "node_ptr.npy")
    eptr = np.load(a.store / "edge_ptr.npy")
    src = np.load(a.store / "edge_src.npy")
    dst = np.load(a.store / "edge_dst.npy")
    n_graphs = len(nptr) - 1
    if a.limit:
        n_graphs = min(n_graphs, a.limit)
    n_nodes = int(nptr[n_graphs])
    print(f"store {a.store}: {len(nptr) - 1:,} graphs; building "
          f"{n_graphs:,}  ({time.time() - t0:.0f}s)", flush=True)

    sizes = np.diff(nptr[:n_graphs + 1])
    spd_ptr = np.zeros(n_graphs + 1, dtype=np.int64)
    np.cumsum(sizes.astype(np.int64) ** 2, out=spd_ptr[1:])
    print(f"  rwse  {n_nodes:,} x {a.k} fp16 = "
          f"{n_nodes * a.k * 2 / 1e9:.2f} GB")
    print(f"  spd   {spd_ptr[-1]:,} uint8 = {spd_ptr[-1] / 1e9:.2f} GB",
          flush=True)

    rwse = np.zeros((n_nodes, a.k), dtype=np.float16)
    spd = np.zeros(int(spd_ptr[-1]), dtype=np.uint8)

    def jobs():
        for g in range(n_graphs):
            lo, hi = int(nptr[g]), int(nptr[g + 1])
            e0, e1 = int(eptr[g]), int(eptr[g + 1])
            yield (hi - lo,
                   (src[e0:e1] - lo).astype(np.int64),
                   (dst[e0:e1] - lo).astype(np.int64),
                   a.k, a.cap)

    t0 = time.time()
    with Pool(a.procs) as pool:
        for g, (r, s) in enumerate(
                pool.imap(_rwse_and_spd, jobs(), chunksize=256)):
            rwse[nptr[g]:nptr[g + 1]] = r
            spd[spd_ptr[g]:spd_ptr[g + 1]] = s
            if (g + 1) % 100000 == 0:
                el = time.time() - t0
                print(f"  {g + 1:,}/{n_graphs:,} "
                      f"({(g + 1) / el:.0f}/s, "
                      f"{(n_graphs - g - 1) / ((g + 1) / el) / 60:.0f} min "
                      f"left)", flush=True)

    np.save(out / "rwse.npy", rwse)
    np.save(out / "spd.npy", spd)
    np.save(out / "spd_ptr.npy", spd_ptr)
    (out / "meta.json").write_text(json.dumps({
        "k": a.k, "spd_cap": a.cap, "unreachable": UNREACHABLE,
        "store": str(a.store), "n_graphs": n_graphs, "n_nodes": n_nodes,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=1), encoding="utf-8")

    frac = float((spd == UNREACHABLE).mean())
    print(f"\nwrote {out}  ({time.time() - t0:.0f}s)")
    print(f"  rwse k=1 mean {float(rwse[:, 0].astype(np.float32).mean()):.4f} "
          f"(0 expected: no 1-step return without a self-loop)")
    print(f"  rwse k=2 mean {float(rwse[:, 1].astype(np.float32).mean()):.4f}")
    print(f"  spd unreachable pairs {frac * 100:.2f} %  "
          f"(salts and other multi-fragment records)")
    print(f"  spd max finite {int(spd[spd != UNREACHABLE].max())}")


if __name__ == "__main__":
    main()
