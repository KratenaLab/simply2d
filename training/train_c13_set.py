"""Set supervision for 13C (SI S4.4): SetSupervision loads a store's set-supervision file; set_batch and
set_loss match predicted environments to printed lines without an assignment. Square records: sorted-to-sorted (1-D
optimal transport with a convex cost is monotone). Records with surplus lines or missing carbons: exact L1 dynamic
programmes in which an unmatched line or carbon costs nothing.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_c13 import Store, _ckpt_path  # noqa: E402
from pagtn import PAGTN  # noqa: E402
from nonsquare_match import degenerate_cost, inject_cost  # noqa: E402

KIND_SETS = {"square": (0,), "all": (0, 1, 2)}


class SetSupervision:
    """Peak lists aligned to the store, grouped into carbon environments."""

    def __init__(self, store_path, device, npz="setsup.npz",
                 kinds=(0,)):
        z = np.load(Path(store_path) / npz)
        self.graph = z["graph"]
        self.cnode = z["carbon_node"]
        self.cgid = z["carbon_gid"]
        self.cptr = z["carbon_ptr"]
        self.peaks = z["peaks"]
        self.pptr = z["peak_ptr"]
        self.device = device
        self.kind = (z["kind"] if "kind" in z.files
                     else np.zeros(len(self.graph), np.int8))
        if set(np.unique(self.kind).tolist()) - set(kinds):
            keep = np.isin(self.kind, list(kinds))
            n_drop = int((~keep).sum())
            if n_drop:
                idx = np.flatnonzero(keep)
                cp, pp = self.cptr, self.pptr
                take = Store._ragged(cp[idx], (cp[idx + 1] - cp[idx]))
                takep = Store._ragged(pp[idx], (pp[idx + 1] - pp[idx]))
                self.graph, self.kind = self.graph[idx], self.kind[idx]
                self.cnode, self.cgid = self.cnode[take], self.cgid[take]
                self.peaks = self.peaks[takep]
                self.cptr = np.concatenate(
                    [[0], np.cumsum(cp[idx + 1] - cp[idx])])
                self.pptr = np.concatenate(
                    [[0], np.cumsum(pp[idx + 1] - pp[idx])])
                print(f"  dropped {n_drop:,} spectra of kinds outside "
                      f"{kinds}", flush=True)

        self.nenv = (np.maximum.reduceat(self.cgid, self.cptr[:-1])
                     .astype(np.int64) + 1)
        self.npk = np.diff(self.pptr).astype(np.int64)
        bad = int((self.nenv != self.npk)[self.kind == 0].sum())
        assert bad == 0, f"{bad} square spectra have n_env != n_peaks"
        print(f"set supervision: {len(self.graph):,} spectra over "
              f"{len(set(self.graph.tolist())):,} molecules, "
              f"{len(self.peaks):,} peaks", flush=True)
        for k, nm in ((0, "square"), (1, "degenerate"), (2, "extra-peak")):
            n = int((self.kind == k).sum())
            if n:
                print(f"    kind {k} {nm:11s}: {n:,} spectra", flush=True)

    def of_graphs(self, keep):
        """Indices of spectra whose molecule is in `keep` (a set of gids)."""
        return np.flatnonzero(np.isin(self.graph, list(keep)))


def set_batch(ss, spec_ids, node_offset_of_graph):
    """numpy-side assembly for one batch of spectra.

    Kept OFF the GPU and out of a per-spectrum loop on purpose: a loop over
    ~150 spectra per batch issuing four tiny kernels each starves the GPU.
    """
    a, b = ss.cptr[spec_ids], ss.cptr[spec_ids + 1]
    lens = (b - a).astype(np.int64)
    car = Store._ragged(a, lens)                 # rows into cnode / cgid
    base = np.repeat(np.array([node_offset_of_graph[int(g)]
                               for g in ss.graph[spec_ids]], np.int64), lens)
    node_idx = base + ss.cnode[car].astype(np.int64)
    n_env = ss.nenv[spec_ids]
    n_pk = ss.npk[spec_ids]
    env_off = np.zeros(len(spec_ids), np.int64)
    np.cumsum(n_env[:-1], out=env_off[1:])
    # environment ids must be unique ACROSS the batch, not per spectrum
    env_id = np.repeat(env_off, lens) + ss.cgid[car].astype(np.int64)
    pa, pb = ss.pptr[spec_ids], ss.pptr[spec_ids + 1]
    pk = ss.peaks[Store._ragged(pa, n_pk)]
    seg = np.repeat(np.arange(len(spec_ids), dtype=np.int64), n_env)
    return (node_idx, env_id, pk, seg, int(n_env.sum()),
            n_env, n_pk, ss.kind[spec_ids])


def _pad_plan(lengths, width):
    """numpy slot vector scattering a ragged per-spectrum vector into (B, W).

    Computed on the numpy side deliberately: deriving it from the length
    tensors would need `.max()` and `.cumsum()` on GPU tensors, and reading
    those back to size a buffer forces a host sync every batch.
    """
    b = len(lengths)
    off = np.zeros(b, np.int64)
    np.cumsum(lengths[:-1], out=off[1:])
    seg = np.repeat(np.arange(b, dtype=np.int64), lengths)
    return (np.arange(int(lengths.sum()), dtype=np.int64) - off[seg]
            + seg * width)


def _pad_rows(flat, slot, b, width):
    """Scatter `flat` into a padded (b, width) tensor of zeros."""
    out = torch.zeros(b * width, device=flat.device, dtype=flat.dtype)
    return out.scatter(0, slot, flat).view(b, width)


def set_loss(pred_nodes, packed, y_mean, y_std, device, degen_rule="dummy"):
    """L1 between the predicted and observed peak multisets, per record kind.

    SQUARE records use the monotone sort. The per-spectrum sort is ONE
    global argsort: each environment's key is offset by its spectrum index
    times a stride far wider than the normalised shift range, so the sort
    orders spectra block-wise and values within each block. Peaks arrive
    already sorted per spectrum, so the two flat vectors align element-wise.

    NON-SQUARE records go through the exact monotone DPs in
    `nonsquare_match`. They are padded into (B, M) / (B, N) matrices, which
    costs memory only for the non-square minority of the batch.

    The return is a SIZE-WEIGHTED mean over matched pairs, so switching
    `--kinds` on does not silently rescale the square term.
    """
    node_idx, env_id, pk, seg, n_tot, n_env, n_pk, kind = packed
    if n_tot == 0:
        return pred_nodes.new_zeros(()), 0
    ni = torch.as_tensor(node_idx, device=device)
    ei = torch.as_tensor(env_id, device=device)
    p = pred_nodes[ni]
    summed = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(0, ei, p)
    cnt = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(
        0, ei, torch.ones_like(p))
    env = summed / cnt.clamp(min=1.0)            # per-environment mean
    segs = torch.as_tensor(seg, device=device)
    # normalised shifts sit within a few units of zero, so a 1e4 stride
    # per spectrum cannot be crossed by any real value
    order = torch.argsort(env.detach() + segs.to(env.dtype) * 1.0e4)
    env_sorted = env[order]                      # gradient flows through this
    pk_n = (torch.as_tensor(pk, device=device) - y_mean) / y_std

    sq = kind == 0
    if sq.all():
        return F.l1_loss(env_sorted, pk_n), len(n_env)

    # square spectra: element-wise, no padding needed. Both flat vectors are
    # already ordered by spectrum -- the sort key's per-spectrum stride only
    # permutes WITHIN a block -- so the two masks select aligned pairs.
    keep_e = torch.as_tensor(np.repeat(sq, n_env), device=device)
    keep_p = torch.as_tensor(np.repeat(sq, n_pk), device=device)
    total = (env_sorted[keep_e] - pk_n[keep_p]).abs().sum()
    n_pairs = int(n_env[sq].sum())

    # non-square spectra: pad and run the exact DP for each kind
    for k in (1, 2):
        m = kind == k
        if not m.any():
            continue
        le, lp = n_env[m], n_pk[m]
        b, wm, wn = len(le), int(le.max()), int(lp.max())
        E = _pad_rows(env_sorted[torch.as_tensor(np.repeat(m, n_env),
                                                 device=device)],
                      torch.as_tensor(_pad_plan(le, wm), device=device), b, wm)
        P = _pad_rows(pk_n[torch.as_tensor(np.repeat(m, n_pk), device=device)],
                      torch.as_tensor(_pad_plan(lp, wn), device=device), b, wn)
        tle = torch.as_tensor(le, device=device)
        tlp = torch.as_tensor(lp, device=device)
        if k == 1:
            total = total + degenerate_cost(E, P, tle, tlp, degen_rule).sum()
            n_pairs += int((lp if degen_rule == "dummy" else le).sum())
        else:
            total = total + inject_cost(E, P, tle, tlp).sum()
            n_pairs += int(le.sum())
    return total / max(n_pairs, 1), len(n_env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path,
                    default=Path("store"))
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--init", type=str, default=None,
                    help="checkpoint to start from (CSP5-style stage 2)")
    ap.add_argument("--setsup", default="setsup.npz")
    ap.add_argument("--split-file", default="split.npy",
                    help="split file in the store (default split.npy, the "
                         "molecule-grouped split)")
    ap.add_argument("--kinds", choices=tuple(KIND_SETS), default="square",
                    help="square = square records only; "
                         "all = also the degenerate and extra-peak records, "
                         "matched by nonsquare_match.py")
    ap.add_argument("--degen-rule", choices=("dummy", "surject"),
                    default="dummy",
                    help="dummy = CSP5's zero-cost dummy convention "
                         "(surplus environments unsupervised); surject = "
                         "the coincidence reading (every environment placed)")
    ap.add_argument("--lam", type=float, default=1.0,
                    help="weight on the set term; 0 reproduces train_c13.py")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--model_seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--max_hours", type=float, default=8.0)
    ap.add_argument("--val_sample", type=int, default=40000)
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="subsample the train fold; for smoke runs and "
                         "epoch timing, as in train_c13.py")
    ap.add_argument("--hid", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--pred_hid", type=int, default=None)
    ap.add_argument("--lr_schedule", default="cosine",
                    choices=["none", "cosine"])
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    store = Store(device, args.store, args.split_file)
    ss = SetSupervision(args.store, device, args.setsup,
                        kinds=KIND_SETS[args.kinds])
    train_g = store.graphs_of_split(0)
    val_g = store.graphs_of_split(1)
    rng = np.random.RandomState(args.model_seed)
    val_probe = np.sort(rng.choice(val_g, min(args.val_sample, len(val_g)),
                                   replace=False))
    if args.train_frac < 1.0:
        train_g = np.sort(rng.choice(
            train_g, int(len(train_g) * args.train_frac), replace=False))
    y_mean, y_std = store.y_stats(train_g)
    train_set = set(train_g.tolist())
    spec_train = ss.of_graphs(train_set)
    print(f"train graphs={len(train_g):,} val={len(val_g):,} "
          f"(probe {len(val_probe):,})  set-supervised spectra on TRAIN "
          f"molecules={len(spec_train):,}", flush=True)

    torch.manual_seed(args.model_seed)
    dims = {k: v for k, v in (("hid", args.hid), ("heads", args.heads),
                              ("depth", args.depth),
                              ("pred_hid", args.pred_hid)) if v is not None}
    model = PAGTN(**dims).to(device)
    if args.init:
        ck = torch.load(_ckpt_path(args.init), map_location=device,
                        weights_only=False)
        # PARTIAL WARM START, so a DEEPER model can inherit a shallower one
        # (a strict load refuses the moment `depth` changes). Tensors are
        # matched by name AND shape; anything else is left at its random init.
        # When every shape matches, `take` is the whole state_dict (a plain
        # warm start).
        #
        # It REPORTS WHAT IT REUSED: there is no identity initialisation for a
        # new AttnLayer (the update is relu(agg + W h + h0), with a skip to the
        # input embedding rather than a residual on h), so fresh layers perturb
        # a trained stack and the first epochs will look worse than the parent.
        src, tgt = ck["model"], model.state_dict()
        take = {k: v for k, v in src.items()
                if k in tgt and tgt[k].shape == v.shape}
        mism = sorted(k for k, v in src.items()
                      if k in tgt and tgt[k].shape != v.shape)
        fresh = sorted(k for k in tgt if k not in take)
        model.load_state_dict(take, strict=False)
        print(f"initialised from {args.init} "
              f"(epoch {ck['epoch']}, val {ck.get('best_val_mae'):.4f}): "
              f"{len(take)}/{len(tgt)} tensors reused", flush=True)
        if fresh or mism:
            groups = sorted({k.split(".")[0] + "." + k.split(".")[1]
                             if k.count(".") > 1 else k for k in fresh})
            print(f"  RANDOM INIT ({len(fresh)} tensors): "
                  f"{', '.join(groups) or '-'}", flush=True)
            if mism:
                print(f"  SHAPE MISMATCH, not reused ({len(mism)}): "
                      f"{', '.join(mism[:6])}"
                      f"{' ...' if len(mism) > 6 else ''}", flush=True)
            print(f"  expect the first epochs to sit ABOVE the parent's "
                  f"val -- that is re-adaptation, not failure. The failure "
                  f"signature is assignedL1 STUCK at its epoch-0 value for "
                  f"4-5 epochs; that is the learning rate, not the depth.",
                  flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr / 100)
        if args.lr_schedule == "cosine" else None)

    # spectra grouped by molecule, so a batch's graphs bring their spectra
    spec_by_graph = {}
    for s in spec_train:
        spec_by_graph.setdefault(int(ss.graph[s]), []).append(s)

    best, bad = float("inf"), 0
    ckpt_path = _ckpt_path(args.out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(train_g)
        tot_a = tot_s = n_b = 0
        for i in range(0, len(order), args.batch):
            gids = np.sort(order[i:i + args.batch])
            node, edge, src, dst, y, mask, nb, G = store.batch(gids)
            out = model(node, src, dst, edge, nb, G)
            yn = (y - y_mean) / y_std
            la = F.l1_loss(out[mask], yn[mask]) if mask.any() else \
                out.new_zeros(())
            ls = out.new_zeros(())
            if args.lam > 0:
                n_off = np.zeros(len(gids), np.int64)
                np.cumsum(store.n_nodes[gids][:-1], out=n_off[1:])
                pos = {int(g): int(o) for g, o in zip(gids, n_off)}
                spec = np.fromiter(
                    (s for g in gids for s in spec_by_graph.get(int(g), ())),
                    np.int64)
                if spec.size:
                    ls, _ = set_loss(out, set_batch(ss, spec, pos),
                                     y_mean, y_std, device,
                                     args.degen_rule)
            loss = la + args.lam * ls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_a += float(la.detach())
            tot_s += float(ls.detach())
            n_b += 1
        if sched:
            sched.step()

        model.eval()
        errs = []
        with torch.no_grad():
            for i in range(0, len(val_probe), 512):
                gids = val_probe[i:i + 512]
                node, edge, src, dst, y, mask, nb, G = store.batch(gids)
                out = model(node, src, dst, edge, nb, G)
                if mask.any():
                    errs.append(((out[mask] * y_std + y_mean)
                                 - y[mask]).abs())
        v = float(torch.cat(errs).mean())
        star = ""
        if v < best - 1e-4:
            best, bad, star = v, 0, " *"
            # y_mean/y_std are REQUIRED by eval_setlevel_c13.load_models.
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "best_val_mae": v, "dims": dims or None,
                        "model_seed": args.model_seed,
                        "y_mean": y_mean, "y_std": y_std,
                        "lam": args.lam, "init": args.init,
                        # checkpoints do not otherwise record these, and a
                        # control arm is unreproducible without them
                        "kinds": args.kinds, "degen_rule": args.degen_rule,
                        "setsup": args.setsup,
                        "split_file": args.split_file,
                        "store": str(args.store)}, ckpt_path)
        else:
            bad += 1
        print(f"epoch {epoch} assignedL1={tot_a / max(n_b,1):.4f} "
              f"setL1={tot_s / max(n_b,1):.4f} valMAE={v:.4f}{star} "
              f"lr={opt.param_groups[0]['lr']:.2e} "
              f"[{(time.time()-t0)/3600:.2f}h]", flush=True)
        if bad >= args.patience or (time.time() - t0) / 3600 > args.max_hours:
            break
    print(f"done. best val MAE={best:.4f} ppm -> {ckpt_path}")


if __name__ == "__main__":
    main()
