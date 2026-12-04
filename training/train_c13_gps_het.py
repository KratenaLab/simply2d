"""Trainer of the Simply2D 13C models and of every 13C ablation arm (SI S4.4, S4.6, S5; configs in
training/configs/c13, run with train_from_config.py).

Loss per molecule = assigned term (L1 on the gated labels and anchors, weight --assigned_weight, scope --assigned_scope)
+ lam x set term. The set term matches the predicted environments of a record to its printed lines without an
assignment: square records by an entropic optimal-transport plan (--set_loss sinkhorn, temperature --tau, ppm) or by
sorting (--set_loss sort); records with more or fewer lines by the exact L1 dynamic programmes of train_c13_set.py
(surplus lines and unmatched carbons cost nothing; Table S4.4). --kinds selects which record kinds enter. --arch
graphgps or pagtn; --solvent 1 adds the solvent input. bf16 autocast, cosine learning-rate schedule, early stopping on
the validation MAE (--patience), a fixed --model_seed. --hetero 1 adds a log-sigma head with a Laplace beta-NLL (not
used by the paper models). The checkpoint records arch, dims, featurizer and the label normalisation.

  python train_c13_gps_het.py --store <store> --setsup setsup_r0.npz --out <model.pt> [arguments of the config]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simply2d"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graphgps_het import GraphGPS, collate, load_pe, n_params  # noqa: E402
from collate_prefetch import Prefetcher  # noqa: E402
from train_c13 import Store  # noqa: E402
from train_c13_set import SetSupervision, set_batch  # noqa: E402
from train_c13_set_het import set_loss, laplace_bnll  # noqa: E402
import train_c13_set_ot as ot  # noqa: E402
import train_c13_set_mmd as mmd  # noqa: E402


def _ckpt_path(out):
    p = Path(out)
    return p if p.is_absolute() else ROOT / "models" / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", default="store")
    ap.add_argument("--setsup", default="setsup_r0.npz")
    ap.add_argument("--split_file", default="split.npy")
    ap.add_argument("--arch", default="graphgps", choices=["graphgps", "pagtn"],
                    help="pagtn = the SGNN 2022 network (pagtn_solv.py) under the same recipe; "
                         "the paper's architecture control. --dropout/--hetero do not apply")
    ap.add_argument("--hid", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--pred_hid", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--val_batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--lr_schedule", default="cosine")
    ap.add_argument("--lam", type=float, default=1.0,
                    help="weight on the SET term (sorted-multiset L1)")
    ap.add_argument("--assigned_weight", type=float, default=1.0,
                    help="weight on the ASSIGNED term. 0 is the set-only "
                         "arm: no atom-level label is ever consulted and "
                         "which atom takes which peak is decided by the "
                         "model's own ordering alone (reported to collapse; "
                         "the 'set loss only' ablation). The val probe still "
                         "scores against the store's assigned labels, so a "
                         "collapse shows there, not only on the benchmarks")
    ap.add_argument("--hetero", type=int, default=0,
                    help="1 = sigma head + Laplace beta-NLL (see docstring)")
    ap.add_argument("--hetero_beta", type=float, default=0.5)
    ap.add_argument("--set_loss", default="sort",
                    choices=["sort", "sinkhorn", "mmd"])
    ap.add_argument("--mmd_sigma", type=float, default=1.0,
                    help="MMD Gaussian bandwidth in PPM (converted by y_std)")
    ap.add_argument("--tau", type=float, default=1.0,
                    help="Sinkhorn temperature in PPM (converted by y_std)")
    ap.add_argument("--sinkhorn_iters", type=int, default=20)
    ap.add_argument("--resume_state", default="",
                    help="full per-epoch state file (<out>.state.pt): continue exactly")
    ap.add_argument("--resume_weights", default="",
                    help="weights-only checkpoint to continue from (with --resume_epoch)")
    ap.add_argument("--init", default="",
                    help="weights-only checkpoint to START from (the 'old recipe' ablation arm, CSP5-style two "
                         "stages: assigned-only parent, then the set term). Unlike --resume_weights, epoch 0, "
                         "full schedule, and best = inf: the parent's val MAE is on the same labels and "
                         "would otherwise block every save")
    ap.add_argument("--resume_epoch", type=int, default=0,
                    help="first epoch to run when resuming from weights only")
    ap.add_argument("--max_nodes", type=int, default=0,
                    help="skip graphs with more nodes than this (0 = off). "
                         "One 236-node molecule in a batch multiplies the "
                         "padded attention tensors ~5x and tips a full 16 GB "
                         "card into allocator thrash ("
                         "0.43 h/epoch vs 0.17). 128 excludes 0.02 %")
    ap.add_argument("--smoke", type=int, default=0,
                    help="train on only this many graphs (pipeline check)")
    ap.add_argument("--kinds", default="all")
    ap.add_argument("--degen_rule", default="dummy")
    ap.add_argument("--val_sample", type=int, default=100000)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--max_hours", type=float, default=120.0)
    ap.add_argument("--model_seed", type=int, default=1)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=1,
                    help="1 = build the next batches on a background thread (collate_prefetch.py; "
                         "tensor-identical to the reference collate), 0 = synchronous collate")
    ap.add_argument("--fused_adam", type=int, default=1, help="1 = fused AdamW kernel (12.7 -> 4.5 ms/step)")
    ap.add_argument("--solvent", type=int, default=0,
                    help="1 = solvent as an input: "
                         "GraphGPS solv_emb on <store>/solvent.npy (id 0 'unknown' = no "
                         "embedding). A set-supervision spectrum is dropped only when BOTH "
                         "its solvent and its graph's are known and differ; an "
                         "unreported-solvent spectrum stays")
    ap.add_argument("--prior_beta", type=float, default=0.0,
                    help="ppm. >0 = soft prior: the store's assigned labels steer the Sinkhorn "
                         "plan (each atom's assigned peak gets this bonus in the plan's cost) instead of being an L1 "
                         "target; the loss stays the set loss on the true cost, so the model can override a wrong "
                         "assignment. Combine with --assigned_scope anchors to drop the L1 on literature labels")
    ap.add_argument("--prior_decay_epochs", type=int, default=0,
                    help="0 = constant prior; N = the bonus falls linearly to 0 over N epochs")
    ap.add_argument("--assigned_scope", default="all", choices=["all", "anchors"],
                    help="which assigned labels enter the L1 term: all (default) or only nmrshiftdb2 anchor graphs")
    ap.add_argument("--anchors_csv", default="anchors/anchors_13c.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(args.model_seed)

    store = Store(device, args.store, args.split_file)
    pe = load_pe(args.store)
    kinds = (0, 1, 2) if args.kinds == "all" else (0,)
    ss = SetSupervision(args.store, device, args.setsup, kinds=kinds)

    anchor_graph_t = None
    if args.assigned_scope == "anchors":
        import pandas as _pd
        anc = set(_pd.read_csv(args.anchors_csv, usecols=["smiles"]).smiles)
        smi = (Path(args.store) / "smiles.txt").read_text(encoding="ascii").split("\n")
        ag = np.array([s in anc for s in smi], bool)
        anchor_graph_t = torch.as_tensor(ag, device=device)
        print(f"assigned_scope anchors: {int(ag.sum()):,} of {len(ag):,} graphs keep the assigned L1 term", flush=True)
    if args.prior_beta > 0:
        print(f"soft assignment prior: beta {args.prior_beta} ppm in the Sinkhorn plan, "
              f"decay over {args.prior_decay_epochs or 'no'} epochs", flush=True)

    train_g = store.graphs_of_split(0)
    val_g = store.graphs_of_split(1)
    n_edges = np.diff(store.eptr)
    ze_t = int((n_edges[train_g] == 0).sum()); ze_v = int((n_edges[val_g] == 0).sum())
    if ze_t or ze_v:
        train_g = train_g[n_edges[train_g] > 0]; val_g = val_g[n_edges[val_g] > 0]
        print(f"zero-edge graphs skipped: {ze_t} train / {ze_v} val", flush=True)
    if args.max_nodes:
        nn = store.n_nodes
        big_t = int((nn[train_g] > args.max_nodes).sum())
        big_v = int((nn[val_g] > args.max_nodes).sum())
        train_g = train_g[nn[train_g] <= args.max_nodes]
        val_g = val_g[nn[val_g] <= args.max_nodes]
        print(f"max_nodes {args.max_nodes}: skipped {big_t} train / {big_v} val graphs",
              flush=True)
    if args.smoke:
        train_g = np.sort(rng.choice(train_g, args.smoke, replace=False))
        print(f"SMOKE: {len(train_g)} train graphs", flush=True)
    y_mean, y_std = store.y_stats(train_g)
    val_probe = (rng.choice(val_g, args.val_sample, replace=False)
                 if len(val_g) > args.val_sample else val_g)
    val_probe = np.sort(val_probe)
    spec_train = ss.of_graphs(set(train_g.tolist()))
    if args.solvent:
        assert store.solvent is not None, "--solvent 1 needs <store>/solvent.npy"
        z = np.load(Path(args.store) / args.setsup)
        assert "solvent" in z.files, "--solvent 1 needs a setsup file with per-spectrum solvent"
        sp_solv = z["solvent"]
        # SetSupervision re-indexes when --kinds drops spectra (np.flatnonzero
        # of the same isin mask, order kept), so apply that mask here too
        if len(sp_solv) != len(ss.graph) and "kind" in z.files:
            sp_solv = sp_solv[np.isin(z["kind"], list(kinds))]
        assert len(sp_solv) == len(ss.graph), "per-spectrum solvent not aligned with set supervision"
        g_solv = store.solvent[ss.graph[spec_train]]
        s_solv = sp_solv[spec_train]
        clash = (s_solv != 0) & (g_solv != 0) & (s_solv != g_solv)
        print(f"solvent: {int(clash.sum()):,} of {len(spec_train):,} train spectra dropped "
              f"(known solvent differs from the graph's)", flush=True)
        spec_train = spec_train[~clash]
    print(f"train graphs={len(train_g):,} val={len(val_g):,} "
          f"(probe {len(val_probe):,})  set-supervised spectra on TRAIN "
          f"molecules={len(spec_train):,}", flush=True)

    torch.manual_seed(args.model_seed)
    hetero = bool(args.hetero)
    if args.arch == "pagtn":
        assert not hetero, "--arch pagtn has no sigma head"
        from pagtn_solv import PagtnSolv
        model = PagtnSolv(hid=args.hid, heads=args.heads, depth=args.depth,
                          pred_hid=args.pred_hid, solvent=bool(args.solvent)).to(device)
    else:
        model = GraphGPS(hid=args.hid, heads=args.heads, depth=args.depth,
                         pred_hid=args.pred_hid, dropout=args.dropout,
                         hetero=hetero, solvent=bool(args.solvent)).to(device)
    dims = {"hid": args.hid, "depth": args.depth, "heads": args.heads,
            "pred_hid": args.pred_hid, "hetero": hetero}
    if args.solvent:
        dims["solvent"] = True
    meta_p = Path(args.store) / "store_meta.json"
    featurizer = (__import__("json").loads(meta_p.read_text())["featurizer"]
                  if meta_p.exists() else "rdkit-v1")
    print(f"featurizer: {featurizer}", flush=True)
    print(f"{'PAGTN' if args.arch == 'pagtn' else 'GraphGPS'} {dims}: {n_params(model):,} params (cold start)",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, fused=bool(args.fused_adam))
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr / 100)
        if args.lr_schedule == "cosine" else None)

    start_epoch, best, bad = 0, float("inf"), 0
    if args.resume_state:
        st = torch.load(args.resume_state, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if sched is not None and st.get("sched") is not None:
            sched.load_state_dict(st["sched"])
        start_epoch, best, bad = st["epoch"] + 1, st["best"], st["bad"]
        rng.bit_generator.state = st["rng_state"]
        torch.set_rng_state(st["torch_rng"])
        print(f"RESUMED full state from {args.resume_state}: next epoch "
              f"{start_epoch}, best {best:.4f}, bad {bad}", flush=True)
    elif args.resume_weights:
        ck = torch.load(_ckpt_path(args.resume_weights), map_location=device,
                        weights_only=False)
        model.load_state_dict(ck["model"])
        best = float(ck.get("best_val_mae", float("inf")))
        start_epoch = args.resume_epoch
        for _ in range(start_epoch):          # scheduler to epoch N's lr
            if sched is not None:
                sched.step()
        for _ in range(start_epoch):          # data order epoch N would draw
            rng.permutation(train_g)
        print(f"RESUMED weights from {args.resume_weights} (ckpt epoch "
              f"{ck.get('epoch')}, best {best:.4f}); continuing at epoch "
              f"{start_epoch}, lr {opt.param_groups[0]['lr']:.2e}, fresh "
              f"optimiser moments", flush=True)
    elif args.init:
        ck = torch.load(_ckpt_path(args.init), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "y_mean" in ck:                    # the parent's output scale, not this run's
            y_mean, y_std = float(ck["y_mean"]), float(ck["y_std"])
        print(f"INIT from {args.init} (ckpt epoch {ck.get('epoch')}, its val "
              f"{float(ck.get('best_val_mae', float('nan'))):.4f}); epoch 0, full schedule, "
              f"fresh optimiser, best reset", flush=True)

    spec_by_graph = {}
    for s in spec_train:
        spec_by_graph.setdefault(int(ss.graph[s]), []).append(s)

    prefetch = Prefetcher(args.store, procs=1 if args.prefetch else 0, depth=8, mode="thread")
    print(f"collate: {'background thread' if args.prefetch else 'synchronous'}; "
          f"AdamW fused={bool(args.fused_adam)}", flush=True)

    def fwd(gids, b=None):
        if b is None:
            b = collate(store, pe, gids, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=bool(args.amp)):
            res = model(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"],
                        b["slot"], b["batch"], b["spd_idx"], b["pad_mask"],
                        b["B"], b["N"], return_sigma=hetero,
                        solvent=b.get("solvent") if args.solvent else None)
        # The losses run in fp32: set_loss sorts and matches peaks, and bf16
        # ties there are decided by rounding rather than by chemistry.
        if hetero:
            return res[0].float(), res[1].float(), b
        return res.float(), None, b

    ckpt_path = _ckpt_path(args.out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # the ~1 GB per-epoch state goes to $TRAIN_ROOT/states, not beside the
    # checkpoint (it is rewritten every epoch)
    state_dir = Path(os.environ.get("TRAIN_ROOT", ".")) / "states"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / (ckpt_path.stem + ".state.pt")
    print(f"per-epoch state -> {state_path}", flush=True)
    t_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = rng.permutation(train_g)
        tot_a = tot_s = tot_n = 0.0
        n_b = 0
        epoch_batches = [np.sort(order[i:i + args.batch]) for i in range(0, len(order), args.batch)]
        for gids, b in zip(epoch_batches, prefetch.iterate(epoch_batches, store, device, pe=pe)):
            out, logsig, b = fwd(gids, b)
            mask, y = b["mask"], b["y"]
            yn = (y - y_mean) / y_std
            prior_nodes = torch.where(mask, yn.float(), torch.full_like(yn.float(), float("nan"))) \
                if args.prior_beta > 0 else None
            if anchor_graph_t is not None:      # L1 only on nmrshiftdb2 anchor graphs
                gid_t = torch.as_tensor(np.asarray(gids), device=out.device)
                mask = mask & anchor_graph_t[gid_t][b["batch"]]
            la_l1 = F.l1_loss(out[mask], yn[mask]) if mask.any() else \
                out.new_zeros(())
            if hetero and mask.any():
                la = laplace_bnll(out[mask], yn[mask], logsig[mask],
                                  args.hetero_beta).mean()
            else:
                la = la_l1
            ls = out.new_zeros(())
            if args.lam > 0:
                n_off = np.zeros(len(gids), np.int64)
                np.cumsum(store.n_nodes[gids][:-1], out=n_off[1:])
                pos = {int(g): int(o) for g, o in zip(gids, n_off)}
                spec = np.fromiter(
                    (s for g in gids for s in spec_by_graph.get(int(g), ())),
                    np.int64)
                if spec.size:
                    packed = set_batch(ss, spec, pos)
                    if args.set_loss == "sinkhorn":
                        assert not hetero, "sinkhorn + hetero not combined"
                        beta = args.prior_beta * (max(0.0, 1.0 - epoch / args.prior_decay_epochs)
                                                  if args.prior_decay_epochs else 1.0)
                        ls, _ = ot.set_loss_sinkhorn(
                            out, packed, y_mean, y_std, device,
                            args.degen_rule, args.tau / float(y_std),
                            args.sinkhorn_iters, prior_nodes=prior_nodes,
                            prior_beta=beta / float(y_std))
                    elif args.set_loss == "mmd":
                        assert not hetero, "mmd + hetero not combined"
                        ls, _ = mmd.set_loss_mmd(
                            out, packed, y_mean, y_std, device,
                            args.degen_rule, args.mmd_sigma / float(y_std))
                    else:
                        ls, _ = set_loss(out, packed,
                                         y_mean, y_std, device, args.degen_rule,
                                         logsig_nodes=logsig,
                                         beta=args.hetero_beta)
            loss = args.assigned_weight * la + args.lam * ls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_a += float(la_l1.detach())      # the L1, comparable across arms
            tot_n += float(la.detach())         # == L1 unless hetero
            tot_s += float(ls.detach())
            n_b += 1
        if sched:
            sched.step()

        model.eval()
        errs, sigs = [], []
        with torch.no_grad():
            for i in range(0, len(val_probe), args.val_batch):
                gids = val_probe[i:i + args.val_batch]
                out, logsig, b = fwd(gids)
                m = b["mask"]
                if m.any():
                    errs.append(((out[m] * y_std + y_mean) - b["y"][m]).abs())
                    if hetero:
                        sigs.append(torch.exp(logsig[m]) * y_std)
        e_all = torch.cat(errs)
        v = float(e_all.mean())
        het_str = ""
        if hetero:
            s_all = torch.cat(sigs)
            nll = float((e_all / s_all + torch.log(s_all)).mean())   # ppm
            # rank correlation of |err| with sigma: the calibration signal
            re = torch.argsort(torch.argsort(e_all)).float()
            rs = torch.argsort(torch.argsort(s_all)).float()
            rho = float(torch.corrcoef(torch.stack([re, rs]))[0, 1])
            het_str = (f" valNLL={nll:.3f} sigRho={rho:.3f} "
                       f"medSig={float(s_all.median()):.2f}")

        star = ""
        if v < best - 1e-4:
            best, bad, star = v, 0, " *"
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "best_val_mae": v, "dims": dims,
                        "arch": args.arch,
                        "featurizer": featurizer,
                        "model_seed": args.model_seed,
                        "y_mean": y_mean, "y_std": y_std,
                        "lam": args.lam,
                        "assigned_weight": args.assigned_weight, "prior_beta": args.prior_beta, "prior_decay_epochs": args.prior_decay_epochs, "assigned_scope": args.assigned_scope,
                        "hetero": hetero, "hetero_beta": args.hetero_beta,
                        "set_loss": args.set_loss, "tau_ppm": args.tau,
                        "max_nodes": args.max_nodes,
                        "resumed_from": args.resume_state or args.resume_weights or None,
                        "resume_epoch": start_epoch,
                        "mmd_sigma_ppm": args.mmd_sigma,
                        "init": args.init or None,
                        "kinds": args.kinds, "degen_rule": args.degen_rule,
                        "setsup": args.setsup,
                        "split_file": args.split_file,
                        "batch": args.batch, "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "store": str(args.store)}, ckpt_path)
        else:
            bad += 1
        # FULL STATE EVERY EPOCH: an abort now costs at most one epoch.
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict() if sched is not None else None,
                    "epoch": epoch, "best": best, "bad": bad,
                    "rng_state": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "args": vars(args)}, state_path)
        el = (time.time() - t_start) / 3600
        nll_str = f" assignedNLL={tot_n/max(n_b,1):.4f}" if hetero else ""
        if args.set_loss == "sinkhorn":
            nll_str += f" planPeak={ot.LAST_PEAK:.3f}"
        print(f"epoch {epoch} assignedL1={tot_a/max(n_b,1):.4f}{nll_str} "
              f"setL1={tot_s/max(n_b,1):.4f} valMAE={v:.4f}{star}{het_str} "
              f"lr={opt.param_groups[0]['lr']:.2e} [{el:.2f}h]", flush=True)
        if bad >= args.patience:
            print(f"early stop: {bad} epochs without improvement", flush=True)
            break
        if el >= args.max_hours:
            print(f"stopping: {el:.2f}h >= max_hours", flush=True)
            break

    print(f"done. best val MAE={best:.4f} ppm -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
