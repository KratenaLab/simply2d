"""Store loader and shared training utilities for the 13C models (Store: the uint8 .npy store written by
build_store.py, vectorised batching), plus a plain per-atom L1 trainer for PAGTN (no set term). The trainer of the
paper models is train_c13_gps_het.py.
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
from pagtn import PAGTN, masked_metrics  # noqa: E402

DEFAULT_STORE = Path("store")
OUT_DIR = ROOT / "models"


from store import Store  # noqa: E402,F401


def _ckpt_path(p):
    q = Path(p)
    return q if q.is_absolute() else (OUT_DIR / q)


def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = Store(device, args.store)
    ck = torch.load(_ckpt_path(args.out), map_location=device,
                    weights_only=False)
    # Rebuild at the checkpoint's own dimensions; a checkpoint without a
    # "dims" key has the SGNN 2022 default dimensions, i.e. PAGTN().
    model = PAGTN(**ck.get("dims", {})).to(device)
    model.load_state_dict(ck["model"])
    print(f"ckpt {args.out}: epoch={ck['epoch']} best_val={ck.get('best_val_mae'):.4f}")
    for sid, name in [(1, "val"), (2, "TEST")]:
        mae, rmse, med, n = masked_metrics(model, store,
                                           store.graphs_of_split(sid),
                                           ck["y_mean"], ck["y_std"],
                                           batch=args.batch)
        print(f"  {name:5s} MAE={mae:.4f} RMSE={rmse:.4f} Med={med:.4f} "
              f"(envs={n:,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--model_seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--val_sample", type=int, default=12000,
                    help="molecules used for the per-epoch val check")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="fraction of train molecules (screens only)")
    # Capacity. Defaults (None) are the SGNN 2022 values.
    ap.add_argument("--hid", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--pred_hid", type=int, default=None)
    ap.add_argument("--lr_schedule", default="none",
                    choices=["none", "cosine", "plateau", "warm"],
                    help="'none' (default) = fixed learning rate; see the "
                         "block that builds the scheduler for the others")
    ap.add_argument("--warm_t0", type=int, default=8,
                    help="first cycle length for --lr_schedule warm (SGDR); "
                         "cycles then double: 8, 16, 32, ...")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    if args.eval:
        evaluate(args)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = Store(device, args.store)
    train_g = store.graphs_of_split(0)
    val_g = store.graphs_of_split(1)
    rng = np.random.RandomState(args.model_seed)
    if args.train_frac < 1.0:
        train_g = rng.choice(train_g, int(len(train_g) * args.train_frac),
                             replace=False)
    val_probe = (np.sort(rng.choice(val_g, min(args.val_sample, len(val_g)),
                                    replace=False)))
    y_mean, y_std = store.y_stats(train_g)

    torch.manual_seed(args.model_seed)
    # Only pass dims that were given, so the no-flag path constructs exactly
    # the default PAGTN rather than a re-specified copy of it.
    dims = {k: v for k, v in (("hid", args.hid), ("heads", args.heads),
                              ("depth", args.depth),
                              ("pred_hid", args.pred_hid)) if v is not None}
    model = PAGTN(**dims).to(device)
    if dims:
        n_par = sum(p.numel() for p in model.parameters())
        print(f"capacity override {dims} -> {n_par:,} parameters", flush=True)
    ckpt_path = _ckpt_path(args.out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    start_epoch, best_val, patience_left = 0, np.inf, args.patience
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_epoch = ck["epoch"] + 1
        y_mean, y_std, best_val = ck["y_mean"], ck["y_std"], ck["best_val_mae"]
        print(f"resumed {ckpt_path.name} at epoch {start_epoch} "
              f"(best val {best_val:.4f})")

    print(f"train graphs={len(train_g):,} val graphs={len(val_g):,} "
          f"(probe {len(val_probe):,}) y_mean={y_mean:.2f} y_std={y_std:.2f} "
          f"seed={args.model_seed} device={device}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)

    sched = None
    cycle_end = set()
    if args.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=args.lr / 100)
    elif args.lr_schedule == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.3, patience=4, min_lr=args.lr / 100)
    elif args.lr_schedule == "warm":
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=args.warm_t0, T_mult=2, eta_min=args.lr / 100)
        # Epoch indices where a cycle ends: T0, T0+2*T0, ... Snapshots are
        # taken here, and early stopping is only ALLOWED here -- the val MAE
        # always worsens immediately after a restart, so plain patience would
        # kill the run at the first jump and the schedule would never get to
        # show what it does.
        e, span = args.warm_t0 - 1, args.warm_t0
        while e < args.epochs:
            cycle_end.add(e)
            span *= 2
            e += span
    if sched is not None:
        print(f"lr schedule: {args.lr_schedule}"
              + (f" (T_0={args.warm_t0}, cycle ends at epochs "
                 f"{sorted(cycle_end)})" if cycle_end else ""), flush=True)

    n_snap = 0
    cycle_best, cycle_state = np.inf, None
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = rng.permutation(train_g)
        tot = cnt = 0
        te = time.time()
        for i in range(0, len(order), args.batch):
            sub = np.sort(order[i:i + args.batch])
            node, edge, src, dst, y, mask, nb, G = store.batch(sub)
            yn = (y - y_mean) / y_std
            out = model(node, src, dst, edge, nb, G)
            loss = F.l1_loss(out[mask], yn[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            nm = int(mask.sum())
            tot += float(loss.detach()) * nm
            cnt += nm
        mae, rmse, med, n_env = masked_metrics(model, store, val_probe,
                                               y_mean, y_std, batch=args.batch)
        marker = ""
        if mae < best_val:
            best_val, patience_left, marker = mae, args.patience, " *"
            state = {k: v.detach().cpu().clone()
                     for k, v in model.state_dict().items()}
            torch.save({"model": state, "epoch": epoch, "y_mean": y_mean,
                        "y_std": y_std, "best_val_mae": best_val,
                        "model_seed": args.model_seed,
                        "dims": {"hid": model.hid, "heads": model.heads,
                                 "depth": model.depth,
                                 "pred_hid": model.pred_hid,
                                 "node_dim": model.node_dim},
                        "store": str(args.store)}, ckpt_path)
        else:
            patience_left -= 1

        lr_now = opt.param_groups[0]["lr"]
        if sched is not None:
            if args.lr_schedule == "plateau":
                sched.step(mae)
            else:
                sched.step()

        # SGDR snapshots: keep the best state WITHIN each cycle and write it
        # out when the cycle ends. These are the ensemble members the run
        # yields for free; the main checkpoint is still the global best.
        snap_note = ""
        if cycle_end and mae < cycle_best:
            cycle_best = mae
            cycle_state = {k: v.detach().cpu().clone()
                           for k, v in model.state_dict().items()}
        if epoch in cycle_end and cycle_state is not None:
            n_snap += 1
            snap = ckpt_path.with_name(
                ckpt_path.stem + f".snap{n_snap}" + ckpt_path.suffix)
            torch.save({"model": cycle_state, "epoch": epoch,
                        "y_mean": y_mean, "y_std": y_std,
                        "best_val_mae": cycle_best,
                        "model_seed": args.model_seed,
                        "store": str(args.store)}, snap)
            snap_note = f" [snap{n_snap} val={cycle_best:.4f} -> {snap.name}]"
            cycle_best, cycle_state = np.inf, None

        print(f"epoch {epoch} trainMAE={tot / max(cnt, 1) * y_std:.3f} "
              f"valMAE={mae:.3f} valMed={med:.3f}{marker} lr={lr_now:.2e} "
              f"[{time.time() - te:.0f}s epoch, {(time.time() - t0) / 3600:.2f}h]"
              f"{snap_note}", flush=True)
        # With warm restarts, val ALWAYS worsens right after a jump, so a
        # patience counter that can fire mid-cycle would stop the run for the
        # schedule doing exactly what it is meant to do.
        may_stop = (not cycle_end) or (epoch in cycle_end)
        if patience_left <= 0 and may_stop:
            print("early stop (patience)")
            break
        if (time.time() - t0) / 3600 >= args.max_hours:
            print("stop: wall-clock budget reached")
            break
    print(f"done. best val-probe MAE={best_val:.4f} ppm -> {ckpt_path}")


if __name__ == "__main__":
    main()
