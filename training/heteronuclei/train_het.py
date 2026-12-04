"""Heteronucleus model (19F, 31P, 11B, 29Si): a GraphGPS 256/5 trunk transferred from 13C, plus the scratch control (SI S7.5).

Each nucleus has its own small trunk (256 hidden, 5 layers), initialised from the 13C model of the same size trained
with the Simply2D recipe (training/train_c13_gps_het.py), and a new head of the 13C head's shape
(hid -> pred_hid -> pred_hid -> 1) that predicts the nucleus in its own standardised units (train-fold mean / std).

Losses: assigned L1 on labelled atoms (store y / mask) plus lam x a set term on the multi-environment records of
setsup.csv: per spectrum, the environment predictions (mean over symmetry-equivalent atoms, grouped by canonical rank)
sorted against the sorted lines, the one-dimensional optimal assignment.

modes
  probe     trunk frozen: the target atoms' embeddings are computed once (eval mode, bf16 autocast) and only the head
            is fitted on them. Its head warm-starts the fine-tune.
  finetune  trunk and head trained together on the nucleus alone (no 13C replay): AdamW, trunk --lr_trunk with a
            --warmup step linear warm-up, head --lr_head, both cosine-decayed over --epochs; gradient clipping 1.0;
            early stopping on the validation MAE (fold 1) with --patience.
            --scratch 1 re-initialises the trunk randomly with the same dimensions (the from-scratch control).

Configs with the hyperparameters of every released run: configs/<nucleus>_{probe,finetune,scratch}.json
(--config fills any argument not given on the command line).

Outputs: <out>.pt (probe: head only; finetune: trunk + head, head_y_mean / head_y_std), <out>_preds.csv (smiles, rank,
fold, y, pred for every labelled environment of the held-out folds 1-5).

usage: python train_het.py --config configs/b11_probe.json    --store store_b11 --trunk c13_gps256.pt --out b11_probe
       python train_het.py --config configs/b11_finetune.json --store store_b11 --trunk c13_gps256.pt \
                           --head_init b11_probe.pt --out b11_finetune
       python train_het.py --config configs/b11_scratch.json  --store store_b11 --trunk c13_gps256.pt --out b11_scratch
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simply2d"))
from graphgps_het import GraphGPS, collate, load_pe  # noqa: E402
from store import Store  # noqa: E402

FOLDS = {1: "val", 2: "test", 3: "test (NMRNet++ test molecules)", 4: "test (nmrshiftdb2 hold-out)",
         5: "test (extra-source hash)"}


def make_head(hid, pred_hid):
    return nn.Sequential(nn.Linear(hid, pred_hid), nn.GELU(), nn.Linear(pred_hid, pred_hid), nn.GELU(),
                         nn.Linear(pred_hid, 1))


def load_trunk(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    d = ck["dims"]
    m = GraphGPS(hid=d["hid"], heads=d["heads"], depth=d["depth"], pred_hid=d["pred_hid"],
                 hetero=d.get("hetero", False), solvent=d.get("solvent", False))
    m.load_state_dict(ck["model"])
    return m.to(device), ck


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None, help="json with the run's hyperparameters")
    ap.add_argument("--mode", choices=["probe", "finetune"])
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trunk", type=Path, required=True, help="13C GraphGPS 256/5 checkpoint")
    ap.add_argument("--z", type=int)
    ap.add_argument("--lam", type=float, default=1.0, help="set term weight")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max_nodes", type=int, default=128, help="training graphs larger than this are skipped")
    ap.add_argument("--lr_trunk", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--head_init", type=Path, default=None,
                    help="finetune: warm-start the head from a probe checkpoint (linear probe, then fine-tune)")
    ap.add_argument("--scratch", type=int, default=0, help="1 = random trunk of the same dims (control)")
    pre, _ = ap.parse_known_args()
    if pre.config is not None:
        cfg = json.loads(pre.config.read_text())
        ap.set_defaults(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    a = ap.parse_args()
    if a.mode is None or a.z is None:
        ap.error("--mode and --z are required (directly or via --config)")
    return a


def main():
    a = parse_args()
    device = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model, ck = load_trunk(a.trunk, device)
    if a.scratch:
        d = ck["dims"]
        model = GraphGPS(hid=d["hid"], heads=d["heads"], depth=d["depth"], pred_hid=d["pred_hid"],
                         hetero=d.get("hetero", False), solvent=d.get("solvent", False)).to(device)
        print("trunk re-initialised (scratch control): only its dims are taken from the checkpoint", flush=True)
    use_solv = bool(ck["dims"].get("solvent", False))
    hid, pred_hid = ck["dims"]["hid"], ck["dims"]["pred_hid"]
    print(f"trunk {a.trunk.name}: dims {ck['dims']}, featurizer {ck.get('featurizer')}", flush=True)

    store = Store(device, a.store)
    pe = load_pe(a.store)
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    from rdkit import Chem
    ranks, is_t = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        ranks.append(np.array(list(Chem.CanonicalRankAtoms(m, breakTies=False)), dtype=np.int32))
        is_t.append(np.array([at.GetAtomicNum() for at in m.GetAtoms()], dtype=np.int16) == a.z)

    train_g = store.graphs_of_split(0)
    train_g = train_g[store.n_nodes[train_g] <= a.max_nodes]
    y_mean, y_std = store.y_stats(train_g)
    print(f"label stats (train fold): mean {y_mean:.3f} std {y_std:.3f} ppm", flush=True)

    # set supervision: graph -> [(node-offset groups per environment, sorted lines)]
    setsup, n_bad = {}, 0
    ss = pd.read_csv(a.store / "setsup.csv")
    for g, peaks in zip(ss.graph, ss.peaks.astype(str)):
        p = np.sort(np.array([float(x) for x in peaks.split(";")]))
        rk = np.array(ranks[g])
        envs = sorted(set(rk[is_t[g]].tolist()))
        if len(envs) != len(p):
            n_bad += 1
            continue
        groups = [np.nonzero((rk == r) & is_t[g])[0] for r in envs]
        setsup.setdefault(int(g), []).append((groups, p))
    print(f"set spectra usable: {sum(len(v) for v in setsup.values()):,} on {len(setsup):,} graphs "
          f"(env count != line count: {n_bad})", flush=True)

    head = make_head(hid, pred_hid).to(device)
    if a.head_init is not None:
        hk = torch.load(a.head_init, map_location=device, weights_only=False)
        hm, hs = hk.get("head_y_mean", hk.get("y_mean")), hk.get("head_y_std", hk.get("y_std"))
        head.load_state_dict(hk["head"])
        if abs(hm - y_mean) > 1e-6 or abs(hs - y_std) > 1e-6:
            # probe fitted on another label table: re-express its output exactly in the new units,
            # pred_new = (pred_old * hs + hm - y_mean) / y_std, by rescaling the last layer
            last = head[-1]
            with torch.no_grad():
                last.weight.mul_(hs / y_std)
                last.bias.mul_(hs / y_std).add_((hm - y_mean) / y_std)
            print(f"head rescaled from units (mean {hm:.3f}, std {hs:.3f}) to ({y_mean:.3f}, {y_std:.3f})", flush=True)
        print(f"head warm-started from {a.head_init.name} (probe val {hk['best_val_atoms']:.4f})", flush=True)

    def batch_losses(z_node, gids, b_y, b_mask, offs):
        """z_node: (n_nodes_in_batch, hid) trunk output for these graphs; offs: node offset per graph."""
        pred = head(z_node).squeeze(-1)
        yn = (b_y - y_mean) / y_std
        la = F.l1_loss(pred[b_mask], yn[b_mask]) if b_mask.any() else pred.new_zeros(())
        terms = []
        for g, o in zip(gids, offs):
            for groups, p in setsup.get(int(g), ()):
                env = torch.stack([pred[o + torch.as_tensor(gr, device=device)].mean() for gr in groups])
                pn = torch.as_tensor((p - y_mean) / y_std, device=device, dtype=env.dtype)
                terms.append((torch.sort(env).values - pn).abs().mean())
        ls = torch.stack(terms).mean() if terms else pred.new_zeros(())
        return la, ls

    def offsets(gids):
        o = np.zeros(len(gids), np.int64)
        np.cumsum(store.n_nodes[gids][:-1], out=o[1:])
        return o

    def encode(gids):
        b = collate(store, pe, gids, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"], b["batch"],
                             b["spd_idx"], b["pad_mask"], b["B"], b["N"],
                             solvent=b.get("solvent") if use_solv else None)
        return z.float(), b

    def predict_folds():
        """per-environment predictions (mean over equivalent atoms) for the held-out folds"""
        model.eval(); head.eval()
        rows = []
        with torch.no_grad():
            for f in FOLDS:
                g_all = store.graphs_of_split(f)
                for i in range(0, len(g_all), 128):
                    gids = g_all[i:i + 128]
                    z, b = encode(gids)
                    pred = (head(z).squeeze(-1) * y_std + y_mean).cpu().numpy()
                    y, m = b["y"].cpu().numpy(), b["mask"].cpu().numpy()
                    for g, o in zip(gids, offsets(gids)):
                        n = store.n_nodes[g]
                        rk = np.array(ranks[g])
                        for r in sorted(set(rk[m[o:o + n]].tolist())):
                            sel = (rk == r) & m[o:o + n]
                            rows.append((smiles[g], int(r), f, float(y[o:o + n][sel][0]), float(pred[o:o + n][sel].mean())))
        return pd.DataFrame(rows, columns=["smiles", "rank", "fold", "y", "pred"])

    def report(df):
        s = []
        for f, name in FOLDS.items():
            d = df[df.fold == f]
            if len(d):
                e = (d.pred - d.y).abs()
                s.append(f"{name}: n={len(d)} MAE {e.mean():.3f} median {e.median():.3f}")
        return "; ".join(s)

    t0 = time.time()
    val_g = store.graphs_of_split(1)
    if a.mode == "probe":
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        # cache the trunk embeddings of the target atoms of every graph
        cache_z, cache_ptr, node_keep = [], [0], []
        all_g = np.arange(len(smiles))
        with torch.no_grad():
            for i in range(0, len(all_g), 128):
                gids = all_g[i:i + 128]
                z, b = encode(gids)
                for g, o in zip(gids, offsets(gids)):
                    sel = np.nonzero(is_t[g])[0]
                    cache_z.append(z[o + torch.as_tensor(sel, device=device)].to(torch.float32))
                    node_keep.append(sel)
                    cache_ptr.append(cache_ptr[-1] + len(sel))
        Z = torch.cat(cache_z)
        Y = torch.cat([store.y[store.nptr[g] + torch.as_tensor(node_keep[g], device=device)] for g in all_g])
        M = torch.cat([store.mask[store.nptr[g] + torch.as_tensor(node_keep[g], device=device)] for g in all_g])
        cptr = np.array(cache_ptr)
        loc = [{int(n): k for k, n in enumerate(node_keep[g])} for g in all_g]   # node -> cached position
        print(f"cached {Z.shape[0]:,} target-atom embeddings in {time.time() - t0:.0f}s", flush=True)
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr_head, weight_decay=a.wd)
        best, bad, best_state = 1e9, 0, None

        def gather(gids):
            return torch.as_tensor(np.concatenate([np.arange(cptr[g], cptr[g + 1]) for g in gids]), device=device)

        for ep in range(a.epochs):
            head.train()
            order = rng.permutation(train_g)
            tl = ts = 0.0
            nb = 0
            for i in range(0, len(order), a.batch):
                gids = order[i:i + a.batch]
                idx = gather(gids)
                pred = head(Z[idx]).squeeze(-1)
                yn = (Y[idx] - y_mean) / y_std
                m = M[idx]
                la = F.l1_loss(pred[m], yn[m]) if m.any() else pred.new_zeros(())
                terms, off = [], 0
                for g in gids:
                    for groups, p in setsup.get(int(g), ()):
                        env = torch.stack([pred[off + torch.as_tensor([loc[g][int(n)] for n in gr], device=device)].mean()
                                           for gr in groups])
                        pn = torch.as_tensor((p - y_mean) / y_std, device=device, dtype=env.dtype)
                        terms.append((torch.sort(env).values - pn).abs().mean())
                    off += cptr[g + 1] - cptr[g]
                ls = torch.stack(terms).mean() if terms else pred.new_zeros(())
                loss = la + a.lam * ls
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tl += float(la); ts += float(ls); nb += 1
            head.eval()
            with torch.no_grad():
                idx = gather(val_g)
                pv = head(Z[idx]).squeeze(-1) * y_std + y_mean
                mv = M[idx]
                v = float((pv[mv] - Y[idx][mv]).abs().mean())
            star = ""
            if v < best - 1e-4:
                best, bad, star = v, 0, " *"
                best_state = {k: t.detach().clone() for k, t in head.state_dict().items()}
            else:
                bad += 1
            if ep % 10 == 0 or star:
                print(f"epoch {ep} L1 {tl / nb:.4f} set {ts / nb:.4f} valMAE(atoms) {v:.4f}{star} [{time.time() - t0:.0f}s]",
                      flush=True)
            if bad >= a.patience:
                print(f"early stop at epoch {ep}", flush=True)
                break
        head.load_state_dict(best_state)
        torch.save({"head": head.state_dict(), "trunk": a.trunk.name, "head_y_mean": y_mean, "head_y_std": y_std,
                    "z": a.z, "mode": "probe", "best_val_atoms": best, "dims": ck["dims"]}, a.out.with_suffix(".pt"))
    else:
        opt = torch.optim.AdamW([{"params": list(model.parameters()), "lr": a.lr_trunk},
                                 {"params": head.parameters(), "lr": a.lr_head}], weight_decay=a.wd)
        steps_per_epoch = int(np.ceil(len(train_g) / a.batch))
        total = steps_per_epoch * a.epochs

        def lr_trunk_factor(step):
            return min(1.0, (step + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(step / total, 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_trunk_factor, lambda s: 0.5 * (1 + np.cos(np.pi * min(s / total, 1.0)))])
        best, bad = 1e9, 0
        for ep in range(a.epochs):
            order = rng.permutation(train_g)
            rng.permutation(1)   # one draw per epoch, as in the runs that produced the released checkpoints
            tl = ts = 0.0
            nb = 0
            for i in range(0, len(order), a.batch):
                model.train(); head.train()
                gids = np.sort(order[i:i + a.batch])
                z, b = encode(gids)
                la, ls = batch_losses(z, gids, b["y"], b["mask"], offsets(gids))
                loss = la + a.lam * ls
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                opt.step()
                sched.step()
                tl += float(la); ts += float(ls); nb += 1
            model.eval(); head.eval()
            errs = []
            with torch.no_grad():
                for i in range(0, len(val_g), 128):
                    gids = val_g[i:i + 128]
                    z, b = encode(gids)
                    pred = head(z).squeeze(-1) * y_std + y_mean
                    m = b["mask"]
                    errs.append((pred[m] - b["y"][m]).abs())
            v = float(torch.cat(errs).mean())
            star = ""
            if v < best - 1e-4:
                best, bad, star = v, 0, " *"
                torch.save({"model": model.state_dict(), "head": head.state_dict(), "dims": ck["dims"],
                            "featurizer": ck.get("featurizer"), "trunk_init": a.trunk.name,
                            # y_mean / y_std = the trunk's 13C head; head_y_mean / head_y_std = the nucleus head
                            "y_mean": ck["y_mean"], "y_std": ck["y_std"], "head_y_mean": y_mean, "head_y_std": y_std,
                            "z": a.z, "mode": "finetune", "scratch": bool(a.scratch), "epoch": ep,
                            "best_val_atoms": v, "args": {k: str(v_) for k, v_ in vars(a).items()}},
                           a.out.with_suffix(".pt"))
            else:
                bad += 1
            print(f"epoch {ep} L1 {tl / nb:.4f} set {ts / nb:.4f} valMAE(atoms) {v:.4f}{star} "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
            if bad >= a.patience:
                print(f"early stop at epoch {ep}", flush=True)
                break
        st = torch.load(a.out.with_suffix(".pt"), map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); head.load_state_dict(st["head"])
    df = predict_folds()
    df.to_csv(str(a.out) + "_preds.csv", index=False)
    print("FINAL " + report(df), flush=True)


if __name__ == "__main__":
    main()
