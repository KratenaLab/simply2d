"""1H model trainer (SI S7.1-S7.3): a 1H head on the Simply2D GraphGPS trunk, fine-tuned with or without 13C replay,
or the same architecture from random weights (the dedicated model). Called by train_h1.py with one config per run.

Targets: every heavy atom carrying H (label = mean shift of its protons, store y / mask from gate_labels.py).
The head has the 13C head's shape (hid -> pred_hid -> pred_hid -> 1) and predicts 1H in its own standardised units
(train-fold mean / std of the labels).

Losses: assigned L1 on the labelled atoms + lam x the 1H set term, read from the store's records_train.csv (peaks +
integrals): each atom's prediction is repeated once per proton, each peak once per integral unit; both lists sorted, the
mean |difference| is exactly the monotone (1D optimal) transport cost with integer masses, computed for a whole batch
at once. A record enters only if its integrals are integers and account for all protons, or for all but exactly the
exchangeable ones (then N/O/S-bound atoms are left out of that spectrum); a spectrum in a known solvent other than its
graph's is left out, as in the 13C recipe.

  --replay 1   every step one 1H batch + one 13C batch from the trunk's own store with the trunk's own recipe
               (assigned L1 + lam_c13 x Sinkhorn set term on its setsup file); trunk + 13C head at --lr_trunk
               (warm-up), new head at --lr_head. The 13C val MAE is logged every second epoch.
  --replay 0   the trunk is fine-tuned on 1H alone (--c13_eval 1 still logs the 13C val MAE).
  --scratch 1  the trunk is re-initialised randomly with the checkpoint's dimensions (the dedicated model).
  --head_warm_steps K keeps the trunk's learning rate at 0 for the first K steps (head-only warm-up).
AdamW, linear warm-up then cosine decay, gradient clipping 1.0, early stopping on the val MAE (fold 1) with --patience.

Outputs: <out>.pt (model + head; y_mean / y_std = the trunk's 13C head, head_y_mean / head_y_std = the 1H head,
args = the run's arguments), <out>_preds.csv (smiles, rank, fold, y, pred for every labelled environment of folds 1-4).
usage: python train_h1.py configs/<run>.yaml --stores <dir> --models <dir> --out <out>   (builds the arguments)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "simply2d"))
sys.path.insert(0, str(HERE.parent))
from graphgps_het import GraphGPS, collate, load_pe  # noqa: E402
from store import Store  # noqa: E402
from predict import make_head  # noqa: E402

FOLDS = {1: "val", 2: "test", 3: "test (NMRNet++)", 4: "test (nmrshiftdb2 hold-out)",
         5: "test (extra-source hash)"}


def load_trunk(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    d = ck["dims"]
    m = GraphGPS(hid=d["hid"], heads=d["heads"], depth=d["depth"], pred_hid=d["pred_hid"],
                 hetero=d.get("hetero", False), solvent=d.get("solvent", False))
    m.load_state_dict(ck["model"])
    return m.to(device), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["joint"], default="joint")
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trunk", type=Path, required=True, help="the Simply2D 13C checkpoint (dims; weights unless --scratch 1)")
    ap.add_argument("--z", type=int, choices=[1], default=1)
    ap.add_argument("--lam", type=float, default=1.0, help="1H set term weight")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    # joint mode
    ap.add_argument("--lr_trunk", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--c13_store", type=Path, required=True, help="the 13C store of the trunk (replay / --c13_eval)")
    ap.add_argument("--c13_setsup", default="setsup_r0.npz")
    ap.add_argument("--c13_batch", type=int, default=128)
    ap.add_argument("--lam_c13", type=float, default=1.0)
    ap.add_argument("--resume", type=Path, default=None,
                    help="continue from a checkpoint this script saved (model + head weights; the optimizer state is "
                         "not saved, so AdamW moments restart), with the LR schedule fast-forwarded there")
    ap.add_argument("--w_het", type=float, default=1.0, help="weight of the 1H losses")
    ap.add_argument("--max_nodes", type=int, default=128)
    ap.add_argument("--c13_val", type=int, default=20000)
    ap.add_argument("--replay", type=int, default=1,
                    help="1 = 13C replay every step (one shared trunk); 0 = fine-tune the trunk on the "
                         "nucleus alone")
    ap.add_argument("--head_warm_steps", type=int, default=0,
                    help="trunk lr held at 0 for the first K steps (head-only warm-up)")
    ap.add_argument("--c13_eval", type=int, default=0,
                    help="with --replay 0: still load the 13C store's val probe and log the 13C val MAE "
                         "(evaluation only, no 13C training): shows how far the 13C head drifts without replay")
    ap.add_argument("--scratch", type=int, default=0,
                    help="1 = re-initialise the trunk randomly (same dims): the no-13C-pretraining control")
    a = ap.parse_args()

    device = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model, ck = load_trunk(a.trunk, device)
    if a.scratch:
        d = ck["dims"]
        model = GraphGPS(hid=d["hid"], heads=d["heads"], depth=d["depth"], pred_hid=d["pred_hid"],
                         hetero=d.get("hetero", False), solvent=d.get("solvent", False)).to(device)
        print("trunk RE-INITIALISED (scratch control): only its dims are taken from the checkpoint", flush=True)
    use_solv = bool(ck["dims"].get("solvent", False))
    hid, pred_hid = ck["dims"]["hid"], ck["dims"]["pred_hid"]
    print(f"trunk {a.trunk.name}: dims {ck['dims']}, featurizer {ck.get('featurizer')}", flush=True)

    store = Store(device, a.store)
    pe = load_pe(a.store)
    smiles = (a.store / "smiles.txt").read_text().split("\n")
    # one RDKit pass keeping only small per-graph arrays (~1.4 M Mol objects would cost tens of GB of host RAM)
    from rdkit import Chem
    ranks, nh_of, ex_of = [], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        ranks.append(np.array(list(Chem.CanonicalRankAtoms(m, breakTies=False)), dtype=np.int32))
        nh = np.array([at.GetTotalNumHs() for at in m.GetAtoms()], dtype=np.int8)
        zz = np.array([at.GetAtomicNum() for at in m.GetAtoms()], dtype=np.int16)
        nh_of.append(nh)
        ex_of.append(np.isin(zz, (7, 8, 16)))
        del m

    train_g = store.graphs_of_split(0)
    train_g = train_g[store.n_nodes[train_g] <= a.max_nodes]
    y_mean, y_std = store.y_stats(train_g)
    print(f"label stats (train fold): mean {y_mean:.3f} std {y_std:.3f} ppm", flush=True)

    # 1H set supervision: graph -> [(node offsets repeated once per proton, peaks repeated once per integral unit)]
    setsup_h1 = {}
    if a.z == 1:
        from solvents import ID as SOLV_ID, normalize as solv_norm
        rec = pd.read_csv(a.store / "records_train.csv", usecols=["cansmi", "shifts", "integrals", "solvent"], engine="pyarrow")
        gid = {s_: g for g, s_ in enumerate(smiles)}
        g_solv = store.solvent.cpu().numpy() if torch.is_tensor(store.solvent) else np.asarray(store.solvent)
        why = {"integral not an integer": 0, "masses do not balance": 0, "no graph": 0, "other known solvent": 0}
        for smi, sh, it, sv in zip(rec.cansmi, rec.shifts.astype(str), rec.integrals.astype(str), rec.solvent):
            g = gid.get(smi)
            if g is None:
                why["no graph"] += 1
                continue
            # the graph carries ONE solvent (its majority reported one): a spectrum in a different KNOWN solvent is
            # left out of the set term, as in the 13C recipe (an OH in DMSO vs CDCl3 can differ by 3 ppm)
            sid = SOLV_ID[solv_norm(sv if isinstance(sv, str) else "")]
            if use_solv and sid != 0 and int(g_solv[g]) != 0 and sid != int(g_solv[g]):
                why["other known solvent"] += 1
                continue
            try:
                w = np.array([float(x) for x in it.split(";")])
                p = np.array([float(x) for x in sh.split(";")])
            except ValueError:
                why["integral not an integer"] += 1
                continue
            if len(w) != len(p) or np.any(np.abs(w - np.round(w)) > 0.01) or np.any(w < 1):
                why["integral not an integer"] += 1
                continue
            w = np.round(w).astype(int)
            nh = nh_of[g].astype(np.int64)
            ex = ex_of[g]
            if w.sum() == nh.sum():
                use = nh > 0
            elif w.sum() == nh[~ex].sum():
                use = (nh > 0) & ~ex
            else:
                why["masses do not balance"] += 1
                continue
            idx = np.repeat(np.nonzero(use)[0], nh[use]).astype(np.int64)
            peaks_p = np.sort(np.repeat(p, w)).astype(np.float32)
            setsup_h1.setdefault(int(g), []).append((idx, peaks_p))
        print(f"1H set spectra usable: {sum(len(v) for v in setsup_h1.values()):,} on {len(setsup_h1):,} graphs; "
              f"skipped {why}", flush=True)
        del rec, nh_of, ex_of
        import gc; gc.collect()

    head = make_head(hid, pred_hid).to(device)

    def batch_losses(z_node, gids, b_y, b_mask, offs):
        """z_node: (n_nodes_in_batch, hid) trunk output for these graphs; offs: node offset per graph."""
        pred = head(z_node).squeeze(-1)
        yn = (b_y - y_mean) / y_std
        la = F.l1_loss(pred[b_mask], yn[b_mask]) if b_mask.any() else pred.new_zeros(())
        idxs, pks = [], []
        for g, o in zip(gids, offs):
            for idx, pk in setsup_h1.get(int(g), ()):
                idxs.append(idx + int(o))
                pks.append(pk)
        if not idxs:
            return la, pred.new_zeros(()), pred
        L = max(len(x) for x in idxs)
        S = len(idxs)
        I = np.zeros((S, L), np.int64)
        P = np.full((S, L), 1e4, np.float32)
        V = np.zeros((S, L), bool)
        for k, (idx, pk) in enumerate(zip(idxs, pks)):
            I[k, :len(idx)] = idx
            P[k, :len(pk)] = (pk - y_mean) / y_std
            V[k, :len(idx)] = True
        It, Pt, Vt = (torch.as_tensor(x, device=device) for x in (I, P, V))
        e = torch.where(Vt, pred[It], torch.full_like(Pt, 1e4, dtype=pred.dtype))
        d = (torch.sort(e, dim=1).values - Pt).abs() * Vt       # sorted predictions vs sorted peaks, padding masked
        ls = (d.sum(1) / Vt.sum(1)).mean()
        return la, ls, pred

    def offsets(gids):
        o = np.zeros(len(gids), np.int64)
        np.cumsum(store.n_nodes[gids][:-1], out=o[1:])
        return o

    def encode(gids, train=False):
        b = collate(store, pe, gids, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"], b["batch"],
                             b["spd_idx"], b["pad_mask"], b["B"], b["N"],
                             solvent=b.get("solvent") if use_solv else None)
        return z.float(), b

    def predict_folds():
        """per-environment predictions (mean over equivalent atoms) for folds 1-4"""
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
    from train_c13_set import SetSupervision, set_batch
    import train_c13_set_ot as ot
    cy_mean, cy_std = ck["y_mean"], ck["y_std"]
    if a.replay or a.c13_eval:
        c13 = Store(device, a.c13_store)
        c13_pe = load_pe(a.c13_store)
        c13_ss = SetSupervision(a.c13_store, device, a.c13_setsup, kinds=(0, 1, 2))
        c_train = c13.graphs_of_split(0)
        c_train = c_train[(c13.n_nodes[c_train] <= a.max_nodes) & (np.diff(c13.eptr)[c_train] > 0)]
        c_val = np.sort(rng.choice(c13.graphs_of_split(1), a.c13_val, replace=False))
        spec_train = c13_ss.of_graphs(set(c_train.tolist()))
        z_s = np.load(a.c13_store / a.c13_setsup)
        if use_solv and "solvent" in z_s.files:
            g_solv = c13.solvent[c13_ss.graph[spec_train]]
            s_solv = z_s["solvent"][spec_train]
            spec_train = spec_train[~((s_solv != 0) & (g_solv != 0) & (s_solv != g_solv))]
        spec_by_graph = {}
        for s in spec_train:
            spec_by_graph.setdefault(int(c13_ss.graph[s]), []).append(s)
        tau = float(ck.get("tau_ppm", 1.0))
        print(f"13C replay: {len(c_train):,} train graphs, {len(spec_train):,} set spectra, val probe {len(c_val):,}, "
              f"recipe lam {a.lam_c13} sinkhorn tau {tau}", flush=True)

        def c13_val_mae():
            model.eval()
            errs = []
            with torch.no_grad():
                for i in range(0, len(c_val), 256):
                    gids = c_val[i:i + 256]
                    b = collate(c13, c13_pe, gids, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"], b["batch"],
                                    b["spd_idx"], b["pad_mask"], b["B"], b["N"],
                                    solvent=b.get("solvent") if use_solv else None)
                    m = b["mask"]
                    if m.any():
                        errs.append(((out.float()[m] * cy_std + cy_mean) - b["y"][m]).abs())
            return float(torch.cat(errs).mean())

    if a.mode == "joint":
        if not a.replay:
            if not a.c13_eval:
                def c13_val_mae():
                    return float("nan")
            c_train = np.zeros(1, np.int64)
            print("NO 13C replay: the trunk is fine-tuned on this nucleus alone", flush=True)
        v13_0 = c13_val_mae()
        print(f"13C val MAE before fine-tuning: {v13_0:.4f}", flush=True)
        trunk_params = list(model.parameters())
        opt = torch.optim.AdamW([{"params": trunk_params, "lr": a.lr_trunk},
                                 {"params": head.parameters(), "lr": a.lr_head}], weight_decay=a.wd)
        steps_per_epoch = int(np.ceil(len(train_g) / a.batch))
        total = steps_per_epoch * a.epochs

        def lr_factor(step):
            if step < a.head_warm_steps:
                return 0.0
            w = min(1.0, (step - a.head_warm_steps + 1) / a.warmup)
            return w * 0.5 * (1 + np.cos(np.pi * min(step / total, 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_factor, lambda s: 0.5 * (1 + np.cos(np.pi * min(s / total, 1.0)))])
        val_g = store.graphs_of_split(1)
        best, bad, step = 1e9, 0, 0
        start_ep = 0
        if a.resume:
            rk = torch.load(a.resume, map_location="cpu", weights_only=False)
            model.load_state_dict(rk["model"])
            head.load_state_dict(rk["head"])
            start_ep = int(rk["epoch"]) + 1
            best = float(rk["best_val_atoms"])
            for _ in range(start_ep * steps_per_epoch):          # fast-forward the LR schedule
                sched.step()
            step = start_ep * steps_per_epoch
            print(f"RESUMED from {a.resume} (epoch {rk['epoch']}, best val {best:.4f}); continuing at epoch {start_ep}, "
                  f"step {step}, lr trunk {sched.get_last_lr()[0]:.2e} head {sched.get_last_lr()[1]:.2e}", flush=True)
            v13_0 = c13_val_mae()
            print(f"13C val MAE of the resumed checkpoint: {v13_0:.4f}", flush=True)
        for ep in range(start_ep, a.epochs):
            order = rng.permutation(train_g)
            corder = rng.permutation(c_train)
            tl = ts = tc = tcs = 0.0
            nb = 0
            for i in range(0, len(order), a.batch):
                model.train(); head.train()
                gids = np.sort(order[i:i + a.batch])
                z, b = encode(gids, train=True)
                la, ls, _ = batch_losses(z, gids, b["y"], b["mask"], offsets(gids))
                if not a.replay:
                    loss = la + a.lam * ls
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                    opt.step()
                    sched.step()
                    step += 1
                    tl += float(la); ts += float(ls); nb += 1
                    continue
                cg = np.sort(corder[(nb * a.c13_batch) % len(corder):][:a.c13_batch])
                cb = collate(c13, c13_pe, cg, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cout = model(cb["nf"], cb["rwse"], cb["src"], cb["dst"], cb["ef"], cb["slot"], cb["batch"],
                                 cb["spd_idx"], cb["pad_mask"], cb["B"], cb["N"],
                                 solvent=cb.get("solvent") if use_solv else None).float()
                cm = cb["mask"]
                cl = F.l1_loss(cout[cm], ((cb["y"] - cy_mean) / cy_std)[cm]) if cm.any() else cout.new_zeros(())
                cls = cout.new_zeros(())
                n_off = np.zeros(len(cg), np.int64)
                np.cumsum(c13.n_nodes[cg][:-1], out=n_off[1:])
                pos = {int(g): int(o) for g, o in zip(cg, n_off)}
                spec = np.fromiter((s for g in cg for s in spec_by_graph.get(int(g), ())), np.int64)
                if spec.size and a.lam_c13 > 0:
                    packed = set_batch(c13_ss, spec, pos)
                    cls, _ = ot.set_loss_sinkhorn(cout, packed, cy_mean, cy_std, device, "dummy", tau / float(cy_std), 20)
                loss = a.w_het * (la + a.lam * ls) + cl + a.lam_c13 * cls
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                opt.step()
                sched.step()
                step += 1
                tl += float(la); ts += float(ls); tc += float(cl); tcs += float(cls); nb += 1
                if step % 1000 == 0:
                    print(f"  step {step} (epoch {ep}) L1 {tl / nb:.4f} set {ts / nb:.4f} c13L1 {tc / nb:.4f} "
                          f"c13set {tcs / nb:.4f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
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
            v13 = c13_val_mae() if ep % 2 == 1 or ep == a.epochs - 1 else float("nan")
            star = ""
            if v < best - 1e-4:
                best, bad, star = v, 0, " *"
                torch.save({"model": model.state_dict(), "head": head.state_dict(), "dims": ck["dims"],
                            "featurizer": ck.get("featurizer"), "trunk_init": str(a.trunk),
                            # y_mean / y_std = the trunk's 13C head (read by the 13C scorers);
                            # head_y_mean / head_y_std = the 1H head
                            "y_mean": cy_mean, "y_std": cy_std, "head_y_mean": y_mean, "head_y_std": y_std,
                            "z": a.z, "mode": "joint" if a.replay else "finetune", "scratch": bool(a.scratch), "epoch": ep, "best_val_atoms": v, "store": str(a.store),
                            "args": {k: str(v_) for k, v_ in vars(a).items()}}, a.out.with_suffix(".pt"))
            else:
                bad += 1
            print(f"epoch {ep} L1 {tl / nb:.4f} set {ts / nb:.4f} c13L1 {tc / nb:.4f} c13set {tcs / nb:.4f} "
                  f"valMAE(atoms) {v:.4f}{star} c13val {v13:.4f} (start {v13_0:.4f}) [{(time.time() - t0) / 60:.1f} min]",
                  flush=True)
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
