"""Relabelling round of the 1H loop (SI S7.1, Table S7.1 round 2): a trained 1H checkpoint re-assigns the whole corpus.

The round-1 model (shared-trunk or dedicated) predicts every (molecule, record solvent) pair of the store it was
trained on, so each record is assigned with a prediction in its own solvent; assign_1h.py transports every list onto
those predictions and gate_labels.py applies the same gate as in round 1. The round-2 store is then built from the new
labels with simply2d/build_store.py --nucleus h1, exactly as round 1.

Outputs in --out: preds.csv (key "cansmi solvent_id", rank, pred_ppm, n_h, exch), records_keyed.csv,
assignments.csv (+ assignments_meta.csv; solvent split back out into solvent_id), labels.csv.
usage: python relabel_1h.py --records <curated 1H records> --store <round-1 store> --ckpt <round-1 1H model.pt>
                            --anchors anchors_h1.csv --out <dir> [--procs 4] [--batch 256] [--device cuda]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "simply2d"))
sys.path.insert(0, str(HERE))
import assign_1h  # noqa: E402
from gate_labels import labels  # noqa: E402

EXCH = (7, 8, 16)
T0 = time.time()


def say(s):
    print(f"{s}  [{time.time() - T0:.0f}s]", flush=True)


def _ranks(smi):
    from build_store import _rdkit
    r = _rdkit(smi)
    return None if r is None else (r[0], r[2], r[5])


def predict_pairs(a, recs, out):
    import torch
    from graphgps_het import GraphGPS, collate, load_pe
    from predict import make_head
    from solvents import ID, normalize
    from store import Store
    store = Path(a.store)
    recs["sid"] = [ID[normalize(s if isinstance(s, str) else None)] for s in recs.solvent]
    smiles = (store / "smiles.txt").read_text(encoding="ascii").split("\n")
    gid_of = {s: i for i, s in enumerate(smiles)}
    pairs = sorted({(gid_of[c], int(s)) for c, s in zip(recs.cansmi, recs.sid) if c in gid_of})
    gids = sorted({g for g, _ in pairs})
    say(f"records {len(recs):,}; (graph, solvent) pairs {len(pairs):,} over {len(gids):,} graphs "
        f"(records whose molecule is not in the store: {int((~recs.cansmi.isin(gid_of)).sum()):,})")
    with ProcessPoolExecutor(a.procs) as pool:
        rk = dict(zip(gids, pool.map(_ranks, [smiles[g] for g in gids], chunksize=500)))
    say("label ranks computed")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    d = ck["dims"]
    model = GraphGPS(hid=d["hid"], heads=d["heads"], depth=d["depth"], pred_hid=d["pred_hid"],
                     hetero=d.get("hetero", False), solvent=True)
    model.load_state_dict(ck["model"])
    model = model.to(a.device).eval()
    head = make_head(d["hid"], d["pred_hid"]).to(a.device).eval()
    head.load_state_dict(ck["head"])
    st = Store(a.device, store)
    pe = load_pe(store)
    layers, seen = [], {}
    for g, s in pairs:                  # a molecule reported in k solvents goes into k layers (a batch needs unique graphs)
        k = seen.get(g, 0)
        seen[g] = k + 1
        if k == len(layers):
            layers.append([])
        layers[k].append((g, s))
    chunks = []
    for lay in layers:
        lay.sort(key=lambda p: -int(st.n_nodes[p[0]]))
        chunks += [sorted(lay[i:i + a.batch]) for i in range(0, len(lay), a.batch)]
    rows, n_fail = [], 0
    with torch.no_grad():
        for ci, chunk in enumerate(chunks):
            g = np.array([p[0] for p in chunk])
            b = collate(st, pe, g, a.device)
            solv = torch.as_tensor([p[1] for p in chunk], dtype=torch.long, device=a.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode(b["nf"], b["rwse"], b["src"], b["dst"], b["ef"], b["slot"], b["batch"],
                                 b["spd_idx"], b["pad_mask"], b["B"], b["N"], solvent=solv)
            p = (head(z.float()).squeeze(-1) * ck["head_y_std"] + ck["head_y_mean"]).cpu().numpy()
            off = 0
            for gg, s in chunk:
                n = int(st.n_nodes[gg])
                v = p[off:off + n]
                off += n
                r = rk.get(gg)
                if r is None or len(r[0]) != n:
                    n_fail += 1
                    continue
                ranks, z_, nh = r
                key = f"{smiles[gg]} {s}"
                for x in np.unique(ranks[nh > 0]):
                    sel = (ranks == x) & (nh > 0)
                    rows.append((key, int(x), round(float(v[sel].mean()), 4), int(nh[sel].sum()), int(z_[sel][0] in EXCH)))
            if ci % 1000 == 0:
                say(f"  chunk {ci:,}/{len(chunks):,}")
    say(f"predicted; rank/node mismatch {n_fail}")
    pd.DataFrame(rows, columns=["cansmi", "rank", "pred_ppm", "n_h", "exch"]).to_csv(out / "preds.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--skip_predict", action="store_true", help="resume after the prediction step (preds.csv exists)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = pd.read_csv(a.records, engine="pyarrow")
    if not (a.skip_predict and (out / "preds.csv").exists()):
        predict_pairs(a, recs, out)
    else:
        from solvents import ID, normalize
        recs["sid"] = [ID[normalize(s if isinstance(s, str) else None)] for s in recs.solvent]
    k = recs.drop(columns="sid").copy()
    k["cansmi"] = recs.cansmi + " " + recs.sid.astype(str)          # each record is assigned in its own solvent
    k.to_csv(out / "records_keyed.csv", index=False)
    assign_1h.run(out / "records_keyed.csv", out / "preds.csv", out / "assignments.csv", a.procs)
    df = pd.read_csv(out / "assignments.csv", engine="pyarrow")
    sp = df.cansmi.str.rsplit(" ", n=1, expand=True)
    df.insert(2, "solvent_id", sp[1].astype(int))
    df["cansmi"] = sp[0]
    df.to_csv(out / "assignments.csv", index=False)
    say(f"split the solvent key back out: {len(df):,} rows over {df.rec_idx.nunique():,} records")
    labels(out / "assignments.csv", a.anchors, out / "labels.csv", "model_round2")


if __name__ == "__main__":
    main()
