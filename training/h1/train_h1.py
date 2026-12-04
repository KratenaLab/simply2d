"""1H training runs of SI S7.2 / S7.3 (Tables S7.2, S7.3): one YAML config per reported run, trained by the shared
1H trainer (trainer_1h.py) with the 1H set term.

Loss (S7.1): assigned L1 on the gated labels + lam x the 1H set term: each atom's prediction repeated once per proton,
each printed signal once per integral unit, both sorted; the mean absolute difference is the 1D optimal transport
cost with integer masses. Shared-trunk runs fine-tune the Simply2D 13C trunk with one 13C replay batch per step
(assigned L1 + Sinkhorn set term); dedicated runs (scratch: 1) start from random weights with the same dimensions.

The 1H loop (the order the configs are run in):
  1. sgnn1h_predict.py + assign_1h.py + gate_labels.py --source sgnn_round1    round-1 labels (SGNN 2022 assigner)
  2. simply2d/build_store.py --nucleus h1 --split 98 (+ simply2d/build_pe_sidecar.py)            round-1 store
  3. train_h1.py configs/h1_shared_r1.yaml, configs/h1_dedicated_r1.yaml (+ the S7.3 ablations on the round-1 store;
     h1_abl_asmined uses a round-1 store built the same way from the as-mined records)
  4. relabel_1h.py with each round-1 model -> round-2 labels -> build_store.py               round-2 stores
  5. train_h1.py configs/h1_shared_r2.yaml, h1_shared_r2_noreplay.yaml, h1_dedicated_r2.yaml (= Simply2D-1H)
GPU training is not bit-reproducible; --check compares a config with the arguments stored in a trained checkpoint.

Placeholders in the configs: ${STORES} (folder of the graph stores), ${MODELS} (folder of the checkpoints).
usage: python train_h1.py configs/h1_dedicated_r2.yaml --stores <dir> --models <dir> --out <models dir>/h1_dedicated_r2
       python train_h1.py configs/h1_dedicated_r2.yaml --check <trained .pt>      (no training)
       python train_h1.py configs/h1_dedicated_r2.yaml --print ...                (print the trainer command line)
"""
import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PATH_KEYS = ("store", "trunk", "c13_store")


def load(cfg, stores="${STORES}", models="${MODELS}"):
    c = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
    for k in PATH_KEYS:
        c[k] = c[k].replace("${STORES}", str(stores)).replace("${MODELS}", str(models))
    return c


def argv_of(c, out):
    return ["trainer_1h.py"] + [x for k, v in c.items() for x in (f"--{k}", str(v))] + ["--out", str(out)]


def check(c, ckpt):
    """config vs the arguments saved in a checkpoint (paths compared by file name; arguments the run left unused,
    the 13C replay store of a run without replay, are reported but not counted)"""
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    unused = {"c13_store"} if not int(c["replay"]) and not int(c["c13_eval"]) else set()
    bad = []
    for k, v in c.items():
        if k in PATH_KEYS:
            continue
        if float(a[k]) != float(v) if _num(v) else str(a[k]) != str(v):
            bad.append((k, v, a[k]))
    for k in ("store", "c13_store"):
        print(f"  {k}: config {Path(c[k]).name}  checkpoint {Path(a[k]).name}" + ("  (unused)" if k in unused else ""))
    print(f"  epoch of the saved best checkpoint: {ck["epoch"]}")
    print("CONFIG MATCHES CHECKPOINT" if not bad else f"MISMATCH: {bad}")
    return not bad


def _num(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stores", default="${STORES}")
    ap.add_argument("--models", default="${MODELS}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", default=None)
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    c = load(a.config, a.stores, a.models)
    if a.check:
        sys.exit(0 if check(c, a.check) else 1)
    argv = argv_of(c, a.out or Path(a.models) / Path(a.config).stem)
    print(" ".join(argv), flush=True)
    if a.print:
        return
    sys.path.insert(0, str(HERE))
    import trainer_1h
    sys.argv = argv
    trainer_1h.main()


if __name__ == "__main__":
    main()
