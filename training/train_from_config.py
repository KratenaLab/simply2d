"""Train one 13C model from its config (training/configs/c13/<run>.json): every run of the paper has one config.

A config names the store role (e.g. store_round0_s90), the set-supervision file inside it and the exact arguments of
train_c13_gps_het.py. An `init` or `split_file` argument is resolved against --models / the store folder.

  python train_from_config.py <config.json> --stores <folder with the stores> --out <checkpoint.pt> [--models <dir>]
                              [--dry-run]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def command(cfg, stores, out, models):
    store = Path(stores) / cfg["store"]
    cmd = [sys.executable, "-u", str(HERE / "train_c13_gps_het.py"), "--out", str(out), "--store", str(store),
           "--setsup", cfg["set_supervision"]]
    for k, v in cfg["args"].items():
        if k == "init":
            v = str(Path(models) / v)
        elif k == "split_file":
            pass                                   # a file name inside the store; the Store class joins it
        cmd += [f"--{k}", str(v)]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=".")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    cmd = command(cfg, a.stores, a.out, a.models)
    print(" ".join(cmd), flush=True)
    if not a.dry_run:
        raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
