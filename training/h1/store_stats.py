"""Counts of a 1H training store (SI S2.6 Table S2.5 "training molecules", S7.1 Table S7.1 "labelled nodes in the
training store"): graphs per fold and labelled nodes per fold, from the store files of simply2d/build_store.py.

Folds: 0 train, 1 val, 2 test (the split written by build_store.py --split 98).
usage: python store_stats.py <store dir> [<store dir> ...]
"""
import sys
from pathlib import Path

import numpy as np


def stats(store):
    p = Path(store)
    split = np.load(p / "split.npy")
    mask = np.load(p / "mask.npy", mmap_mode="r")
    ptr = np.load(p / "node_ptr.npy")
    lab = np.add.reduceat(np.asarray(mask, dtype=np.int64), ptr[:-1]) if len(ptr) > 1 else np.zeros(0, np.int64)
    lab[np.diff(ptr) == 0] = 0
    names = {0: "train", 1: "val", 2: "test"}
    parts = ", ".join(f"{names.get(int(f), f)} {int((split == f).sum()):,}" for f in np.unique(split))
    nodes = ", ".join(f"{names.get(int(f), f)} {int(lab[split == f].sum()):,}" for f in np.unique(split))
    print(f"{p.name}: graphs {len(split):,} ({parts}); labelled nodes {int(lab.sum()):,} ({nodes})")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        stats(s)
