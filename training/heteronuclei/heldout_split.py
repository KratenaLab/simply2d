"""Held-out molecules of the fixed per-nucleus split (19F, 11B, 29Si) as one compact json for build_het_store.py.

The validation and test molecules of this split stay out of every training fold (SI S2.6), so the split files are
read, never recomputed. Only the held-out lists are kept: val_mols (split code 1) and test_mols (code 2); a molecule in
both is a test molecule. The 19F split file has separate lists per source (val_exp_mols, val_nmrexp_mols, ...; its
other lists are not a split and are ignored); they are merged here.

usage: python heldout_split.py <split.json> <heldout_split.json>
"""
import json
import sys
from pathlib import Path


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    sp = json.loads(src.read_text())
    out = {}
    for prefix in ("val_", "test_"):
        names = [n for n in sp if n.startswith(prefix) and n.endswith("mols")]
        out[prefix + "mols"] = sorted({s for n in names for s in sp[n]})
        print(f"{prefix}mols: {len(out[prefix + 'mols']):,} from {', '.join(names)}")
    dst.write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
