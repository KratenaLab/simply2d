"""PRISM mol2spec (github.com/alhqlearn/PRISM; checkpoints mol2spec_C13_best.pt and mol2spec_H1_best.pt from its Zenodo
record) on a SMILES list, through the repository's own nmr_predict_smiles_list.py: fp32, batch size 32. The output CSV
holds a predicted 13C peak list per molecule (column NMR_processed_13C), not per-atom shifts.

usage: python run_prism.py <structures.smi> <out.csv> --repo <PRISM checkout> --checkpoints <folder with the two .pt>
       [--python <interpreter of the PRISM environment>]
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main(argv):
    smi, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    repo, ck, py = Path(opt("--repo")), Path(opt("--checkpoints")), opt("--python", sys.executable)
    inp = out.with_suffix(".input.csv")
    pd.DataFrame({"smiles": [l.split()[0] for l in open(smi) if l.strip()]}).to_csv(inp, index=False)
    cmd = [py, "-I", "-u", "nmr_predict_smiles_list.py", "--input_file", str(inp), "--smiles_col", "smiles", "--output_csv", str(out),
           "--checkpoint_13c", str(ck / "mol2spec_C13_best.pt"), "--checkpoint_1h", str(ck / "mol2spec_H1_best.pt"),
           "--precision", "fp32", "--batch_size", "32"]
    sys.exit(subprocess.run(cmd, cwd=repo / "mol2spec").returncode)


if __name__ == "__main__":
    main(sys.argv[1:])
