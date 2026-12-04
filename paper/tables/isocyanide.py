"""SI Table S6.4 and main-text Figure 4B: the isocyanide carbon, a failure mode learned from mis-mined nitriles.

The isocyanide carbons of genuine isocyanides in the test fold of our corpus (60 environments on 59 molecules; the
environments with an assigned experimental line are scored). Models: Simply2D, the round-1 model on the curated corpus
and the same model trained on the as-mined corpus (one forward pass each, simply2d/predict.py), CSP5
(benchmarks/competitors/csp5/run_csp5.py, 10 conformers) and NMRNet++ (trained on the uncurated corpus; its released
13C checkpoints, one ETKDG conformer, out-of-fold).
data/benchmarks_build/isocyanide/isocyanide_test_envs.csv holds the environments, the assigned experimental shift and
the predictions as scored; --predict <Simply2D ckpt> <round-1 ckpt> <as-mined round-1 ckpt> recomputes the three
Simply2D columns.

  python isocyanide.py <data folder> [<output folder>] [--predict <ckpt> <ckpt> <ckpt>]   -> isocyanide.md
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = [("simply2d", "Simply2D (final model, round 2)"), ("round1", "Simply2D round 1, curated corpus"),
          ("round1_asmined", "Simply2D round 1, as-mined corpus"), ("csp5", "CSP5 (filtered NMRexp, 10 conformers)"),
          ("nmrnetpp", "NMRNet++ (raw NMRexp)")]


def environments(data, ckpts=None):
    iso = pd.read_csv(data / "benchmarks_build/isocyanide/isocyanide_test_envs.csv")
    if ckpts:
        w = Path(tempfile.mkdtemp(prefix="isocyanide_")); iso[["smiles", "solvent"]].drop_duplicates().to_csv(w / "in.csv", index=False)
        for col, ck in zip(["simply2d", "round1", "round1_asmined"], ckpts):
            subprocess.run([sys.executable, str(ROOT / "simply2d/predict.py"), ck, str(w / "in.csv"), str(w / "out.json"), "--work", str(w / "work")], check=True)
            P = json.load(open(w / "out.json")); iso[col] = [P[s]["13C"][str(a)] for s, a in zip(iso.smiles, iso.atom)]
    return iso[iso.assigned.notna()].reset_index(drop=True)   # environments with an assigned experimental line


def main(data, out, ckpts=None):
    sys.stdout.reconfigure(encoding="utf-8")
    iso = environments(data, ckpts)
    md = [f"# Table S6.4. Isocyanide carbon, {len(iso)} environments (experimental median {iso.assigned.median():.1f} ppm)", "",
          "| model | median prediction / ppm | MAE / ppm | within 5 ppm | below 140 ppm |", "|---|---:|---:|---:|---:|"]
    for col, lab in MODELS:
        e = (iso[col] - iso.assigned).abs()
        md.append(f"| {lab} | {iso[col].median():.1f} | {e.mean():.1f} | {(e <= 5).mean():.0%} | {(iso[col] < 140).sum()}/{len(iso)} |")
    (out / "isocyanide.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    a = sys.argv[1:]
    ck = None
    if "--predict" in a:
        i = a.index("--predict"); ck = a[i + 1:i + 4]; a = a[:i] + a[i + 4:]
    main(Path(a[0]), Path(a[1]) if len(a) > 1 else Path("."), ck)
