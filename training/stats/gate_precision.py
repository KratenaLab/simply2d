"""SI Table S4.5: assigner accuracy and gate precision on the nmrshiftdb2 hold-out, where the true assignment is known.

Benchmark: the spectra of the nmrshiftdb2 10 % hold-out whose molecules are novel (connectivity key not in the training
fold of the store every 13C round trains on), one row per carbon environment (canonical rank) with its assigned shift.
Each spectrum is re-assigned blind, exactly as the relabelling assigns the literature lists: Hungarian matching of the
assigner's per-environment predictions onto the spectrum's own lines. Per environment:
  dev      |assigned line - prediction|
  margin   cost of the next-best line minus the cost of the chosen one (the gate's pair margin)
  correct  the assigned line carries the environment's true shift (± 0.05 ppm)
Gate: kept iff dev <= 2 ppm and margin >= 0.5 ppm; rejected by margin = dev <= 2 ppm and margin < 0.5 ppm; rejected by
deviation = dev > 2 ppm. Spectra with fewer than two environments, or with an environment the assigner did not
predict, are skipped.

  python gate_precision.py <spectra.csv> <label>=<predictions.csv> [...] [--train-keys <keys.txt>]
spectra.csv: spec, smiles, rank, shift. nmrshiftdb2 data are not redistributed; build the file from the public
nmrshiftdb2withsignals.sd: training/extract_nmrshiftdb2_13c.py (-> nmrshiftdb2_13c.csv), training/make_nmrshiftdb2_split.py
(-> nmrshiftdb2_split.csv), keep the hold-out molecules' rows with spec = "nmrshiftdb2:<nmrshiftdb_id>:<spectrum_idx>",
rank = canonical_rank. predictions.csv: smiles, rank, pred (simply2d/predict.py, or training/r0_sgnn_predict.py for the
round-0 assigner, on the hold-out SMILES). --train-keys: one connectivity key per line (the training fold of the store);
spectra of molecules with a listed key are removed first, which leaves the novel hold-out of Table S4.5.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simply2d"))


def pairs(spec, pred):
    rows = []
    for sid, g in spec.groupby("spec"):
        pv = pred.reindex(list(zip(g.smiles, g["rank"]))).to_numpy(dtype=float)
        if len(g) < 2 or np.isnan(pv).any():
            continue
        obs = g["shift"].to_numpy(dtype=float)
        C = np.abs(pv[:, None] - obs[None, :])
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            other = np.delete(C[i], j)
            rows.append(dict(spec=sid, dev=C[i, j], margin=(other.min() - C[i, j]) if len(other) else np.inf,
                             correct=abs(obs[j] - obs[i]) <= 0.05))
    return pd.DataFrame(rows)


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    spec = pd.read_csv(argv[0])
    if "--train-keys" in argv:
        from rdkit import Chem
        from build_store import conn_key
        keys = set(Path(argv[argv.index("--train-keys") + 1]).read_text().split())
        u = spec.smiles.unique(); k = {s: conn_key(Chem.MolFromSmiles(s)) for s in u}
        spec = spec[~spec.smiles.map(k).isin(keys)]
    arms = [a.split("=", 1) for i, a in enumerate(argv[1:], 1) if "=" in a and argv[i - 1] != "--train-keys"]
    print(f"hold-out: {spec.smiles.nunique():,} molecules, {spec.spec.nunique():,} spectra\n")
    print("| assigner | pairs | all pairs correct | kept by gate | kept, correct | rejected by margin | "
          "rejected by margin, correct | rejected by deviation | rejected by deviation, correct |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, f in arms:
        x = pairs(spec, pd.read_csv(f).set_index(["smiles", "rank"]).pred); n = len(x)
        kp = x[(x.dev <= 2) & (x.margin >= 0.5)]; rj = x[(x.dev <= 2) & (x.margin < 0.5)]; far = x[x.dev > 2]
        print(f"| {label} | {n:,} | {x.correct.mean():.1%} | {len(kp) / n:.1%} | {kp.correct.mean():.1%} | {len(rj) / n:.1%} | "
              f"{rj.correct.mean():.1%} | {len(far) / n:.1%} | {far.correct.mean():.1%} |")


if __name__ == "__main__":
    main(sys.argv[1:])
