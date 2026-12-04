"""Round 0, steps 2-3 (SI S4.5): Hungarian assignment of every record to the SGNN 2022 prediction
(nmrexp_assign_13c.py; residual and pair margin recorded) and the confidence gate (build_c13_dataset.py: per pair
|residual| <= 2.0 ppm and pair margin >= 0.5 ppm; repeats collapsed to the median; replicate spread > 5 ppm dropped).
The gate step reads <dir>/c13_assignments_r0.csv and writes <dir>/c13_dataset_v1.csv and c13_gate_report.txt.

  python r0_assign_gate.py assign --records <training corpus.csv> --preds <preds.csv> --dir <dir>
  python r0_assign_gate.py gate   --dir <dir> [--dev 2.0 --pm 0.5]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _arg(name):
    i = sys.argv.index(name)
    val = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return Path(val)


def main():
    step = sys.argv.pop(1)
    out_dir = _arg("--dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    if step == "assign":
        import nmrexp_assign_13c as c0
        c0.RECS = _arg("--records")
        c0.PREDS = _arg("--preds")
        c0.OUT = out_dir / "c13_assignments_r0.csv"
        print(f"round 0 assign: {c0.RECS} + {c0.PREDS} -> {c0.OUT}", flush=True)
        c0.main()
    elif step == "gate":
        import build_c13_dataset as c1
        c1.SRC = out_dir / "c13_assignments_r0.csv"
        c1.OUTDIR = out_dir
        print(f"round 0 gate: {c1.SRC} -> {out_dir}", flush=True)
        c1.main()  # remaining argv (--dev/--pm/--spread-drop/--sweep) pass through
    else:
        sys.exit(f"unknown step {step!r}; use assign or gate")


if __name__ == "__main__":
    main()
