"""Table S1.3: records flagged by each detector on the stage-1 corpus, and how many of them the published corpus changed.

Detector outputs (curation/detectors/*.py run on the stage-1 records, file names as below) are read from <det_dir>.
A flagged record counts as changed when its as-mined record (doi + structure) was corrected, repaired or removed in the
published corpus (outcomes.py). Rows:
  shared list            shared_lists.csv, structures of groups with different formulas
  replicates             replicates.csv, verdict outlier or chemistry_decided
  impossible lines       impossible_lines.csv
  bled locants           bled_locants.csv
  peak-count bounds      complex_records.csv, lines_gt_C / C_gt_lines
  impossible stereo      impossible_stereo.csv
  structural oddities    complex_records.csv, odd_atom / strained / series_flip
  misfit                 complex_records.csv, misfit (complex_scan.py --assign misfit_residuals.csv)

  python stats/detector_table.py <det_dir> <as-mined.csv> <stage1_excluded_13c.csv> <patch_list_13c.csv>
                                 <additions_13c.csv> <out.md>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import outcomes as O  # noqa: E402


def main(det, src, excluded, patches, additions, out_md):
    det = Path(det)
    am, kept, _ = O.load(src, excluded)
    fin, _ = O.build(kept, patches, additions, "published")
    cls, _ = O.classify(am, fin)
    changed_keys = set(zip(am.doi[cls != "unchanged"], am.cansmi[cls != "unchanged"]))

    def row(name, keys):
        k = list(keys)
        return name, len(k), sum(x in changed_keys for x in k)

    rows = []
    sl = pd.read_csv(det / "shared_lists.csv")
    sl = sl[sl["shape"] == "diff_formula"]
    rows.append(row("shared list (different formulas)", [(d, s) for d, x in zip(sl.doi, sl.structures) for s in str(x).split("|")]))
    rp = pd.read_csv(det / "replicates.csv")
    rp = rp[rp.verdict.isin(["outlier", "chemistry_decided"])]
    rows.append(row("replicates (outlier / chemistry-decided)", zip(rp.doi, rp.cansmi)))
    il = pd.read_csv(det / "impossible_lines.csv")
    rows.append(row("impossible lines", zip(il.doi, il.cansmi)))
    if (det / "bled_locants.csv").exists():
        bl = pd.read_csv(det / "bled_locants.csv").drop_duplicates(["doi", "cansmi", "shifts"])
        rows.append(row("bled locants", zip(bl.doi, bl.cansmi)))
    cx = pd.read_csv(det / "complex_records.csv")
    for col, name in [("lines_gt_C", "peak-count bounds: more lines than environments + 2"),
                      ("C_gt_lines", "peak-count bounds: fewer than 0.6 x environments"),
                      ("odd_atom", "structural oddities: odd atom"), ("strained", "structural oddities: strained ring fusion"),
                      ("series_flip", "structural oddities: stereo inconsistent within a series"),
                      ("misfit", "misfit (complex records)")]:
        x = cx[cx[col].astype(str).str.lower() == "true"]
        rows.append(row(name, zip(x.doi, x.cansmi)))
    if (det / "impossible_stereo.csv").exists():
        st = pd.read_csv(det / "impossible_stereo.csv")
        rows.insert(len(rows) - 4, row("impossible stereochemistry", zip(st.doi, st.cansmi)))
    md = ["# Table S1.3: detectors on the stage-1 corpus", "", f"complex records: {len(cx):,}", "",
          "| detector | records flagged | of these changed in NMRexp-C |", "|---|---:|---:|"]
    md += [f"| {n} | {f:,} | {c:,} ({100 * c / max(f, 1):.0f} %) |" for n, f, c in rows]
    Path(out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:7])
