"""Rule classes "decimal split" and "lost leading digit" (SI S1.4, Table S1.4): list-parsing errors repaired from the
list itself. No structure, no model.

  decimal_split  one value split at a decimal comma/point into an integer and a digit ("23;3" for 23.3): two
                 neighbouring entries, the first printed without decimals, the second a bare single digit 0-9. The
                 pair is merged (a + b/10) when the merged value lies between its neighbours in the printed order
                 (inclusive), i.e. the merge keeps the list's order; at either end of the list only one neighbour exists and no
                 order check is made. Only the first such pair of a list is considered.
  lost_digit     a value missing its leading digit(s) in a descending list ("3.2" for 138.2): the list is in
                 descending order after its first entry, the first entry is 0-20 ppm and the second >= 100 ppm. The
                 corrupt first value is removed (the true value cannot be known; a missing line costs nothing under
                 the set loss, a wrong one does).

    python list_repairs.py <records.csv> <out_dir>
-> <out_dir>/decimal_split_patch_rows.csv, lost_digit_patch_rows.csv (repair_peaks rows, pinned with match_shifts)
"""
import argparse
from pathlib import Path

import pandas as pd

COLS = ["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by", "match_shifts"]


def is_int_literal(s):
    s = s.strip()
    return s.lstrip("-").isdigit()


def decimal_split(shifts):
    """(merged list string, 'a;b') or None"""
    t = [x.strip() for x in str(shifts).split(";") if x.strip()]
    for i in range(len(t) - 1):
        a, b = t[i], t[i + 1]
        if not (is_int_literal(a) and len(b) == 1 and b.isdigit()):
            continue
        m = float(a) + (-1 if a.startswith("-") else 1) * int(b) / 10
        prev = float(t[i - 1]) if i > 0 else None
        nxt = float(t[i + 2]) if i + 2 < len(t) else None
        ok = True
        if prev is not None and nxt is not None:
            ok = min(prev, nxt) <= m <= max(prev, nxt)
        if ok:
            new = t[:i] + [f"{m:g}" if abs(m - round(m)) > 1e-9 else f"{m:.1f}"] + t[i + 2:]
            return ";".join(new), f"{a};{b}"
        return None
    return None


def lost_digit(shifts):
    v = [float(x) for x in str(shifts).split(";") if x.strip()]
    if len(v) < 3:
        return None
    t = v[1:]
    if v[0] < v[1] and all(a >= b for a, b in zip(t, t[1:])) and 0 <= v[0] < 20 and v[1] >= 100:
        return ";".join(x.strip() for x in str(shifts).split(";")[1:] if x.strip()), v[0], v[1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    c = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"], dtype=str)
    ds, ld = [], []
    for d, s, sh in zip(c.doi, c.cansmi, c.shifts):
        r = decimal_split(sh)
        if r:
            ds.append(dict(doi=d, cansmi=s, action="repair_peaks", value=r[0], provenance="decimal_split",
                           reason=f"list extraction split one value at a decimal comma/point into an integer + single "
                                  f"digit ({r[1]} -> one line); merged", verified_by="rule", match_shifts=sh))
        r = lost_digit(sh)
        if r:
            ld.append(dict(doi=d, cansmi=s, action="repair_peaks", value=r[0], provenance="lost_leading_digit",
                           reason=f"RULE lost leading digit: list printed descending but starts with {r[1]:g} before "
                                  f"{r[2]:g} (the PDF text layer dropped the leading digit); the corrupt first value "
                                  f"is removed (a missing line costs nothing under the set loss, a wrong one does)",
                           verified_by="rule", match_shifts=sh))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ds, columns=COLS).to_csv(a.out_dir / "decimal_split_patch_rows.csv", index=False)
    pd.DataFrame(ld, columns=COLS).to_csv(a.out_dir / "lost_digit_patch_rows.csv", index=False)
    print(f"records {len(c):,}; decimal split merged {len(ds):,}; lost leading digit removed {len(ld):,}")


if __name__ == "__main__":
    main()
