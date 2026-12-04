"""Hand corrections to Ilm-NMR-P31, applied when the combined 31P corpus is built (SI S2.4).

The Ilm-NMR-P31 file itself is never edited: the correction tables (tab-separated, one row per correction, each with
its source DOI and locator; data/heteronuclei/p31_ilm_corrections/*.tsv) are applied while the corpus is read, so the
upstream dataset stays pristine and every change is traceable. Files whose name starts with "_" and files without an
`action` column are not read.

Actions (column `action`):
  correct       replace the shift; the structure was right
  relabel       replace the structure (`new_smiles`); the number was right but filed against the wrong species
  delete        drop the measurement; used only where there is no confirmed value to correct it to
  drop_outlier  drop one specific measurement of a molecule that has repeats, identified by its value in `shift_ppm`

Corrections are keyed on RDKit canonical SMILES and apply to every row of that molecule; drop_outlier matches on the
value (within 0.05 ppm) and retires at most one row per listed value.
"""
import csv
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ACTIONS = {"", "correct", "relabel", "delete", "drop_outlier"}
# Tolerance for matching a drop_outlier row to its measurement. The CSV prints
# a rounded decimal and the packed npz holds float32, so this must be loose
# enough to bridge that and tight enough that it can only ever name the row it
# was written for.
DROP_TOL = 0.05


def _canon(smi):
    m = Chem.MolFromSmiles((smi or "").strip())
    return Chem.MolToSmiles(m) if m is not None else None


class Corrections:
    def __init__(self):
        self.delete = {}      # cansmi -> reason
        self.shift = {}       # cansmi -> new shift
        self.relabel = {}     # cansmi -> new cansmi
        self.drop_value = {}  # cansmi -> [outlier value, ...]
        self.provenance = {}  # cansmi -> (doi, locator)

    def __len__(self):
        return (len(self.delete) + len(self.shift) + len(self.relabel)
                + sum(len(v) for v in self.drop_value.values()))

    def apply_rows(self, rows, verbose=True):
        """rows: [(idx, smiles, shift)] -> corrected [(idx, smiles, shift)].

        `smiles` may be any form (the CSV ships OpenBabel's); it is
        canonicalized here purely to look the correction up, and the ORIGINAL
        string is passed through untouched when nothing matches, so an
        uncorrected build is unaffected by this pass.
        """
        out, n_del, n_shift, n_rel, unseen = [], 0, 0, 0, set(self.keys())
        n_drop = 0
        # Each listed outlier may retire at most ONE row. Without this a
        # molecule holding the same wrong number twice would lose both, which
        # is a claim the audit never made.
        drop_budget = {(c, v): 1 for c, vs in self.drop_value.items() for v in vs}
        for idx, smi, shift in rows:
            c = _canon(smi)
            if c is None:
                out.append((idx, smi, shift))
                continue
            unseen.discard(c)
            if c in self.delete:
                n_del += 1
                continue
            hit = next((v for v in self.drop_value.get(c, ())
                        if abs(shift - v) <= DROP_TOL and drop_budget[(c, v)] > 0),
                       None)
            if hit is not None:
                drop_budget[(c, hit)] -= 1
                n_drop += 1
                continue
            if c in self.relabel:
                smi = self.relabel[c]
                n_rel += 1
            if c in self.shift:
                shift = self.shift[c]
                n_shift += 1
            out.append((idx, smi, shift))
        if verbose:
            print(f"corrections applied: {n_shift} shift, {n_rel} relabel, "
                  f"{n_del} deleted, {n_drop} outlier(s) dropped  "
                  f"({len(rows)} -> {len(out)} rows)")
            unspent = [k for k, b in drop_budget.items() if b > 0]
            if unspent:
                print(f"  WARNING: {len(unspent)} drop_outlier row(s) matched "
                      f"no measurement at that value:")
                for c, v in sorted(unspent):
                    print(f"    {v:+.2f}  {c}")
            if unseen:
                print(f"  WARNING: {len(unseen)} correction(s) matched NOTHING "
                      f"in this build — stale entry or a SMILES that no longer "
                      f"canonicalizes the same way:")
                for c in sorted(unseen):
                    print(f"    {c}")
        return out

    def keys(self):
        return (set(self.delete) | set(self.shift) | set(self.relabel)
                | set(self.drop_value))


def load_corrections(lit_dir, corpus_counts=None, verbose=True):
    """Read every *.tsv in `lit_dir` that carries an `action` column.

    `corpus_counts` (optional) maps canonical SMILES -> number of measurements
    in the corpus; when given, a correction targeting a molecule with repeats
    is REFUSED rather than silently rewriting all of them.
    """
    corr = Corrections()
    lit_dir = Path(lit_dir)
    if not lit_dir.is_dir():
        return corr
    problems = []
    for f in sorted(lit_dir.glob("*.tsv")):
        if f.name.startswith("_"):
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            if "action" not in (rd.fieldnames or []):
                continue                      # a plain literature file
            for i, row in enumerate(rd, start=2):
                act = (row.get("action") or "").strip().lower()
                if act in ("", "correct") and not (row.get("smiles") or "").strip():
                    continue
                if act not in ACTIONS:
                    problems.append(f"{f.name}:{i}: unknown action {act!r}")
                    continue
                c = _canon(row.get("smiles"))
                if c is None:
                    problems.append(f"{f.name}:{i}: SMILES does not parse")
                    continue
                if not (row.get("doi") or "").strip():
                    problems.append(f"{f.name}:{i}: correction with no source")
                    continue
                if corpus_counts is not None:
                    n = corpus_counts.get(c, 0)
                    if n == 0:
                        problems.append(f"{f.name}:{i}: target not in corpus")
                        continue
                    if n > 1 and act != "drop_outlier":
                        problems.append(
                            f"{f.name}:{i}: target has {n} measurements — a "
                            f"correction cannot say which one it fixes")
                        continue
                    if n == 1 and act == "drop_outlier":
                        problems.append(
                            f"{f.name}:{i}: drop_outlier on an n==1 molecule — "
                            f"nothing outvotes it; use delete with a source")
                        continue
                if act == "drop_outlier":
                    val = (row.get("shift_ppm") or "").strip()
                    try:
                        corr.drop_value.setdefault(c, []).append(float(val))
                        corr.provenance[c] = ((row.get("doi") or "").strip(),
                                              (row.get("locator") or "").strip())
                    except ValueError:
                        problems.append(f"{f.name}:{i}: drop_outlier needs the "
                                        f"outlier's value in shift_ppm")
                    continue
                corr.provenance[c] = ((row.get("doi") or "").strip(),
                                      (row.get("locator") or "").strip())
                if act == "delete":
                    corr.delete[c] = (row.get("notes") or "").strip()
                    continue
                if act == "relabel":
                    nc = _canon(row.get("new_smiles"))
                    if nc is None:
                        problems.append(f"{f.name}:{i}: relabel with no valid new_smiles")
                        continue
                    corr.relabel[c] = nc
                val = (row.get("shift_ppm") or "").strip()
                if val:
                    try:
                        corr.shift[c] = float(val)
                    except ValueError:
                        problems.append(f"{f.name}:{i}: shift_ppm not a number")
                elif act != "relabel":
                    problems.append(f"{f.name}:{i}: {act} with no shift_ppm")
    if verbose:
        print(f"corrections loaded: {len(corr.shift)} shift, "
              f"{len(corr.relabel)} relabel, {len(corr.delete)} delete")
        for p in problems:
            print(f"  REJECTED {p}")
    return corr
