"""1H step 3: model screen used as a flagger (SI S2.1, Table S2.1 step 3). No model output becomes a label.

Inputs (all precomputed, nothing is predicted here):
  --h1_fit     a 1H assignment table of a screening 1H model on the as-mined records (assign_1h.py output columns
               rec_idx, n_h, dev, exch; rec_idx = row of the as-mined file). Per record over carbon-bound
               environments: fit = proton-weighted mean |pred - assigned shift|, frac_off = share of those protons
               more than 0.5 ppm off.
  --c13_fit    a 13C assignment table of the round-1 13C model (rec_idx, resid, doi, cansmi): the fit of the same
               paper's 13C record of the same drawn structure (the twin), c13fit = mean |resid| (best record).
  --live       the corpus after steps 1 and 2 (apply_patches_1h.py --upto 2): only records still live are screened.
Why both spectra: a wrong drawing makes both disagree; a 1H list filed under the wrong compound leaves the 13C twin
fine. Where only the 1H model speaks it can be wrong on chemistry it has not learned (a cyclopropene =CH), which puts
one environment far off, while a wrong list puts many off, hence frac_off >= 0.3. Molecules with exchangeable H are left
out of the 1H-only rules (the screening model is solvent-blind).

Rules
  S1 both_bad   fit > 0.5 and c13fit > 3 ppm                                                          -> drop
  S2 h1_only    fit > 0.5, frac_off >= 0.3, twin fine (c13fit < 1), no exchangeable H, not an enol case -> drop
  S3 no_twin    fit > 0.8, frac_off >= 0.3, no 13C twin, no exchangeable H, not an enol case          -> drop
  S4 a list shared across papers (identical shifts and integrals on different connectivity): a record keeps it if its
     structure fits (fit <= 0.20), else drops; several structures can fit one list when they differ where there is
     no H (aryl-CF3 vs aryl-C4F9), then all stay.
  S5 step-1 leftovers (13C list-level corrections, unconfirmed subscript swaps, ambiguous keys; --leftovers): the drawn
     structure stays if fit <= 0.20, else drop.

Out (in --out): patches_model_screen.csv (patch-list schema, step 3), screen_report.txt.
usage: python screen_1h.py --records h1_records.csv --h1_fit h1_assignments_screen.csv --c13_fit c13_assign_r1.csv
                           --live h1_records_step2.csv --flags h1_flags.csv --enol_cases enol_cases.csv
                           --leftovers transfer_leftovers_1h.csv --out <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    for k in ("records", "h1_fit", "c13_fit", "live", "flags", "enol_cases", "leftovers", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(a.h1_fit, usecols=["rec_idx", "n_h", "dev", "exch"], engine="pyarrow")
    A = A[A.exch == 0]
    A["w"] = A.n_h * A.dev
    A["off"] = A.n_h * (A.dev > 0.5)
    g = A.groupby("rec_idx").agg(w=("w", "sum"), h=("n_h", "sum"), off=("off", "sum"))
    g["fit"], g["frac_off"] = g.w / g.h, g.off / g.h

    C = pd.read_csv(a.c13_fit, usecols=["rec_idx", "resid", "doi", "cansmi"], engine="pyarrow")
    C["a"] = C.resid.abs()
    c = C.groupby("rec_idx").agg(doi=("doi", "first"), cansmi=("cansmi", "first"), c13fit=("a", "mean"))
    tw = c.groupby(["doi", "cansmi"]).c13fit.min().reset_index()

    R = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts", "integrals", "n_h_exch"], engine="pyarrow")
    R["rec_idx"] = np.arange(len(R))
    R = R.merge(g[["fit", "frac_off"]], left_on="rec_idx", right_index=True, how="left").merge(tw, on=["doi", "cansmi"], how="left")
    R["key"] = R.doi + "|" + R.cansmi + "|" + R.shifts.astype(str)
    cl = pd.read_csv(a.live, usecols=["doi", "cansmi", "shifts"], engine="pyarrow")
    R["live"] = R.key.isin(set(cl.doi + "|" + cl.cansmi + "|" + cl.shifts.astype(str)))
    enol = set(pd.read_csv(a.enol_cases).cansmi)
    R["enol"] = R.cansmi.isin(enol)
    L = R[R.live & R.fit.notna()]

    rows = []

    def drop(df, prov, why):
        for r in df.itertuples(index=False):
            rows.append(dict(doi=r.doi, cansmi=r.cansmi, action="drop_record", value="", provenance=prov,
                             reason=why.format(fit=r.fit, frac=r.frac_off, c13=r.c13fit), verified_by="model_screen",
                             match_shifts=r.shifts))

    base = (L.n_h_exch == 0) & ~L.enol & (L.frac_off >= 0.3)
    s1 = L[(L.fit > 0.5) & (L.c13fit > 3)]
    s2 = L[(L.fit > 0.5) & (L.c13fit < 1) & base]
    s3 = L[(L.fit > 0.8) & L.c13fit.isna() & base]
    drop(s1, "h1_screen_both", "drawn structure fits neither spectrum: 1H mean error {fit:.2f} ppm (screening 1H model), "
                               "13C twin mean error {c13:.2f} ppm (13C model)")
    drop(s2, "h1_screen_h1_only", "1H list does not belong to the drawn structure: mean error {fit:.2f} ppm, {frac:.0%} of "
                                  "C-bound protons > 0.5 ppm off, while the 13C twin fits ({c13:.2f} ppm)")
    drop(s3, "h1_screen_no_twin", "1H list does not fit the drawn structure: mean error {fit:.2f} ppm, {frac:.0%} of C-bound "
                                  "protons > 0.5 ppm off (no 13C twin)")

    F = pd.read_csv(a.flags)
    X = F[F.check == "shared_list_cross"][["doi", "cansmi", "shifts", "integrals"]].drop_duplicates()
    X = X.merge(L[["doi", "cansmi", "shifts", "fit", "frac_off", "c13fit"]], on=["doi", "cansmi", "shifts"], how="inner")
    n_all_fit = n_some = n_none = 0
    for (sh, it), grp in X.groupby(["shifts", "integrals"]):
        if grp.cansmi.nunique() < 2:
            continue
        ok = grp.fit <= 0.20
        n_all_fit += int(ok.all())
        n_some += int(ok.any() and not ok.all())
        n_none += int(not ok.any())
        best = grp.fit.min()
        drop(grp[~ok], "h1_screen_shared_cross",
             "same list (shifts and integrals) under a different structure in another paper; best structure fits at "
             f"{best:.2f} ppm, this one {{fit:.2f}} ppm")

    left = pd.read_csv(a.leftovers)[["doi", "cansmi"]].drop_duplicates().merge(L, on=["doi", "cansmi"])
    keep5 = left[left.fit <= 0.20]
    drop(left[left.fit > 0.20], "h1_screen_c13_leftover",
         "the 13C patch list edited this paper's record of the drawn structure but the edit could not be carried to 1H; "
         "the 1H list does not fit the drawing either ({fit:.2f} ppm)")

    led = pd.DataFrame(rows).drop_duplicates(subset=["doi", "cansmi", "match_shifts"])
    led.insert(0, "step", "3")
    led.to_csv(a.out / "patches_model_screen.csv", index=False)
    rep = [f"live records screened: {len(L):,} (with a 13C twin {int(L.c13fit.notna().sum()):,})",
           f"S1 both spectra disagree: {len(s1):,}", f"S2 1H list only (13C twin fine): {len(s2):,}",
           f"S3 1H only, no 13C twin: {len(s3):,}",
           f"S4 cross-paper shared lists: every structure fits {n_all_fit}, some fit {n_some}, none fits {n_none}",
           f"S5 step-1 leftovers: {len(left):,} records, drawn structure fits (kept) {len(keep5):,}",
           f"drop rows (unique records): {len(led):,} ({len(led) / len(L) * 100:.2f} % of live records)",
           *[f"  {p}: {n:,}" for p, n in led.provenance.value_counts().items()]]
    (a.out / "screen_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
