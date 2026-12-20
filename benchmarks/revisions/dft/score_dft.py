"""Score the DFT results of dft_pipeline.py on the Figure 6 cases, with the same pairing as cases_assigned.py.

Per structure (and per relative stereoisomer computed for it):
  shifts      Boltzmann average over conformers (NMR single-point energies, 298.15 K) of TMS-referenced shieldings;
              topologically equivalent carbons carry their mean (as for Simply2D)
  per-carbon  the P list with the authors' assignment on P; carried onto R by rank of the R list (panel F by locant)
              - the pairing of cases_assigned.py. Panels without an assignment for R (D, H): assignment-free for both
  free        assignment-free MAE (common.fit, Hungarian), secondary
  DP4+        13C DP4+ (unscaled sp2/sp3 + scaled) with the DP4plus-App parameters of this level (dp4plus_params.json),
              on the per-carbon pairing; P against R (and against all candidates in panel F)
Each constitution is represented by its best-fitting computed stereoisomer (lowest per-carbon MAE), so a published
structure with open stereocentres is given every benefit of the doubt.

  python score_dft.py  -> dft_results.md, dft_results.csv
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                          # benchmarks/revisions (common.py)
from common import classes, fit, lines_of  # noqa: E402

DATA = Path(os.environ.get("SIMPLY2D_DATA", "data")) / "revisions"
RUNS = Path(os.environ.get("DFT_WORK", "runs"))
OUT = RUNS.parent                                              # jobs.csv, timings.csv and the results
KT = 0.0019872041 * 298.15  # kcal/mol
HARTREE_KCAL = 627.509
PAR = json.load(open(HERE / "dp4plus_params.json"))


def tms(solvent):
    meta = RUNS / f"TMS_{solvent}" / "nmr.out"
    txt = meta.read_text(errors="ignore").split("CHEMICAL SHIELDING SUMMARY")[-1]
    import re
    return float(np.mean([float(s) for _, s in re.findall(r"^\s+(\d+)\s+C\s+(-?\d+\.\d+)", txt, re.M)]))


def shifts(tag, smiles, solvent):
    """per heavy atom (case-SMILES order) Boltzmann-averaged 13C shift, NaN for non-carbons; None if not finished"""
    f = RUNS / tag / "meta.json"
    if not f.exists():
        return None
    meta = json.load(open(f))
    confs = meta.get("confs") or []
    if not confs:
        return None
    e = np.array([c["e_nmr"] for c in confs]) * HARTREE_KCAL
    w = np.exp(-(e - e.min()) / KT); w /= w.sum()
    m = Chem.MolFromSmiles(smiles)
    sig = np.full(m.GetNumAtoms(), np.nan)
    for a in m.GetAtoms():
        if a.GetSymbol() == "C":
            sig[a.GetIdx()] = sum(wi * c["sigma"][str(a.GetIdx())] for wi, c in zip(w, confs))
    d = tms(solvent) - sig
    for g in classes(m).values():          # equivalent carbons: their mean
        d[g] = np.mean(d[g])
    return d


def pairs(C, A, L, p):
    """[(value of the P list, atom on P, atom on R or None)] - the pairing of cases_assigned.panel_rows"""
    ap = A[(A.panel == p) & (A.role == "P")].copy(); ap["v"] = ap.value.astype(float)
    ar = A[(A.panel == p) & (A.role == "R")].copy(); ar["v"] = ar.value.astype(float)
    out = []
    if p == "F":
        m = L[(L.locant != "") & (L.value_1990 != "")]
        for r in m.itertuples():
            a = ap[(ap.v == float(r.value_1990)) & (ap.locant == r.label_1990)]
            b = ar[ar.locant == f"C-{r.locant}"]
            out.append((float(r.value_1990), int(a.atom.iloc[0]), int(b.atom.iloc[0])))
        return out
    a = ap.sort_values("v", ascending=False, kind="stable")
    b = ar.sort_values("v", ascending=False, kind="stable") if len(ar) else None
    for k, r in enumerate(a.itertuples()):
        out.append((r.v, int(r.atom), int(b.iloc[k].atom) if b is not None and k < len(b) else None))
    return out


def tprob(err, par):
    return 1 - stats.t(par["n"]).cdf(np.abs((err - par["m"]) / par["s"]))


def dp4_abs(smiles, exp, calc, atoms):
    """absolute DP4+ terms (unscaled, scaled) of one candidate; exp/calc paired arrays, atoms their carbons"""
    m = Chem.MolFromSmiles(smiles)
    sp2 = np.array([m.GetAtomWithIdx(a).GetHybridization() != Chem.HybridizationType.SP3 for a in atoms])
    err_u = calc - exp
    pu = np.where(sp2, tprob(err_u, PAR["Csp2"]), tprob(err_u, PAR["Csp3"]))
    slope, icpt = np.polyfit(exp, calc, 1)
    err_s = (calc - icpt) / slope - exp
    ps = tprob(err_s, PAR["Csca"])
    return float(np.prod(pu)), float(np.prod(ps))


def main():
    C = pd.read_csv(DATA / "cases.csv", dtype=str, keep_default_na=False)
    A = pd.read_csv(DATA / "case_assignments.csv", dtype=str, keep_default_na=False)
    L = pd.read_csv(DATA / "serratenediol_locants.csv", dtype=str, keep_default_na=False)
    J = pd.read_csv(OUT / "jobs.csv", dtype=str, keep_default_na=False)
    T = pd.read_csv(OUT / "timings.csv")
    # cores of every timed step, from the input echoed in its ORCA output (the .inp files are rewritten on restart;
    # 12 cores before the restart of 2026-12-17, 10 after)
    def cores(r):
        d = RUNS / r.tag if r.dir == r.tag else (RUNS / r.dir if r.tag == "TMS" else RUNS / r.tag / r.dir)
        f = d / f"{r.step}.out"
        m = re.search(r"nprocs\s+(\d+)", f.read_text(errors="ignore")[:200000]) if f.exists() else None
        return int(m.group(1)) if m else np.nan
    T["cores"] = T.apply(cores, axis=1)

    # exact run time from the output itself (the runner polls once a minute, so its own timing is rounded up)
    def runtime(r):
        d = RUNS / r.tag if r.dir == r.tag else (RUNS / r.dir if r.tag == "TMS" else RUNS / r.tag / r.dir)
        if r.step == "confsearch":
            f = d / "confsearch.out"
            m = re.search(r"wall ([\d.]+) s", f.read_text()) if f.exists() else None
            return float(m.group(1)) if m else r.seconds
        f = d / f"{r.step}.out"
        if not f.exists():
            return r.seconds
        m = re.search(r"TOTAL RUN TIME: (\d+) days (\d+) hours (\d+) minutes (\d+) seconds (\d+) msec",
                      f.read_text(errors="ignore")[-3000:])
        if not m:
            return r.seconds
        dd, hh, mm, ss, ms = map(int, m.groups())
        return dd * 86400 + hh * 3600 + mm * 60 + ss + ms / 1000
    T["seconds"] = T.apply(runtime, axis=1)
    T["core_seconds"] = T.seconds * T.cores
    T.to_csv(OUT / "timings_cores.csv", index=False)
    rows = []
    for p in "ABCDEFGH":
        g = C[C.panel == p]
        if not len(g):
            continue
        P = g[g.role == "P"].iloc[0]
        lst = lines_of(P.c13)
        pr = pairs(C, A, L, p)
        has_r_assign = all(x[2] is not None for x in pr)
        for r in g.itertuples():
            iso_rows = []
            for j in J[(J.panel == p) & (J.case_smiles == r.smiles)].itertuples():
                d = shifts(j.tag, r.smiles, P.solvent)
                if d is None:
                    continue
                free = fit(r.smiles, lst, d)[0]
                if r.role == "P":
                    exp = np.array([v for v, _, _ in pr]); atoms = [a for _, a, _ in pr]
                elif r.role == "R" and has_r_assign:
                    exp = np.array([v for v, _, b in pr]); atoms = [b for _, _, b in pr]
                else:   # no assignment: the assignment-free (Hungarian) pairing
                    _, pairing = fit(r.smiles, lst, d)
                    exp = np.array([lst[i] for i, _, _ in pairing]); atoms = [a for _, a, _ in pairing]
                calc = np.array([d[a] for a in atoms])
                mae = float(np.mean(np.abs(calc - exp)))
                pu, ps = dp4_abs(r.smiles, exp, calc, atoms)
                # only the steps of the uniform protocol (GOAT, the opt_dirs, the nmr_dirs of meta.json): steps
                # computed under the earlier, larger caps are not counted
                m = json.load(open(RUNS / j.tag / "meta.json"))
                used = T[(T.tag == j.tag) & (T.ok.astype(str) == "True") & ((T.step == "goat") |
                                             ((T.step == "opt") & T.dir.isin(m.get("opt_dirs", T.dir))) |
                                             ((T.step == "nmr") & T.dir.isin(m.get("nmr_dirs", T.dir))))]
                secs = float(used.seconds.sum())
                csecs = float(used.core_seconds.sum())
                iso_rows.append(dict(panel=p, role=r.role, name=r.name, tag=j.tag, isomer=j.isomer_smiles,
                                     per_carbon=mae, assignment_free=free, max_err=float(np.max(np.abs(calc - exp))),
                                     dp4_unscaled_abs=pu, dp4_scaled_abs=ps, cpu_seconds=secs, core_seconds=csecs,
                                     pairing="authors" if (r.role == "P" or has_r_assign) and r.role != "A" else "free"))
            n_jobs = len(J[(J.panel == p) & (J.case_smiles == r.smiles)])
            for x in iso_rows:
                x["isomers_done"] = f"{len(iso_rows)}/{n_jobs}"
            rows += iso_rows
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "dft_results.csv", index=False)
    if R.empty:
        print("no finished structures yet"); return
    # best isomer per constitution, then DP4+ over the candidates of a panel
    best = R.sort_values("per_carbon").groupby(["panel", "role", "name"], as_index=False).first()
    md = ["# DFT (DP4+ level) on the Figure 6 cases", "",
          "Per-carbon MAE of the published list (ppm), best computed stereoisomer per structure. DP4+: probability "
          "of the proposed structure against the published one (full / scaled only).", "",
          "| panel | published | proposed | per-carbon MAE published / proposed | max error | assignment-free | "
          "DP4+ proposed (full / scaled) | isomers done P / R | CPU time |", "|---|---|---|---|---|---|---|---|---|"]
    for p in "ABCDEFGH":
        b = best[best.panel == p]
        if not {"P", "R"} <= set(b.role):
            md.append(f"| {p} | | | pending | | | | | |"); continue
        bp, br = b[b.role == "P"].iloc[0], b[b.role == "R"].iloc[0]
        full = np.array([bp.dp4_unscaled_abs * bp.dp4_scaled_abs, br.dp4_unscaled_abs * br.dp4_scaled_abs])
        sca = np.array([bp.dp4_scaled_abs, br.dp4_scaled_abs])
        pf = full[1] / full.sum() if full.sum() > 0 else np.nan
        ps = sca[1] / sca.sum() if sca.sum() > 0 else np.nan
        hours = R[R.panel == p].core_seconds.sum() / 3600
        md.append(f"| {p} | {bp['name']} | {br['name']} | {bp.per_carbon:.2f} / {br.per_carbon:.2f}"
                  f"{' (R assignment-free)' if br.pairing == 'free' else ''} | {bp.max_err:.1f} / {br.max_err:.1f} | "
                  f"{bp.assignment_free:.2f} / {br.assignment_free:.2f} | {100 * pf:.1f}% / {100 * ps:.1f}% | "
                  f"{bp.isomers_done} / {br.isomers_done} | {hours:.0f} core-h |")
    wall = T[T.tag != "TMS"].seconds.sum() / 3600
    coreh = T[T.tag != "TMS"].core_seconds.sum() / 3600
    md += ["", f"Total so far: {coreh:.0f} core-hours ({wall:.1f} h wall time on 10-12 cores).", "",
           "## All computed stereoisomers", "", R.drop(columns=["dp4_unscaled_abs", "dp4_scaled_abs"]).round(3)
           .to_string(index=False)]
    (OUT / "dft_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print("\n".join(md[:16]))


if __name__ == "__main__":
    main()
