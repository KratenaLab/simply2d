"""Per-class read-out of what curation changes in the predictions (SI S5.5): the records that curation repaired, in the
test fold of the curation-ablation stores, predicted by the curated and the as-mined model of the ablation pair
(same network and recipe, only the training corpus differs) and scored on the corrected structure and list.

Records: the as-mined 13C records followed through stage 1 and the patch list of the training corpus (the version the
models saw; curation/stats/outcomes.py load / build / classify); a record is repaired when its final structure or its
list differs from the as-mined one. Records whose list carries a line read off a plotted spectrum or a reconstructed
line are left out (they never enter an evaluation). Test fold: the corrected structure's connectivity key lies in the
test fold of the 90/5/5 split of simply2d/build_store.py (fold_of_key(key, 90, benchmark keys)); the as-mined store
and the curated store use the same rule, so neither model trained on any record of that connectivity.
Class: the provenance labels of the patch-list rows that reach the record (key doi + as-mined cansmi; a pinned row
only on the record whose as-mined list it matches), grouped below; a record with several labels takes the first
group in GROUPS order; a record whose structure change is the nitrile / isocyanide swap (outcomes.kind) is grouped
by that change and its direction, whichever row made it. Groups with fewer than --min records in the test fold are pooled as "other".
Score: benchmarks/score.py, assignment-free MAE of the corrected list on the corrected structure (score_c13, every
line a point); paired difference as-mined - curated over the records both models score, 2,000 bootstrap resamples,
seed 0, records in order of their as-mined row; "curated better" = share of records with a lower curated MAE.
Motif: for the nitrile / isocyanide and thiocyanate / isothiocyanate groups, the carbon of the corrected group type in
the corrected structure (one value per carbon environment): median prediction of each model and the share inside the
group's shift window (MOTIFS), with the share of records whose printed list has a line in that window.
Predictions: simply2d/predict.py functions, one store per solvent class (each record keeps its own solvent).

  python curation_classes.py <as-mined.csv> <data/nmrexp-c folder> <benchmark_keys.txt> <curated.pt> <as-mined.pt>
                             <out folder> [--min 15] [--device cuda] [--batch 32] [--procs 6]
  -> <out>/records.csv (class, fold, both MAEs per record), <out>/motif_envs.csv, <out>/curation_classes.md;
     stores and predictions are cached under <out> (a rerun reuses them)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "simply2d"))
sys.path.insert(0, str(ROOT / "curation"))
sys.path.insert(0, str(ROOT / "curation" / "stats"))
import apply_patches as AP  # noqa: E402
import build_store as BS  # noqa: E402
import outcomes as O  # noqa: E402
from score import paired, score_c13  # noqa: E402
from solvents import normalize  # noqa: E402

NI = ("nitrile_isocyanide_fit", "nitrile_isocyanide_si_name", "nitrile_isocyanide_si_read", "isocyanide_drawn_as_nitrile")
READ = ("si_read", "si_reread", "si_audit", "si_read_student", "verification_read", "expert_decision", "from_paper",
        "list_truncated", "typo_corrected", "si_list_parsing")
# (group, rule on a patch row: provenance, action, reason); first match in this order names the record's group
GROUPS = [
    ("nitrile / isocyanide", lambda p, a, r: p in NI),
    ("thiocyanate / isothiocyanate", lambda p, a, r: p.startswith("attachment_swap") and r[:3] in ("ncs", "scn")),
    ("other attachment swaps (NCO, nitrite)", lambda p, a, r: p.startswith("attachment_swap")),
    ("abbreviation swap", lambda p, a, r: p == "abbreviation_swap"),
    ("silyl misread (TBS / TES)", lambda p, a, r: p in ("tbs_minus_sign", "tes_drawn_as_tbs", "tes_minus_sign_undone")),
    ("MIDA cage", lambda p, a, r: p.startswith("mida")),
    ("decimal split / lost leading digit", lambda p, a, r: p in ("decimal_split", "lost_leading_digit")),
    ("bled locant", lambda p, a, r: p == "bled_locant"),
    ("enol form", lambda p, a, r: p.startswith("enol")),
    ("aldehyde / acid", lambda p, a, r: p == "aldehyde_acid_swap"),
    ("ring closure", lambda p, a, r: p == "ring_closure_misread"),
    ("SI read: structure corrected", lambda p, a, r: p in READ and a == "structure_correction"),
    ("SI read: list repaired", lambda p, a, r: p in READ),
    ("impossible / solvent lines removed", lambda p, a, r: p in ("impossible_lines_removed", "replicate_impossible_line_removed",
                                                                 "solvent_line_printed", "solvent")),
]
NOT_EVALUATED = ("plotted_spectrum_read", "reconstructed")
ISO_TO_CN, CN_TO_ISO = "nitrile mined as isocyanide", "isocyanide mined as nitrile"
# motif carbon of a group in the corrected structure, and its shift window (ppm)
MOTIFS = {
    ISO_TO_CN: [("nitrile C", "[CX2;!$([C-])]#[NX1]", (105, 125))],
    CN_TO_ISO: [("isocyanide C", "[C-]#[N+]", (150, 175))],
    "thiocyanate / isothiocyanate": [("thiocyanate C", "[CX2](#[NX1])[SX2]", (105, 118)),
                                     ("isothiocyanate C", "[CX2](=[NX2])=[SX1]", (125, 150))],
}


def say(t0, s):
    print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)


def attribute(kept, rp):
    """provenance rows reaching each as-mined row: {_row: [(provenance, action, reason)]}"""
    key = (kept["doi"].astype(str) + "||" + kept["cansmi"].astype(str)).to_numpy()
    idx = {}
    for i, k in enumerate(key):
        idx.setdefault(k, []).append(i)
    sh0 = [AP.parse(s) for s in kept["shifts"]]
    rows = kept["_row"].to_numpy()
    out = {}
    for r in rp.itertuples(index=False):
        c = idx.get(f"{r.doi}||{r.cansmi}", [])
        pin = str(r.match_shifts)
        if len(c) > 1 and pin not in ("", "nan"):
            tol = 0.051 if r.action in ("remove_peak", "add_peak", "repair_peaks") else 1.0
            c = [j for j in c if AP.list_gap(AP.parse(pin), sh0[j]) <= tol]
            if not c and r.action in ("remove_peak", "add_peak", "repair_peaks"):
                c = idx[f"{r.doi}||{r.cansmi}"]      # apply_patches falls back to every record of the key
        for j in c:
            out.setdefault(int(rows[j]), []).append((str(r.provenance), str(r.action), str(r.reason)))
    return out


def group_of(labels):
    for name, rule in GROUPS:
        if any(rule(*x) for x in labels):
            return name
    return "other"


def fold_of(args):
    smi, hold = args
    r = BS._rdkit(smi)
    return -1 if r is None else BS.fold_of_key(r[4], 90, hold)


def predict_all(models, recs, out, device, batch, procs, t0):
    """{model: {(smiles, solvent class): {atom: ppm}}}; one cached store and prediction file per solvent class"""
    import torch
    torch.set_num_threads(4)
    import predict as PR
    res = {m: {} for m in models}
    groups = list(recs.groupby("solv"))
    for k, (solv, g) in enumerate(groups):
        smiles = sorted(set(g.cansmi))
        tag = solv.replace("/", "_")
        store = None
        for m, ck in models.items():
            f = out / "predictions" / f"{m}__{tag}.json"
            if not f.exists():
                if store is None:
                    raw = solv if solv not in ("unknown", "other") else g.solvent.iloc[0]   # normalises to this class
                    assert normalize(raw) == solv
                    store = PR.build_store(smiles, {s: raw for s in smiles}, out / "stores" / tag, procs=procs)
                P = PR.predict(Path(ck), store, device, batch)
                f.parent.mkdir(parents=True, exist_ok=True)
                json.dump({s: [round(float(x), 4) for x in v["c13"]] for s, v in P.items()}, open(f, "w"))
            for s, v in json.load(open(f)).items():
                res[m][(s, solv)] = dict(enumerate(v))
        say(t0, f"predicted solvent class {k + 1}/{len(groups)} ({solv}, {len(smiles):,} molecules)")
    return res


def motif_rows(recs, pred):
    rows = []
    for name, pats in MOTIFS.items():
        for r in recs[recs.group == name].itertuples():
            m = Chem.MolFromSmiles(r.cansmi)
            lines = [float(x) for x in r.shifts.split(";")]
            rank = np.asarray(Chem.CanonicalRankAtoms(m, breakTies=False))
            for lab, sma, (lo, hi) in pats:
                hits = sorted({a[0] for a in m.GetSubstructMatches(Chem.MolFromSmarts(sma))})
                envs = {}
                for a in hits:
                    envs.setdefault(int(rank[a]), []).append(a)
                for atoms in envs.values():
                    row = dict(row=r.row, group=name, motif=lab, smiles=r.cansmi,
                               lo=lo, hi=hi, line_in_window=any(lo <= x <= hi for x in lines))
                    for k, P in pred.items():
                        p = P.get((r.cansmi, r.solv))
                        row[k] = float(np.mean([p[a] for a in atoms])) if p else np.nan
                    rows.append(row)
    return pd.DataFrame(rows)


def main(argv):
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    pos = [x for i, x in enumerate(argv) if not x.startswith("--") and (i == 0 or not argv[i - 1].startswith("--"))]
    src, data, hold_f, ck_cur, ck_am, out = pos[:6]
    data, out = Path(data), Path(out)
    n_min, device, batch, procs = int(opt("--min", 15)), opt("--device", "cuda"), int(opt("--batch", 32)), int(opt("--procs", 6))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec_f = out / "records_all.csv"
    if rec_f.exists():
        R = pd.read_csv(rec_f, keep_default_na=False)
        say(t0, f"repaired records (cached): {len(R):,}")
    else:
        am, kept, _ = O.load(src, data / "stage1_excluded_13c.csv")
        say(t0, f"as-mined records {len(am):,}; after stage 1 {len(kept):,}")
        fin, _ = O.build(kept, data / "patch_list_13c.csv", data / "additions_13c.csv", "training")
        cls, _ = O.classify(am, fin)
        rep = cls[cls.isin(O.ORDER[:3])]
        say(t0, f"training corpus {len(fin):,} records; repaired {len(rep):,}")
        rp = pd.read_csv(data / "patch_list_13c.csv", dtype=str, keep_default_na=False)
        rp = rp[rp.stage.isin(O.STAGES["training"])]
        lab = attribute(kept, rp)
        R = pd.DataFrame({"row": rep.index, "outcome": rep.to_numpy()})
        R["asmined_cansmi"] = am.cansmi.to_numpy()[R.row]
        R["cansmi"] = fin.loc[R.row, "cansmi"].to_numpy()
        R["shifts"] = fin.loc[R.row, "shifts"].to_numpy()
        R["solvent"] = am.solvent.fillna("").astype(str).to_numpy()[R.row]
        R["solv"] = [normalize(s) for s in R.solvent]
        L = [lab.get(int(r), []) for r in R.row]
        R["provenance"] = [";".join(sorted({x[0] for x in l})) for l in L]
        R["group"] = [group_of(l) for l in L]
        R["evaluable"] = [not any(x[0] in NOT_EVALUATED for x in l) for l in L]
        hold = frozenset(Path(hold_f).read_text(encoding="ascii").split())
        with Pool(procs) as pool:
            R["fold"] = pool.map(fold_of, [(s, hold) for s in R.cansmi], chunksize=500)
            R["asmined_fold"] = pool.map(fold_of, [(s, hold) for s in R.asmined_cansmi], chunksize=500)
        R.to_csv(rec_f, index=False)
        say(t0, f"folds: test {int((R.fold == 2).sum()):,}, val {int((R.fold == 1).sum()):,}, train {int((R.fold == 0).sum()):,}")
    T = R[(R.fold == 2) & R.evaluable].copy()
    say(t0, f"test-fold repaired records: {int((R.fold == 2).sum()):,}; evaluable {len(T):,}")
    pred = predict_all({"curated": ck_cur, "asmined": ck_am}, T, out, device, batch, procs, t0)
    for k, P in pred.items():
        T[k] = [score_c13(s, [(float(x), float(x)) for x in sh.split(";")], P[(s, v)]) if (s, v) in P else None
                for s, sh, v in zip(T.cansmi, T.shifts, T.solv)]
    T["curated"] = pd.to_numeric(T.curated); T["asmined"] = pd.to_numeric(T.asmined)
    # a nitrile / isocyanide swap is grouped by the structure change itself, whichever row made it, and split by direction
    swap = [a != b and O.kind(a, b) == "nitrile/isocyanide swap" for a, b in zip(T.asmined_cansmi, T.cansmi)]
    T.loc[swap, "group"] = [ISO_TO_CN if "[C-]#[N+]" in a else CN_TO_ISO
                            for a in T.loc[swap, "asmined_cansmi"]]
    T.loc[[not s and g == "nitrile / isocyanide" for s, g in zip(swap, T.group)], "group"] = "other"
    size = T.group.value_counts()
    T["class"] = [g if size[g] >= n_min else "other" for g in T.group]
    T.to_csv(out / "records.csv", index=False)

    md = ["# Curation per class: repaired test-fold records, curated vs as-mined model", "",
          f"repaired records (training corpus): {len(R):,}; test fold {int((R.fold == 2).sum()):,}; evaluable {len(T):,} "
          f"(dropped: plotted or reconstructed lines {int(((R.fold == 2) & ~R.evaluable).sum())}); scored by both models "
          f"{int((T.curated.notna() & T.asmined.notna()).sum()):,}", "",
          "| class | records | as-mined MAE | curated MAE | Δ as-mined − curated [95 % CI] | curated better |",
          "|---|---:|---:|---:|---:|---:|"]
    order = [g for g in size.index if size[g] >= n_min and g != "other"] + ["other"]
    for name, g in [("all repaired", T)] + [(c, T[T["class"] == c]) for c in order]:
        if not len(g):
            continue
        p = paired(g.asmined.set_axis(g.row), g.curated.set_axis(g.row))
        md.append(f"| {name} | {p['n']:,} | {p['a']:.3f} | {p['b']:.3f} | {p['delta']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]"
                  f"{'*' if p['lo'] > 0 or p['hi'] < 0 else ''} | {p['worse']:.0%} |")
    oth = T[T["class"] == "other"].group.value_counts()
    md += ["", "other = " + ", ".join(f"{k} {v}" for k, v in oth.items()), ""]
    M = motif_rows(T, pred)
    if len(M):
        M.to_csv(out / "motif_envs.csv", index=False)
        md += ["## Motif carbon of the repaired group (corrected structure, one value per environment)", "",
               "| motif | window / ppm | environments | printed line in window | as-mined median / ppm | in window | "
               "curated median / ppm | in window |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (grp, mot), g in M.groupby(["group", "motif"], sort=False):
            g = g.dropna(subset=["curated", "asmined"])
            lo, hi = g.lo.iloc[0], g.hi.iloc[0]
            w = lambda c: ((g[c] >= lo) & (g[c] <= hi)).mean()
            md.append(f"| {mot} | {lo}–{hi} | {len(g)} | {g.line_in_window.mean():.0%} | {g.asmined.median():.1f} | "
                      f"{w('asmined'):.0%} | {g.curated.median():.1f} | {w('curated'):.0%} |")
    (out / "curation_classes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
