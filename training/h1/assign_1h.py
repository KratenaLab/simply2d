"""1H assignment: transport every candidate record's integral-weighted peaks onto the predicted proton environments
(SI S7.1). No gate here: every environment of every candidate record gets its label and its gate metrics, so the gate
(gate_labels.py) and the sweep below are free to re-run.

Why this is not the 13C Hungarian
---------------------------------
A 13C peak list is a permutation of the carbon environments, so the matching is a bijection. A 1H peak list is not: a
multiplet "m, 4H" covers several environments, and a diastereotopic CH2 is often reported as two peaks. What is
conserved is protons, and every peak carries its integral, so both sides carry a known mass. The 1H problem is a
transport problem: move h_e protons from each environment onto the peaks, respecting every integral. For a cost convex
in |shift difference| on a line the optimal plan is the monotone one (sort both sides, match cumulative masses), so it
is unique and needs no search; it handles several environments in one multiplet and one environment split over two
peaks. An environment's label is the proton-weighted mean of the shifts it received, which is the 1H target (the mean
shift of an atom's protons).

Candidate records: every peak has an integral, every shift lies in [-25, 25] ppm, and the integrals account for all
protons or fall short by no more than the exchangeable ones. A shortfall must be explained by a UNIQUE subset of the
exchangeable environments (an unreported OH / NH); those environments are left out of that record, otherwise the record
is refused.

Metrics per environment (written for all, gated later)
  label        proton-weighted mean of the shifts it received
  dev          |pred - label|, the assigner's residual
  pair_margin  cost increase per proton from swapping this environment with its neighbour in the sorted order
  span         max - min of the shifts it drew from (0 = one peak)
  share        largest fraction of its protons taken from one peak
  width        widest reported range among the peaks it drew from

Inputs : --records  1H records (doi, cansmi, solvent, shifts, widths, integrals, n_missing_int, sum_integral,
                    n_h_total, n_h_exch, freq_mhz)
         --preds    predictions (cansmi, rank, pred_ppm, n_h, exch), one row per H-bearing environment
Outputs: --out      assignments CSV (one row per environment per record) + <out>_meta.csv (record metadata)
The sweep (also --sweep-only) prints the shape of the transport and the reference-gate statistics quoted in S7.1.

usage: python assign_1h.py --records recs.csv --preds preds.csv --out assignments.csv [--procs 4]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RECS = PREDS = OUT = None          # set by main() / run()
SHIFT_LO, SHIFT_HI = -25.0, 25.0
EPS = 1e-6
BIG_MARGIN = 99.0  # what a single-environment record gets: no ambiguity
MAX_EXCH_ENVS = 12  # subset search width; above this, refuse rather than guess


def resolve_deficit(mass, exch, total_integral):
    """Decide which environments the peak list left out.

    A peak list that is short of the structure's proton count is the normal
    case, not damage: an O-H or N-H that was not observed is simply omitted
    ("46 of 48 protons reported"), and the measured 5th percentile of the
    shortfall is exactly one proton.  Discarding those records would also
    discard alcohols, amines, amides and acids as a CLASS, while their
    carbon-bound protons are perfectly good labels.

    So: find a subset of the EXCHANGEABLE environments whose proton counts
    sum exactly to the shortfall, and drop it.  The subset must be UNIQUE --
    if a molecule has both an O-H and an N-H and is short by one proton,
    there is no way to know which went unreported, and guessing would
    mis-transport every environment after it.  Refusing there keeps the
    candidate rule model-independent: nothing about which subset is chosen
    consults the model.

    Returns a boolean keep-mask over environments, or None to refuse.
    """
    mass = np.asarray(mass, dtype=np.float64)
    exch = np.asarray(exch, dtype=bool)
    deficit = float(mass.sum() - total_integral)
    keep = np.ones(len(mass), dtype=bool)
    if abs(deficit) <= 1e-3:
        return keep
    if deficit < 0:
        return None  # more protons reported than the structure has
    idx = np.flatnonzero(exch)
    if len(idx) == 0 or len(idx) > MAX_EXCH_ENVS:
        return None
    found = None
    for bits in range(1, 1 << len(idx)):
        sel = [idx[b] for b in range(len(idx)) if bits >> b & 1]
        if abs(mass[sel].sum() - deficit) <= 1e-3:
            if found is not None:
                return None  # ambiguous: two different subsets both fit
            found = sel
    if found is None:
        return None
    keep[found] = False
    return keep


def _overlap(P, a, b):
    """Peaks intersecting the proton interval [a, b). P = peak mass edges."""
    m = len(P) - 1
    lo = max(int(np.searchsorted(P, a, side="right")) - 1, 0)
    hi = min(int(np.searchsorted(P, b, side="left")), m)
    if hi <= lo:
        hi = min(lo + 1, m)
    idx = np.arange(lo, hi)
    ov = np.minimum(b, P[idx + 1]) - np.maximum(a, P[idx])
    keep = ov > EPS
    return idx[keep], ov[keep]


def assign_record(pred, mass, shift, integ, width):
    """Monotone transport of protons from environments onto peaks.

    pred/mass are the environments (any order); shift/integ/width the peaks.
    Returns (order, label, dev, pair_margin, span, share, n_src, w_used) with
    every array in the ORIGINAL environment order, or None if the masses do
    not balance.
    """
    pred = np.asarray(pred, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    shift = np.asarray(shift, dtype=np.float64)
    integ = np.asarray(integ, dtype=np.float64)
    width = np.asarray(width, dtype=np.float64)
    if abs(mass.sum() - integ.sum()) > 1e-3:
        return None

    eo = np.argsort(pred, kind="stable")
    po = np.argsort(shift, kind="stable")
    p_s, m_s = pred[eo], mass[eo]
    s_s, n_s, w_s = shift[po], integ[po], width[po]

    E = np.concatenate([[0.0], np.cumsum(m_s)])
    P = np.concatenate([[0.0], np.cumsum(n_s)])
    P[-1] = E[-1]  # absorb float drift into the last edge

    k = len(p_s)
    label = np.zeros(k)
    span = np.zeros(k)
    share = np.zeros(k)
    n_src = np.zeros(k, dtype=np.int32)
    w_used = np.zeros(k)
    base = np.zeros(k)  # per-environment transport cost, ppm*protons
    for i in range(k):
        idx, ov = _overlap(P, E[i], E[i + 1])
        if len(idx) == 0:
            return None
        ss = s_s[idx]
        label[i] = float((ov * ss).sum() / ov.sum())
        span[i] = float(ss.max() - ss.min())
        share[i] = float(ov.max() / m_s[i])
        n_src[i] = len(idx)
        w_used[i] = float(w_s[idx].max())
        base[i] = float((ov * np.abs(p_s[i] - ss)).sum())

    def window_cost(a, b, p):
        idx, ov = _overlap(P, a, b)
        return float((ov * np.abs(p - s_s[idx])).sum())

    pm = np.full(k, BIG_MARGIN)
    for i in range(k - 1):
        a, b = E[i], E[i + 2]
        cut = a + m_s[i + 1]
        swapped = window_cost(a, cut, p_s[i + 1]) + window_cost(cut, b, p_s[i])
        delta = (swapped - (base[i] + base[i + 1])) / (m_s[i] + m_s[i + 1])
        delta = max(delta, 0.0)
        pm[i] = min(pm[i], delta)
        pm[i + 1] = min(pm[i + 1], delta)

    dev = np.abs(p_s - label)
    inv = np.empty(k, dtype=np.int64)
    inv[eo] = np.arange(k)
    return (label[inv], dev[inv], pm[inv], span[inv], share[inv],
            n_src[inv], w_used[inv])


def _assign_block(jobs):
    """jobs: (cansmi, {rank: (pred, n_h)}, [(rec_idx, shifts, ints, widths)]).

    The three peak fields arrive as the raw semicolon-joined STRINGS from the
    records file and are parsed here, in the worker. Parsing them in the
    parent instead would materialise ~4.5M Python float lists at once -- a
    few GB of object overhead for data that is a few hundred MB as text.
    """
    rows = []
    for cansmi, preds, recs in jobs:
        ranks = sorted(preds)
        pv_all = np.array([preds[r][0] for r in ranks], dtype=np.float64)
        mv_all = np.array([preds[r][1] for r in ranks], dtype=np.float64)
        ex_all = np.array([preds[r][2] for r in ranks], dtype=bool)
        for rec_idx, s_txt, i_txt, w_txt in recs:
            try:
                shift = [float(x) for x in s_txt.split(";")]
                integ = [float(x) for x in i_txt.split(";")]
                width = [float(x) for x in w_txt.split(";")]
            except ValueError:
                continue
            if not shift or len(shift) != len(integ) \
                    or len(shift) != len(width):
                continue
            keep = resolve_deficit(mv_all, ex_all, sum(integ))
            if keep is None or not keep.any():
                continue
            sel = np.flatnonzero(keep)
            pv, mv = pv_all[sel], mv_all[sel]
            res = assign_record(pv, mv, shift, integ, width)
            if res is None:
                continue
            label, dev, pm, span, share, n_src, w_used = res
            n_drop = len(mv_all) - len(sel)
            for i, orig in enumerate(sel):
                rows.append((rec_idx, cansmi, ranks[orig], int(mv[i]),
                             round(float(pv[i]), 4), round(float(label[i]), 4),
                             round(float(dev[i]), 4), round(float(pm[i]), 4),
                             round(float(span[i]), 4),
                             round(float(share[i]), 4), int(n_src[i]),
                             round(float(w_used[i]), 4),
                             int(ex_all[orig]), n_drop, len(sel), len(shift)))
    return rows


COLUMNS = ["rec_idx", "cansmi", "rank", "n_h", "pred", "label", "dev",
           "pair_margin", "span", "share", "n_src", "width", "exch",
           "n_dropped", "n_envs", "n_peaks"]


def build(args):
    t0 = time.time()
    preds = pd.read_csv(PREDS)
    lut = {}
    for s, g in preds.groupby("cansmi", sort=False):
        lut[s] = dict(zip(g["rank"],
                          zip(g["pred_ppm"], g["n_h"], g["exch"])))
    print(f"preds: {len(lut)} mols, {len(preds)} envs "
          f"[{time.time() - t0:.0f}s]", flush=True)
    del preds

    recs = pd.read_csv(RECS, usecols=["cansmi", "shifts", "integrals",
                                      "widths", "n_missing_int",
                                      "sum_integral", "n_h_total", "n_h_exch",
                                      "solvent", "freq_mhz", "doi"])
    # Same permissive rule as the prediction step: exact balance, or a
    # shortfall small enough that exchangeable protons could explain it. The
    # EXACT and unique subset test happens per record in resolve_deficit.
    deficit = recs["n_h_total"] - recs["sum_integral"]
    recs = recs[(recs["n_missing_int"] == 0) & (deficit >= 0)
                & (deficit <= recs["n_h_exch"])]
    recs = recs[recs["cansmi"].isin(lut.keys())]
    ok = recs["shifts"].map(
        lambda s: all(SHIFT_LO <= float(x) <= SHIFT_HI for x in s.split(";")))
    recs = recs[ok].reset_index()
    print(f"candidate records: {len(recs)} [{time.time() - t0:.0f}s]",
          flush=True)

    jobs = []
    for cansmi, g in recs.groupby("cansmi", sort=False):
        items = list(zip(g["index"].astype(int), g["shifts"].astype(str),
                         g["integrals"].astype(str), g["widths"].astype(str)))
        jobs.append((cansmi, lut[cansmi], items))
    print(f"jobs: {len(jobs)} molecules [{time.time() - t0:.0f}s]", flush=True)
    del lut

    blocks = [jobs[i:i + 2000] for i in range(0, len(jobs), 2000)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    hdr = True
    n_rows = 0
    with ProcessPoolExecutor(max_workers=args.procs) as pool:
        buf = []
        for bi, rows in enumerate(pool.map(_assign_block, blocks)):
            buf.extend(rows)
            if len(buf) >= 2_000_000:
                pd.DataFrame(buf, columns=COLUMNS).to_csv(
                    OUT, mode="a", index=False, header=hdr)
                hdr = False
                n_rows += len(buf)
                buf = []
            if bi % 40 == 0:
                print(f"  ... block {bi}/{len(blocks)} rows {n_rows} "
                      f"[{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
        if buf:
            pd.DataFrame(buf, columns=COLUMNS).to_csv(
                OUT, mode="a", index=False, header=hdr)
            n_rows += len(buf)
    print(f"wrote {n_rows} env assignments -> {OUT.name} "
          f"[{time.time() - t0:.0f}s]")

    meta = recs[["index", "solvent", "freq_mhz", "doi"]].rename(
        columns={"index": "rec_idx"})
    meta.to_csv(OUT.with_name(OUT.stem + "_meta.csv"), index=False)
    print(f"record metadata -> {OUT.stem}_meta.csv ({len(meta)} records)")


def sweep(args):
    t0 = time.time()
    cols = ["cansmi", "rank", "n_h", "pred", "label", "dev", "pair_margin",
            "span", "share", "n_src", "exch", "n_dropped", "n_envs",
            "n_peaks"]
    a = pd.read_csv(OUT, usecols=cols)
    print(f"loaded {len(a)} env rows [{time.time() - t0:.0f}s]")

    print("\n--- unreported-exchangeable recovery ---")
    rec = a["n_dropped"] > 0
    print(f"  rows from records with an unreported exchangeable proton: "
          f"{rec.mean():.4f} ({int(rec.sum())} rows)")
    if rec.any():
        print(f"  dev on those rows:  median {a.loc[rec, 'dev'].median():.3f}, "
              f"p90 {a.loc[rec, 'dev'].quantile(.9):.3f}")
        print(f"  dev on exact rows:  median {a.loc[~rec, 'dev'].median():.3f}, "
              f"p90 {a.loc[~rec, 'dev'].quantile(.9):.3f}")
        print("  ^ if the recovered rows are much worse, the subset rule is "
              "guessing wrong")

    print("\n--- exchangeable vs carbon-bound environments ---")
    ex = a["exch"] == 1
    print(f"  exchangeable environments: {ex.mean():.4f} "
          f"({int(ex.sum())} rows)")
    if ex.any():
        print(f"  dev exchangeable: median {a.loc[ex, 'dev'].median():.3f}, "
              f"p90 {a.loc[ex, 'dev'].quantile(.9):.3f}")
        print(f"  dev C-bound:      median {a.loc[~ex, 'dev'].median():.3f}, "
              f"p90 {a.loc[~ex, 'dev'].quantile(.9):.3f}")

    print("\n--- shape of the transport ---")
    print(f"  environments taking all protons from ONE peak: "
          f"{(a['n_src'] == 1).mean():.4f}")
    print(f"  environments split across >=2 peaks: {(a['n_src'] >= 2).mean():.4f}"
          f"   (span median {a.loc[a['n_src'] >= 2, 'span'].median():.3f}, "
          f"p90 {a.loc[a['n_src'] >= 2, 'span'].quantile(.9):.3f} ppm)")
    print(f"  dev: median {a['dev'].median():.3f}, mean {a['dev'].mean():.3f}, "
          f"p90 {a['dev'].quantile(.9):.3f}, p99 {a['dev'].quantile(.99):.3f}")
    print(f"  pair_margin: median {a['pair_margin'].median():.3f}, "
          f"p10 {a['pair_margin'].quantile(.1):.3f}")

    print("\n--- per-ENVIRONMENT gates (dev + pair swap margin) ---")
    for dev_gate in (0.15, 0.25, 0.35, 0.50):
        line = []
        for pm_gate in (0.0, 0.05, 0.10):
            keep = a[(a["dev"] <= dev_gate) & (a["pair_margin"] >= pm_gate)]
            line.append(f"pm{pm_gate:.2f}: {len(keep) / 1e6:.2f}M envs on "
                        f"{keep['cansmi'].nunique() / 1e3:.0f}k mols")
        print(f"  dev<={dev_gate:4.2f} ppm: " + " | ".join(line))

    ref = a[(a["dev"] <= args.dev) & (a["pair_margin"] >= args.margin)
            & (a["span"] <= args.span)]
    print(f"\nreference gate (dev<={args.dev}, pm>={args.margin}, "
          f"span<={args.span}): {len(ref)} env rows, "
          f"{ref['cansmi'].nunique()} molecules")
    grp = ref.groupby(["cansmi", "rank"])["label"]
    agg = grp.agg(["size", "median"])
    print(f"  unique environments: {len(agg)}")
    rep = agg["size"] >= 2
    if rep.any():
        spread = grp.agg(lambda s: s.max() - s.min())[rep]
        print(f"  replicate environments: {int(rep.sum())}, median spread "
              f"{spread.median():.3f} ppm, p99 {spread.quantile(.99):.3f}")
    d = ref["dev"]
    print(f"  assigner residual on kept: median {d.median():.3f}, "
          f"mean {d.mean():.3f}, p90 {d.quantile(.9):.3f} ppm")
    print(f"  label distribution: median {ref['label'].median():.2f}, "
          f"p1 {ref['label'].quantile(.01):.2f}, "
          f"p99 {ref['label'].quantile(.99):.2f}")


def run(records, preds, out, procs=4, dev=0.5, margin=0.10, span=0.5, sweep_only=False):
    """Assign (unless sweep_only) and print the sweep; used by the round scripts."""
    global RECS, PREDS, OUT
    RECS, PREDS, OUT = Path(records), Path(preds), Path(out)
    args = argparse.Namespace(procs=procs, dev=dev, margin=margin, span=span)
    print(f"preds {PREDS.name} -> {OUT.name}", flush=True)
    if not sweep_only:
        build(args)
    sweep(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep-only", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--dev", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--span", type=float, default=0.50)
    a = ap.parse_args()
    run(a.records, a.preds, a.out, a.procs, a.dev, a.margin, a.span, a.sweep_only)


if __name__ == "__main__":
    main()
