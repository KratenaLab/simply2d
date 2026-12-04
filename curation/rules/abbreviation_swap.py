"""Rule class "abbreviation swaps" (SI S1.4, Table S1.4): CO2Me <-> COMe, CO2Et <-> COEt, CO2iPr, CO2tBu, CO2Bn,
CO2H <-> CHO: the record's list is the sister compound's (an SI writes CO2Me with a small subscript 2 next to COMe and
the mining gave one compound the other's structure). The fix is a structure correction, never a drop: the
measurement is good, the drawing is wrong, and CO2R -> COR keeps the carbon count.

THE TEST IS MODEL-FREE (the diagnostic lines decide), all conditions or nothing:
  * the structure has NO group that can resonate above 185 ppm, yet the list has a line in the ketone's (aldehyde's)
    carbonyl window;
  * the ester's alkoxy carbon (OCH3 ~52, OCH2 ~61, OCH(CH3)2 ~68, OC(CH3)3 ~81, OCH2Ph ~66) is MISSING: fewer such
    lines than the structure has esters;
  * the ketone's alpha carbon (COCH3 ~26.6, COCH2 ~32 ...) is PRESENT.
CO2H -> CHO has no alkyl marker: an aldehyde line and no line at 166-182 ppm, no other acyl or C=N carbon.
The reverse direction (ketone drawn, ester printed) is reported for review only.

TIERS
  auto    every condition holds, the converted groups are unambiguous (all symmetry classes of the group convert),
          and the list is square (+-1) against the corrected structure;
  review  the chemistry says "swap" but something is not clean (only some of several non-equivalent esters, peak
          count off, reverse direction).
MODEL GATE (one-way): an auto detection is demoted to review unless the corrected structure fits the record's list
better than the drawn one by >= 1 ppm per line and reaches <= 3 ppm per line on its own (one-to-one assignment of
the predicted carbon environments to the lines). It can only demote, never add a correction. Predictions come from
simply2d/predict.py (JSON, per-atom 13C shifts) for the drawn and the corrected structures (--predictions); without
them run with --no-gate (window test only).

    python abbreviation_swap.py <records.csv> <out_dir> (--predictions preds.json | --no-gate)
                                [--patch-list existing.csv]
    python abbreviation_swap.py --selftest
-> <out_dir>/abbreviation_swaps.csv (every detection, both tiers) and abbreviation_swap_patch_rows.csv (auto tier).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# Anything that legitimately resonates above 185 ppm. If the structure has
# one, a high line proves nothing and the record is skipped (conservative).
HIGH = [Chem.MolFromSmarts(s) for s in (
    "[#6][CX3](=O)[#6]", "[CX3H1](=O)", "[CX3]=[SX1]", "C=C=C",
    "[CX3](=O)[SX2]", "[#6-]", "[CX2]#[O+,O]", "[CX3+]",
    "[CX3](=[NX2])[SX2]", "[CX4]([Li,Mg,Zn])", "[#6]=[#6]=[#7,#8]",
    "[#6]~[#3,#12,#30,#46,#78,#26,#44,#45,#77,#29,#47,#79]")]

# ---------------------------------------------------------------------------
# The swaps. `from_marks`: carbons of the DRAWN group that must be missing.
# `to_co`: the carbonyl window of the TRUE group. `to_marks`: alpha carbons of
# the TRUE group, at least one of which must be present. Windows are wide
# enough for aryl and alkyl attachment, narrow enough to stay off the common
# neighbours (ArOCH3 55-56, NCH3 ~38, CH2N 40-50).
# ---------------------------------------------------------------------------
SWAPS = [
    dict(name="CO2Me>COMe",
         rxn="[#6:1][CX3:2](=[O:3])[OX2][CH3:4]>>[#6:1][C:2](=[O:3])[CH3:4]",
         # 194, not 190: an ARYL ALDEHYDE sits at 190-193, and a CO2Me record
         # carrying ArCHO's list is a different swap that this one would
         # mis-correct to the acetyl
         from_marks=[(50.5, 53.8)], to_co=(194.0, 212.0),
         to_marks=[(23.5, 32.5)]),
    dict(name="CO2Et>COEt",
         rxn="[#6:1][CX3:2](=[O:3])[OX2][CH2:4][CH3:5]"
             ">>[#6:1][C:2](=[O:3])[CH2:4][CH3:5]",
         from_marks=[(59.5, 62.6)], to_co=(193.0, 215.0),
         to_marks=[(29.0, 38.5), (7.0, 9.6)]),
    dict(name="CO2iPr>COiPr",
         rxn="[#6:1][CX3:2](=[O:3])[OX2][CH1:4]([CH3:5])[CH3:6]"
             ">>[#6:1][C:2](=[O:3])[CH1:4]([CH3:5])[CH3:6]",
         from_marks=[(67.0, 70.0)], to_co=(195.0, 218.0),
         to_marks=[(33.0, 42.5)]),
    dict(name="CO2tBu>COtBu",
         rxn="[#6:1][CX3:2](=[O:3])[OX2][CX4:4]([CH3:5])([CH3:6])[CH3:7]"
             ">>[#6:1][C:2](=[O:3])[C:4]([CH3:5])([CH3:6])[CH3:7]",
         from_marks=[(79.5, 83.5)], to_co=(200.0, 221.0),
         to_marks=[(42.0, 46.5)]),
    dict(name="CO2Bn>COBn",
         rxn="[#6:1][CX3:2](=[O:3])[OX2][CH2:4][c:5]"
             ">>[#6:1][C:2](=[O:3])[CH2:4][c:5]",
         from_marks=[(65.5, 67.9)], to_co=(192.0, 212.0),
         to_marks=[(43.5, 51.5)]),
    # no alkyl carbon to test on either side, so the carbonyl carries it:
    # an aldehyde line AND no acid line anywhere (see `_acid_ok`)
    dict(name="CO2H>CHO",
         rxn="[#6:1][CX3:2](=[O:3])[OX2H1]>>[#6:1][CX3H1:2]=[O:3]",
         from_marks=[], to_co=(187.5, 206.0), to_marks=[]),
    # REVERSE: a ketone drawn, the ester's list printed. REVIEW TIER ONLY:
    # "no ketone line" is far more often a TRUNCATED list than a swap, and an
    # unrelated ~52 ppm carbon would turn a ketone into a di/tri-ester.
    dict(name="COMe>CO2Me", reverse=True, review_only=True,
         rxn="[#6:1][CX3:2](=[O:3])[CH3:4]>>[#6:1][C:2](=[O:3])O[CH3:4]",
         from_marks=[(190.0, 212.0)], to_co=(163.0, 176.5),
         to_marks=[(50.5, 53.8)]),
]
for s in SWAPS:
    s["_rxn"] = AllChem.ReactionFromSmarts(s["rxn"])
    s["_patt"] = Chem.MolFromSmarts(s["rxn"].split(">>")[0])

ACYL_X = Chem.MolFromSmarts("[CX3](=O)[#7,#8,#16,#9,#17]")
CN_DOUBLE = Chem.MolFromSmarts("[CX3]=[#7]")
OTHER_KETONE = Chem.MolFromSmarts("[#6][CX3](=O)[#6]")


def parse(s):
    return [float(x) for x in str(s).split(";") if x not in ("", "nan")]


def n_in(peaks, lo, hi):
    return sum(1 for p in peaks if lo <= p <= hi)


def n_envs(m):
    rk = Chem.CanonicalRankAtoms(m, breakTies=False)
    return len({int(rk[a.GetIdx()]) for a in m.GetAtoms()
                if a.GetAtomicNum() == 6})


def _acid_ok(m, peaks):
    """CO2H>CHO has no alkyl marker, so demand that NOTHING in the list can be
    the acid: no line 166-182 at all, and no other acyl/imine carbon in the
    structure that would also need one."""
    if len(m.GetSubstructMatches(ACYL_X)) != len(
            m.GetSubstructMatches(Chem.MolFromSmarts("[CX3](=O)[OX2H1]"))):
        return False
    if m.HasSubstructMatch(CN_DOUBLE):
        return False
    return n_in(peaks, 166.0, 182.0) == 0


def classify(cansmi, peaks, n_peaks):
    """Return the best swap verdict for one record, or None.

    verdict = dict(swap, tier, new_cansmi, k, g, why)
    """
    m = Chem.MolFromSmiles(cansmi)
    if m is None:
        return None
    rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    high = any(m.HasSubstructMatch(p) for p in HIGH)
    for sw in SWAPS:
        rev = sw.get("reverse", False)
        hits = m.GetSubstructMatches(sw["_patt"])
        if not hits:
            continue
        if not rev and high:
            continue
        if rev:
            # the drawn ketone(s) must be the ONLY high group, and the list
            # must carry no line in the ketone window at all
            if any(m.HasSubstructMatch(p) for p in HIGH[1:]):
                continue
            if len(m.GetSubstructMatches(OTHER_KETONE)) != len(hits):
                continue
            if n_in(peaks, *sw["from_marks"][0]) != 0:
                continue
        # symmetry-distinct instances, by the carbonyl carbon (map 2 = idx 1)
        classes = sorted({rk[h[1]] for h in hits})
        g = len(classes)
        n_co = n_in(peaks, *sw["to_co"])
        if n_co == 0:
            continue
        if sw["name"] == "CO2H>CHO":
            if not _acid_ok(m, peaks):
                continue
            k = min(g, n_co)
        elif rev:
            if not any(n_in(peaks, lo, hi) for lo, hi in sw["to_marks"]):
                continue
            k = min(g, n_in(peaks, *sw["to_marks"][0]))
        else:
            if not all(n_in(peaks, lo, hi) for lo, hi in sw["to_marks"]):
                continue
            missing = g - n_in(peaks, *sw["from_marks"][0])
            if missing <= 0:
                # TWO EQUIVALENT ESTERS, ONE OF THEM SWAPPED: the survivor's
                # alkoxy line is the one line the pair would print anyway, so
                # the count cannot see it. The ketone lines can, and with one
                # symmetry class every choice of instance is the same molecule.
                if g == 1 and len(hits) > 1:
                    return _verdict(m, sw, n_peaks, 1, g, one=True)
                continue
            k = min(missing, n_co)
        if k <= 0:
            continue
        # convert k of the g classes. If k < g, WHICH ones is not determined
        # by the windows -> review, with no structure proposed.
        if k < g:
            return dict(swap=sw["name"], tier="review", new_cansmi="",
                        k=k, g=g, why=f"{k} of {g} non-equivalent groups")
        return _verdict(m, sw, n_peaks, k, g)
    return None


def _verdict(m, sw, n_peaks, k, g, one=False):
    new = _convert(m, sw, one)
    if new is None:
        return dict(swap=sw["name"], tier="review", new_cansmi="", k=k, g=g,
                    why="rdkit could not build the corrected structure")
    envs = n_envs(Chem.MolFromSmiles(new))
    square = abs(n_peaks - envs) <= 1
    why = ("" if square else
           f"{n_peaks} peaks vs {envs} environments after correction")
    if sw.get("review_only"):
        why = "reverse direction: review only" + (f"; {why}" if why else "")
        square = False
    return dict(swap=sw["name"], tier="auto" if square else "review",
                new_cansmi=new, k=k, g=g, why=why)


def _convert(m, sw, one=False):
    """Apply the swap to every instance of the group, or to exactly one."""
    cur = Chem.Mol(m)
    for _ in range(1 if one else 64):
        prods = sw["_rxn"].RunReactants((cur,), maxProducts=1)
        if not prods:
            break
        p = prods[0][0]
        try:
            Chem.SanitizeMol(p)
        except Exception:
            return None
        cur = p
    out = Chem.MolToSmiles(cur)
    return out if Chem.MolFromSmiles(out) is not None else None


def list_gap(a, b):
    if not a or not b:
        return float("inf")
    return max(max(min(abs(x - y) for y in b) for x in a),
               max(min(abs(x - y) for y in a) for x in b))


def detect(df):
    """Every record's verdict, plus the corpus-wide replicate confirmation."""
    rows = []
    cache = {}
    for i, r in enumerate(df.itertuples(index=False)):
        c = r.cansmi
        if not isinstance(c, str) or "=O" not in c:
            continue
        peaks = parse(r.shifts)
        if not peaks:
            continue
        v = classify(c, peaks, len(peaks))
        if v is None:
            continue
        v.update(idx=i, doi=r.doi, cansmi=c, shifts=r.shifts,
                 n_peaks=len(peaks))
        rows.append(v)
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    # MODEL-FREE CONFIRMATION: does the corrected molecule appear elsewhere
    # in the corpus with this same list? Reported, never required -- most
    # acetyl analogues exist nowhere else because their only record is the
    # one that was mis-drawn.
    want = set(out["new_cansmi"]) - {""}
    canon = {}
    for c in df["cansmi"].unique():
        if isinstance(c, str) and ("C(C)=O" in c or "C(=O)C" in c or
                                   "CC(=O)" in c or "C=O" in c):
            m = Chem.MolFromSmiles(c)
            if m is not None:
                cc = Chem.MolToSmiles(m)
                if cc in want:
                    canon.setdefault(cc, []).append(c)
    by_smi = defaultdict(list)
    keep = set(x for v in canon.values() for x in v)
    for r in df[df["cansmi"].isin(keep)].itertuples(index=False):
        by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(r.cansmi))].append(
            (r.doi, parse(r.shifts)))
    rep_gap, rep_doi = [], []
    for r in out.itertuples(index=False):
        best, bd = float("inf"), ""
        mine = parse(r.shifts)
        for d, lst in by_smi.get(r.new_cansmi, []):
            g = list_gap(mine, lst)
            if g < best:
                best, bd = g, d
        rep_gap.append(best if best < float("inf") else None)
        rep_doi.append(bd)
    out["replicate_gap"] = rep_gap
    out["replicate_doi"] = rep_doi
    # co-keyed twins: other records under the same (doi, cansmi)
    key = df["doi"].astype(str) + "||" + df["cansmi"].astype(str)
    cnt = key.value_counts()
    out["n_cokeyed"] = (out["doi"].astype(str) + "||" +
                        out["cansmi"].astype(str)).map(cnt).fillna(1).astype(int)
    return out


def patch_rows(out):
    rows = []
    for r in out.itertuples(index=False):
        gate = (f"; model gate: assigned MAE {r.mae_drawn:.2f} drawn -> {r.mae_corrected:.2f} ppm corrected"
                if "mae_drawn" in out.columns else "")
        rep = (f"; replicate in {r.replicate_doi} agrees to {r.replicate_gap:.2f} ppm worst-peak"
               if r.replicate_gap is not None and r.replicate_gap == r.replicate_gap and r.replicate_gap <= 1.0
               else "")
        rows.append(dict(
            doi=r.doi, cansmi=r.cansmi, action="structure_correction",
            value=r.new_cansmi, provenance="abbreviation_swap",
            reason=(f"{r.swap}: the peak list is the {r.swap.split('>')[1]} "
                    f"compound's (carbonyl and alpha-carbon lines present, the "
                    f"drawn group's alkoxy line absent); the measurement is "
                    f"kept and the structure corrected. Window test" + gate + rep),
            verified_by="subscript_rule", match_shifts=r.shifts))
    return pd.DataFrame(rows, columns=["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by",
                                       "match_shifts"])


GATE_MIN_GAIN = 1.0     # ppm/peak the new drawing must win by
GATE_MAX_MAE = 3.0      # ppm/peak the new drawing must reach on its own


def load_predictions(path):
    """{smiles: (atom indices, shifts)} from a simply2d/predict.py JSON file"""
    out = {}
    for smi, v in json.load(open(path)).items():
        p = v.get("13C", {})
        if p:
            idx = sorted(int(k) for k in p)
            out[smi] = (idx, [float(p[str(i)]) for i in idx])
    return out


def assigned_mae(smi, pred, obs):
    """Mean |pred - obs| over a one-to-one assignment of symmetry-unique
    predicted carbons to observed peaks; None if the model has no answer."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    if smi not in pred or not obs:
        return None
    idx, sh = pred[smi]
    m = Chem.MolFromSmiles(smi)
    rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    cls = defaultdict(list)
    for a, s in zip(idx, sh):
        cls[rk[a]].append(float(s))
    P = np.array([sum(v) / len(v) for v in cls.values()])
    O = np.array(obs)
    cost = np.abs(P[:, None] - O[None, :])
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean())


def model_gate(out, pred):
    mo, mn = [], []
    for r in out.itertuples(index=False):
        obs = parse(r.shifts)
        mo.append(assigned_mae(r.cansmi, pred, obs))
        mn.append(assigned_mae(r.new_cansmi, pred, obs)
                  if isinstance(r.new_cansmi, str) and r.new_cansmi else None)
    out["mae_drawn"], out["mae_corrected"] = mo, mn
    ok = [(n is not None and o is not None and n <= GATE_MAX_MAE
           and o - n >= GATE_MIN_GAIN) for o, n in zip(mo, mn)]
    fail = (out["tier"] == "auto") & ~pd.Series(ok, index=out.index)
    out.loc[fail, "why"] = [
        "model gate: " + ("no prediction" if (o is None or n is None) else
                          f"corrected {n:.2f} vs drawn {o:.2f} ppm/peak")
        for o, n in zip(out.loc[fail, "mae_drawn"],
                        out.loc[fail, "mae_corrected"])]
    out.loc[fail, "tier"] = "review"
    print(f"model gate: {int(fail.sum()):,} auto detections demoted to review", flush=True)
    return out


def selftest():
    ok = True

    def chk(name, got, want):
        nonlocal ok
        good = got == want
        ok = ok and good
        print(f"  {'OK  ' if good else 'FAIL'}  {name}: got {got!r}")

    can = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
    E = "COC(=O)c1ccc(-c2ccncc2)cc1"
    # an ester record carrying the acetyl compound's list, and the real ester
    v = classify(E, parse("197.5;150.4;147;142.5;137.2;129.1;127.2;121.6;26.7"), 9)
    chk("A1 swapped ester list -> auto COMe", (v or {}).get("tier"), "auto")
    chk("A2 corrected to the acetyl compound", (v or {}).get("new_cansmi"),
        can("CC(=O)c1ccc(-c2ccncc2)cc1"))
    v = classify(E, parse("166.6;150.4;147.1;142.4;130.5;130.3;127;121.7;52.3"), 9)
    chk("A3 the real ester list is left alone", v, None)
    # ethyl: ethyl 4-acetyl... -> propiophenone list
    v = classify("CCOC(=O)c1ccccc1",
                 parse("200.8;136.9;132.9;128.6;128.0;31.8;8.3"), 7)
    chk("B1 CO2Et carrying propiophenone's list", (v or {}).get("swap"),
        "CO2Et>COEt")
    v = classify("CCOC(=O)c1ccccc1",
                 parse("166.6;132.8;130.5;129.5;128.3;60.9;14.3"), 7)
    chk("B2 a real ethyl benzoate is left alone", v, None)
    # a real keto-ester must not fire: the ketone explains the 197
    v = classify("COC(=O)c1ccc(C(C)=O)cc1",
                 parse("197.5;166.2;140.2;133.9;129.8;128.2;52.4;26.8"), 8)
    chk("C1 methyl 4-acetylbenzoate is left alone", v, None)
    # two equivalent esters, one swapped -> partial, review
    v = classify("COC(=O)c1ccc(C(=O)OC)cc1",
                 parse("197.5;166.2;140.2;133.9;129.8;128.2;52.4;26.8"), 8)
    chk("C2 dimethyl terephthalate holding the keto-ester list -> one "
        "equivalent ester converts", (v or {}).get("new_cansmi"),
        can("COC(=O)c1ccc(C(C)=O)cc1"))
    # reverse: acetophenone drawn, methyl benzoate printed
    v = classify("CC(=O)c1ccccc1",
                 parse("167.1;132.9;130.2;129.6;128.4;52.1"), 6)
    chk("D1 ketone drawn, ester printed -> CO2Me", (v or {}).get("new_cansmi"),
        can("COC(=O)c1ccccc1"))
    chk("D1b ...but the reverse direction is never auto",
        (v or {}).get("tier"), "review")
    # an aryl ALDEHYDE's list under a CO2Me structure is not an acetyl swap
    v = classify("COC(=O)c1ccc(C(C)(C)C(=O)Nc2ccccc2)cc1",
                 parse("191.74;174.35;151.78;137.9;135.47;130.41;129.09;"
                       "127.21;124.6;119.94;48.62;27.07"), 12)
    chk("D3 191.7 (ArCHO) is not corrected to a methyl ketone", v, None)
    v = classify("CC(=O)c1ccccc1", parse("198.1;137.1;133.1;128.6;128.3;26.6"), 6)
    chk("D2 a real acetophenone is left alone", v, None)
    # acid -> aldehyde
    v = classify("O=C(O)c1ccc(Cl)cc1",
                 parse("190.9;141.0;134.7;130.9;129.5"), 5)
    chk("E1 acid drawn, aldehyde printed", (v or {}).get("new_cansmi"),
        can("O=Cc1ccc(Cl)cc1"))
    print("\n" + ("ALL PASS" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path, nargs="?", help="doi, cansmi, shifts")
    ap.add_argument("out_dir", type=Path, nargs="?")
    ap.add_argument("--predictions", type=Path, help="simply2d/predict.py JSON for drawn + corrected structures")
    ap.add_argument("--no-gate", action="store_true", help="window test only")
    ap.add_argument("--patch-list", type=Path,
                    help="existing patch list: records that already carry a structure correction are skipped")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    if not (a.predictions or a.no_gate):
        raise SystemExit("pass --predictions (model gate) or --no-gate")
    df = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"])
    print(f"records: {len(df):,}", flush=True)
    out = detect(df)
    print(f"detections: {len(out):,} over {out['doi'].nunique():,} papers")
    if a.predictions:
        out = model_gate(out, load_predictions(a.predictions))
    if a.patch_list:
        rp = pd.read_csv(a.patch_list, usecols=["doi", "cansmi", "action"])
        sc = rp[rp["action"] == "structure_correction"]
        done = set(sc["doi"].astype(str) + "||" + sc["cansmi"].astype(str))
        k = out["doi"].astype(str) + "||" + out["cansmi"].astype(str)
        out.loc[k.isin(done), "tier"] = "skip_already_corrected"
    print("\nby swap and tier:")
    print(out.groupby(["swap", "tier"]).size().unstack(fill_value=0).to_string())
    auto = out[out["tier"] == "auto"]
    rg = auto["replicate_gap"].dropna()
    print(f"\nauto tier: {len(auto):,} records; a replicate of the corrected molecule exists elsewhere for "
          f"{len(rg):,}, and agrees within 1 ppm worst-peak for {int((rg <= 1.0).sum()):,}")
    cols = ["tier", "swap", "doi", "cansmi", "new_cansmi", "n_peaks", "k", "g", "n_cokeyed", "replicate_gap",
            "replicate_doi", "mae_drawn", "mae_corrected", "why", "shifts"]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out[[c for c in cols if c in out.columns]].to_csv(a.out_dir / "abbreviation_swaps.csv", index=False)
    patch_rows(auto).to_csv(a.out_dir / "abbreviation_swap_patch_rows.csv", index=False)
    print(f"wrote {a.out_dir / 'abbreviation_swaps.csv'} and abbreviation_swap_patch_rows.csv ({len(auto):,} rows)")


if __name__ == "__main__":
    main()
