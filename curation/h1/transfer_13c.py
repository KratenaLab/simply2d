"""1H step 1: carry the structure fixes of the 13C patch list over to the 1H record of the same compound (SI S2.1,
Table S2.1 step 1, first and second pass).

NMRexp parsed each compound's structure once and attached it to all its spectra, so a drawing the 13C curation
corrected is wrong in the 1H record of the same compound too. Twin rule: the key (doi, drawn structure) must carry
exactly one 13C record and one 1H record; keys with several records in either nucleus are left alone (listed as
leftovers for the model screen, screen_1h.py S5).

first   (on the as-mined 1H records) structure corrections that fix a misread of the drawing (isonitrile -> nitrile,
        NCS/SCN attachment swaps, subscript swaps) and drops whose reason is the structure. A subscript swap
        CO2Me -> COMe transfers only when the 1H list carries an acetyl CH3 line (2.45-2.70 ppm). Corrections that fixed
        a 13C list mined under the wrong compound are not transferred: tested on the 1H integrals, the 1H record fitted
        the drawn structure (25 of 30 testable cases).
second  (on the corpus after steps 1-3, for the 13C corrections used in training; keys done in the first pass skipped)
        A  direct: drawing misreads wrong in both spectra by construction (isonitrile / NCS-SCN swaps, MIDA, TBS/TES,
           isocyanide reverse, phthalimide) and stereo-only corrections;
        B  screened: every other structure correction. A 1H model (--h1_ckpt) predicts the drawn and the corrected
           structure; the fix is applied when the 1H list fits the corrected one at least as well (assignment-free 1H
           MAE over C-H protons, corrected <= drawn + 0.02 ppm), else skipped;
        C  drops whose reason is the structure; list-level 13C drops are not transferred.

Out (in --out): first: patches_transfer_1.csv, transfer_leftovers_1h.csv, transfer_1_report.txt;
second: patches_transfer_2.csv, transfer_2_report.txt. The patch rows are applied by apply_patches_1h.py.
usage: python transfer_13c.py first --c13_patches <13C patch list> --c13_records <as-mined 13C records>
                                    --h1_records <as-mined 1H records> --out <dir>
       python transfer_13c.py second --c13_patches <13C patch list> --c13_records <13C records of the training corpus>
                                     --h1_records <1H corpus after steps 1-3> --first <dir>/patches_transfer_1.csv
                                     --h1_ckpt <1H checkpoint> --out <dir> [--skip_screen]
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
ESTER = Chem.MolFromSmarts("[CH3]OC(=O)[#6]")
ACETYL = Chem.MolFromSmarts("[CH3]C(=O)[#6]")
STRUCTURE_FIXES = {"nitrile_isocyanide_fit", "nitrile_isocyanide_si_read", "nitrile_isocyanide_si_name",
                   "attachment_swap_si_read", "attachment_swap_si_name", "abbreviation_swap"}
STRUCTURE_DROPS = {"nitrile_isocyanide_si_read", "nitrile_isocyanide_undecided", "attachment_swap_si_read",
                   "attachment_swap_undecided", "si_read_student", "expert_decision"}
DIRECT = re.compile(r"nitrile_isocyanide|attachment_swap|mida|tbs|tes_|isocyan|ring_closure|abbreviation", re.I)
STRUCT_DROP_PROV = re.compile(r"organometallic|outside_vocabulary|unreliable_paper|si_read_student|expert_decision|"
                              r"carborane|mida|retract", re.I)
STRUCT_DROP_WHY = re.compile(r"REVISION|structure|drawn|drawing|constitution|stereo|neighbou?r|wrong compound|cage|"
                             r"misread|isocyan|nitrile|tautomer|retract|does not match the SI", re.I)
COLS = ["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by", "match_shifts"]


def subscript_ok(drawn, fixed, shifts):
    """CO2Me -> COMe swaps: the 1H list must carry an acetyl CH3 line; other directions: None (not judged)"""
    a, b = Chem.MolFromSmiles(drawn), Chem.MolFromSmiles(str(fixed))
    if a is None or b is None:
        return None
    if not (len(a.GetSubstructMatches(ESTER)) > len(b.GetSubstructMatches(ESTER))
            and len(b.GetSubstructMatches(ACETYL)) > len(a.GetSubstructMatches(ACETYL))):
        return None
    sh = []
    for x in str(shifts).split(";"):
        try:
            sh.append(float(x))
        except ValueError:
            pass
    return any(2.45 <= x <= 2.70 for x in sh)


def first(a):
    led = pd.read_csv(a.c13_patches, low_memory=False)
    c13 = pd.read_csv(a.c13_records, usecols=["doi", "cansmi"], low_memory=False)
    h1 = pd.read_csv(a.h1_records, usecols=["doi", "cansmi", "shifts"], low_memory=False)
    n13 = Counter(zip(c13.doi, c13.cansmi))
    n1 = Counter(zip(h1.doi, h1.cansmi))
    h1_shifts = {k: s for k, s in zip(zip(h1.doi, h1.cansmi), h1.shifts)}
    cand = led[((led.action == "structure_correction") & led.provenance.isin(STRUCTURE_FIXES))
               | ((led.action == "drop_record") & led.provenance.isin(STRUCTURE_DROPS))]
    screen = led[(led.action == "structure_correction") & ~led.provenance.isin(STRUCTURE_FIXES)]
    screen = screen[[(x, y) in n1 for x, y in zip(screen.doi, screen.cansmi)]]
    rows, left, why = [], [], Counter()
    for r in cand.itertuples(index=False):
        k = (r.doi, r.cansmi)
        if n1[k] == 0:
            why["no 1H record for this doi + structure"] += 1
            continue
        if n13[k] != 1 or n1[k] != 1:
            why[f"ambiguous ({n13[k]} 13C / {n1[k]} 1H records on the key)"] += 1
            left.append((r.doi, r.cansmi, "ambiguous_key"))
            continue
        if r.provenance == "abbreviation_swap":
            if not subscript_ok(r.cansmi, r.value, h1_shifts[k]):
                why["subscript swap not confirmed by the 1H list (to the screen)"] += 1
                left.append((r.doi, r.cansmi, "subscript_swap_unconfirmed"))
                continue
        why[f"transferred: {r.action}"] += 1
        rows.append(dict(doi=r.doi, cansmi=r.cansmi, action=r.action,
                         value=r.value if r.action == "structure_correction" else "",
                         provenance=f"c13_transfer:{r.provenance}",
                         reason=f"13C twin (same paper, same drawn structure, one record each): {r.reason}",
                         verified_by="c13_twin", match_shifts=h1_shifts[k]))
    out = pd.DataFrame(rows, columns=COLS).drop_duplicates(subset=["doi", "cansmi", "action"])
    out.insert(0, "step", "1")
    out.to_csv(a.out / "patches_transfer_1.csv", index=False)
    left += [(x, y, "13c_list_level_correction") for x, y in zip(screen.doi, screen.cansmi)]
    pd.DataFrame(left, columns=["doi", "cansmi", "source"]).to_csv(a.out / "transfer_leftovers_1h.csv", index=False)
    why["13C list-level corrections not transferred (to the screen)"] = len(screen)
    rep = [f"13C patch rows considered: {len(cand):,} (structure_correction {int((cand.action == 'structure_correction').sum()):,}, "
           f"structure drops {int((cand.action == 'drop_record').sum()):,})"]
    rep += [f"  {k}: {v:,}" for k, v in why.most_common()]
    rep += [f"1H patch rows written: {len(out):,}", *[f"  {k}: {v:,}" for k, v in out.groupby("action").size().items()]]
    (a.out / "transfer_1_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


def flat(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m, isomericSmiles=False) if m else None


def score1h(signals, hpred):
    """assignment-free 1H MAE: printed signals (window, n protons) vs C-H proton predictions"""
    from scipy.optimize import linear_sum_assignment
    obs = []
    for s in signals:
        obs += [(s["lo"], s["hi"])] * max(int(round(s["nH"] or 1)), 1)
    hp = np.array(hpred)
    lo = np.array([o[0] for o in obs])[:, None]
    hi = np.array([o[1] for o in obs])[:, None]
    cost = np.where((hp[None, :] >= lo) & (hp[None, :] <= hi), 0.0,
                    np.minimum(np.abs(hp[None, :] - lo), np.abs(hp[None, :] - hi)))
    ri, ci = linear_sum_assignment(cost)
    return float(cost[ri, ci].mean())


def h1_fit(signals, pred, mol):
    hp = []
    for at in mol.GetAtoms():
        if at.GetSymbol() == "C" and at.GetTotalNumHs() > 0 and not np.isnan(pred[at.GetIdx()]):
            hp += [float(pred[at.GetIdx()])] * at.GetTotalNumHs()
    if not hp or not signals:
        return np.nan
    return score1h(signals, hp)


def signals_of(r):
    sh = [float(x) for x in str(r.shifts).split(";") if x.strip()]
    wi = [float(x) if x.strip() else 0.0 for x in str(r.widths).split(";")] if isinstance(r.widths, str) else [0.0] * len(sh)
    it = [float(x) if x.strip() else 1.0 for x in str(r.integrals).split(";")] if isinstance(r.integrals, str) else [1.0] * len(sh)
    return [{"lo": s - w / 2, "hi": s + w / 2, "nH": n} for s, w, n in zip(sh, wi + [0.0] * len(sh), it + [1.0] * len(sh))]


def second(a):
    led = pd.read_csv(a.c13_patches, dtype=str, low_memory=False).fillna("")
    old = pd.read_csv(a.first, dtype=str).fillna("")
    done = set(zip(old.doi.str.lower(), old.cansmi))
    lf = Path(a.first).parent / "transfer_leftovers_1h.csv"     # swaps the first pass rejected on the 1H list stay rejected
    lo = pd.read_csv(lf, dtype=str).fillna("") if lf.exists() else pd.DataFrame(columns=["doi", "cansmi", "source"])
    rejected = set(zip(lo[lo.source == "subscript_swap_unconfirmed"].doi.str.lower(), lo[lo.source == "subscript_swap_unconfirmed"].cansmi))
    c13 = pd.read_csv(a.c13_records, usecols=["doi", "cansmi"], dtype=str)
    n13 = Counter(zip(c13.doi.str.lower(), c13.cansmi))
    H = pd.read_csv(a.h1_records, dtype=str, low_memory=False)
    n1 = Counter(zip(H.doi.str.lower(), H.cansmi))
    hidx = {k: i for i, k in enumerate(zip(H.doi.str.lower(), H.cansmi))}
    why = Counter()
    rows, screen = [], []
    for r in led.itertuples():
        k = (r.doi.lower(), r.cansmi)
        if r.action not in ("structure_correction", "drop_record") or k in done:
            continue
        if r.provenance == "abbreviation_swap" and k in rejected:
            why["abbreviation swap rejected by the 1H list in the first pass"] += 1
            continue
        if r.action == "drop_record":
            structural = bool(STRUCT_DROP_PROV.search(r.provenance)) or (
                r.provenance == "si_read" and STRUCT_DROP_WHY.search(r.reason))
            if not structural:
                why["drop: list-level, not transferred"] += 1
                continue
        if n1.get(k, 0) == 0:
            why[f"{r.action}: no 1H record on the key"] += 1
            continue
        if n13.get(k, 0) != 1 or n1.get(k, 0) != 1:
            why[f"{r.action}: ambiguous key ({n13.get(k, 0)} 13C / {n1[k]} 1H)"] += 1
            continue
        base = dict(doi=H.doi.iat[hidx[k]], cansmi=r.cansmi, action=r.action, value=r.value,
                    provenance=f"c13_transfer_2:{r.provenance}", reason=f"13C patch list: {r.reason}"[:300],
                    verified_by="c13_transfer_2", match_shifts=H.shifts.iat[hidx[k]])
        if r.action == "drop_record":
            rows.append(dict(base, route="C"))
            why["C structural drop transferred"] += 1
        elif DIRECT.search(r.provenance) or (flat(r.cansmi) is not None and flat(r.cansmi) == flat(r.value)):
            rows.append(dict(base, route="A"))
            why["A direct structure transfer"] += 1
        else:
            screen.append(dict(base, route="B"))
    why["B candidates for the screen"] = len(screen)
    if screen and not a.skip_screen:
        sys.path.insert(0, str(HERE.parents[1] / "simply2d"))
        from predict import build_store, predict
        S = pd.DataFrame(screen)
        smis = sorted(set(S.cansmi) | set(S.value))
        P = predict(a.h1_ckpt, build_store(smis, {}, a.work), a.device)
        for b in S.to_dict("records"):
            r = H.iloc[hidx[(b["doi"].lower(), b["cansmi"])]]
            sig = signals_of(r)
            m0, m1 = Chem.MolFromSmiles(b["cansmi"]), Chem.MolFromSmiles(b["value"])
            p0, p1 = P.get(b["cansmi"], {}).get("h1"), P.get(b["value"], {}).get("h1")
            if m0 is None or m1 is None or p0 is None or p1 is None:
                why["B no prediction -> skipped"] += 1
                continue
            f0, f1 = h1_fit(sig, p0, m0), h1_fit(sig, p1, m1)
            if np.isnan(f0) or np.isnan(f1):
                why["B no C-H fit -> skipped"] += 1
                continue
            if f1 <= f0 + 0.02:
                b["reason"] = f"{b['reason']} | 1H fit drawn {f0:.3f} -> corrected {f1:.3f}"[:300]
                rows.append(b)
                why["B screened transfer applied"] += 1
            else:
                why["B skipped: 1H list fits the drawn structure better"] += 1
    L = pd.DataFrame(rows)
    L.insert(0, "step", "1b")
    L.to_csv(a.out / "patches_transfer_2.csv", index=False)
    rep = [f"second pass: {len(L):,} patch rows"] + [f"  {k}: {v:,}" for k, v in why.most_common()]
    (a.out / "transfer_2_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["first", "second"])
    ap.add_argument("--c13_patches", type=Path, required=True)
    ap.add_argument("--c13_records", type=Path, required=True)
    ap.add_argument("--h1_records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", type=Path)
    ap.add_argument("--h1_ckpt", type=Path)
    ap.add_argument("--work", type=Path, default=Path("transfer_work"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip_screen", action="store_true", help="routes A and C only (no model)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    first(a) if a.cmd == "first" else second(a)


if __name__ == "__main__":
    main()
