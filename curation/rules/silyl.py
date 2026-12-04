"""Rule class "TBS methyl lost its minus sign" and "TES drawn as TBS" (SI S1.4, Table S1.4). No model.

TBS and TES share the formula (C6H15Si), so the HRMS cannot tell them apart; the list can:
  TBS pattern   tBu pair present (C(CH3)3 25.4-26.5 and Cq 17.8-19.0) and no line at 6.2-7.5 ppm
  TES pattern   no tBu pair, a CH3 line at 6.2-7.5 and a CH2 line at 3.5-6.2 ppm

minus   candidates: a drawn TBS (Si(CH3)2-C(CH3)3), no Si-ethyl, no negative line, and one or more lines at
        +3.0..5.9 ppm (the SiMe2 line mined without its minus sign). Per list pattern:
          TBS                                     -> repair_peaks: those lines negated   (tbs_minus_sign)
          TES, exactly one TBS and one Si          -> structure_correction TBS -> TES, list as printed
                                                     (tes_minus_sign_undone)
          anything else (both patterns, several silyl groups, lines missing) -> drop_record
tes     a drawn TBS whose list has no TBS line at 25.2-26.4 ppm but TES lines (6.3-7.3 and 3.8-5.8 ppm)
        -> structure_correction TBS -> TES (every TBS rewired to SiEt3, same atoms, same formula)
        (tes_drawn_as_tbs)

    python silyl.py <records.csv> <out_dir> [--workers 4]
-> <out_dir>/silyl_patch_rows.csv
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
TBS = Chem.MolFromSmarts("[Si;X4](-[CH3])(-[CH3])-[CX4](-[CH3])(-[CH3])-[CH3]")
TBS_LOOSE = Chem.MolFromSmarts("[Si](C)(C)C(C)(C)C")
SI_ETHYL = Chem.MolFromSmarts("[Si][CH2][CH3]")
SILYL = Chem.MolFromSmarts("[Si]")
COLS = ["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by", "match_shifts"]


def peaks(s):
    return [float(x) for x in str(s).split(";") if x.strip()]


def pattern(L):
    tbu = any(25.4 <= x <= 26.5 for x in L) and any(17.8 <= x <= 19.0 for x in L)
    me = [x for x in L if 6.2 <= x <= 7.5]
    ch2 = [x for x in L if 3.5 <= x < 6.2]
    if tbu and not me:
        return "TBS"
    if not tbu and me and ch2:
        return "TES"
    return "unclear"


def rewire(m, hit):
    si, me1, me2, cq, a, b, c = hit
    rw = Chem.RWMol(m)
    rw.RemoveBond(cq, a)
    rw.RemoveBond(cq, b)
    rw.AddBond(me1, a, Chem.BondType.SINGLE)
    rw.AddBond(me2, b, Chem.BondType.SINGLE)
    for i in (si, me1, me2, cq, a, b, c):
        rw.GetAtomWithIdx(i).SetNoImplicit(False)
        rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def tbs_to_tes(smi, single=True):
    """Rewire TBS into SiEt3. single=True: only when the molecule holds exactly one TBS and one Si."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    hits = m.GetSubstructMatches(TBS)
    if not hits or (single and (len(hits) != 1 or len(m.GetSubstructMatches(SILYL)) != 1)):
        return None
    try:
        for _ in range(len(hits)):
            h = m.GetSubstructMatches(TBS)
            if not h:
                break
            m = rewire(m, h[0])
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def work(chunk):
    out = []
    for d, s, sh in chunk:
        m = Chem.MolFromSmiles(s)
        if m is None or not m.HasSubstructMatch(TBS_LOOSE):
            continue
        L = peaks(sh)
        base = dict(doi=d, cansmi=s, match_shifts=sh)
        # minus-sign rule
        lost = [x for x in L if 3.0 <= x <= 5.9]
        if lost and not any(x < 0 for x in L) and not m.HasSubstructMatch(SI_ETHYL):
            p = pattern(L)
            if p == "TBS":
                new = ";".join(f"{-x:g}" if 3.0 <= x <= 5.9 else t.strip()
                               for t, x in zip([t for t in str(sh).split(";") if t.strip()], L))
                out.append(dict(base, action="repair_peaks", value=new, provenance="tbs_minus_sign",
                                reason="TBS SiMe2 line lost its minus sign (line at +3..5.9 ppm, no negative line, no "
                                       "Si-ethyl; tBu pair 25.4-26.5 / 17.8-19.0 present, no TES line)",
                                verified_by="rule"))
            elif p == "TES" and tbs_to_tes(s):
                out.append(dict(base, action="structure_correction", value=tbs_to_tes(s),
                                provenance="tes_minus_sign_undone",
                                reason="TES list (CH3 6.2-7.5, CH2 3.5-6.2, no tBu pair) on a drawn TBS: list as "
                                       "printed, structure TBS -> TES", verified_by="rule"))
            else:
                out.append(dict(base, action="drop_record", value="", provenance="tes_minus_sign_undone",
                                reason="silyl lines fit neither TBS nor TES cleanly, or several silyl groups: which "
                                       "line belongs to which group cannot be told from the list", verified_by="rule"))
            continue
        # TES drawn as TBS
        if (not any(25.2 <= x <= 26.4 for x in L) and any(6.3 <= x <= 7.3 for x in L)
                and any(3.8 <= x <= 5.8 for x in L)):
            t = tbs_to_tes(s, single=False)
            if t:
                out.append(dict(base, action="structure_correction", value=t, provenance="tes_drawn_as_tbs",
                                reason="drawn TBS but the list has no TBS lines (25.9/18.2) and has TES lines "
                                       "(6.8/4.5-5.4); same formula", verified_by="rule"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    c = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"], dtype=str)
    c = c[c.cansmi.str.contains("[Si]", regex=False, na=False)]
    items = list(zip(c.doi, c.cansmi, c.shifts))
    chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
    with Pool(a.workers) as p:
        rows = [r for part in p.map(work, chunks) for r in part]
    o = pd.DataFrame(rows, columns=COLS)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    o.to_csv(a.out_dir / "silyl_patch_rows.csv", index=False)
    print(f"silyl records {len(c):,}")
    print(o.groupby(["provenance", "action"]).size().to_string())


if __name__ == "__main__":
    main()
