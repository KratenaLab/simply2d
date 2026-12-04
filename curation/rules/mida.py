"""Rule class "MIDA boronates" (SI S1.4, Table S1.4): the B-N dative cage of a MIDA boronate is written in several forms,
and some cages were misread (an arm lost or garbled, rings fused wrong). No model.

  scan       every boron record: an intact MIDA cage (B-O-C(=O)-C-N(CH3)-C-C(=O)-O-B, the B-N bond optional) is
             `MIDA_ok`; a structure with only a MIDA-like arm (B-O-C(=O)-C-N) is `MIDA_SUSPECT_partial`.
  normalise  intact cages are written in one form: the dative B-N bond added in place ([B-] / [N+]); stereo and the
             rest of the molecule unchanged -> structure_correction (mida_normalised)
  broken     suspect cages -> drop_record (mida_misread_cage): every such record read against its SI was wrong,
             and a fifth also carried a neighbour's drawing. The script-rebuilt cage (`rebuild`: the boron ring
             system cut off and an intact cage re-attached to the carbon substituent of B) is kept in `value` for
             reference only.

    python mida.py <records.csv> <out_dir>
-> <out_dir>/mida_patch_rows.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
COLS = ["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by", "match_shifts"]
FULL_SCAN = Chem.MolFromSmarts("[#5]1~[#8]~[#6](=O)~[#6]~[#7](~[CH3])(~[#6]~[#6](=O)~[#8]~1)")   # cage, B-N optional
HALF = Chem.MolFromSmarts("[#5]~[#8]~[#6](=O)~[#6]~[#7]")                                      # any MIDA-like arm


def scan_class(s):
    m = Chem.MolFromSmiles(s)
    if m is None or not any(a.GetSymbol() == "B" for a in m.GetAtoms()):
        return None
    if m.HasSubstructMatch(FULL_SCAN):
        return "MIDA_ok"
    if m.HasSubstructMatch(HALF):
        return "MIDA_SUSPECT_partial"
    return "other_B"


def rebuild(s):
    """cut the B-containing ring system off; keep the carbon substituent on B; reattach a MIDA cage."""
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    bs=[a.GetIdx() for a in m.GetAtoms() if a.GetSymbol()=="B"]
    if len(bs)<1: return None
    ri=m.GetRingInfo()
    # atoms of the boron ring system (all rings sharing atoms with a ring containing B)
    sysat=set()
    rings=[set(r) for r in ri.AtomRings()]
    grow=[r for r in rings if any(b in r for b in bs)]
    if not grow: return None
    for r in grow: sysat|=r
    changed=True
    while changed:
        changed=False
        for r in rings:
            if r & sysat and not r<=sysat and not any(m.GetAtomWithIdx(i).GetIsAromatic() for i in r) and len(r&sysat)>=2:
                sysat|=r; changed=True
    # the carbon substituent on B outside the system
    b=bs[0]
    subs=[n.GetIdx() for n in m.GetAtomWithIdx(b).GetNeighbors() if n.GetIdx() not in sysat and n.GetSymbol()=="C"]
    if len(subs)!=1: return None
    # also attached exocyclic groups on cage atoms (acetate on B etc.) are dropped with the cage
    em=Chem.RWMol(m)
    # remove B-system atoms plus non-carbon-substituent neighbours hanging only on system atoms
    rm=set(sysat)
    for i in list(sysat):
        for n in m.GetAtomWithIdx(i).GetNeighbors():
            j=n.GetIdx()
            if j not in sysat and j!=subs[0]:
                # collect the branch reachable from j without passing system/sub
                st=[j]; seen={j}
                while st:
                    k=st.pop()
                    for q in m.GetAtomWithIdx(k).GetNeighbors():
                        qi=q.GetIdx()
                        if qi not in seen and qi not in sysat:
                            if qi==subs[0]: seen=None; break
                            seen.add(qi); st.append(qi)
                    if seen is None: break
                if seen is not None and len(seen)<=8: rm|=seen
    # build: replace by dummy, then glue MIDA
    mm=Chem.RWMol(m)
    d=mm.AddAtom(Chem.Atom(0)); mm.AddBond(subs[0],d,Chem.BondType.SINGLE)
    for i in sorted(rm,reverse=True): mm.RemoveAtom(i)
    frag=mm.GetMol()
    try: Chem.SanitizeMol(frag)
    except Exception: return None
    rs=Chem.MolToSmiles(frag)
    if rs.count("*")!=1 or "." in rs: return None
    cage="[B-]78(OC(=O)C[N+]7(C)CC(=O)O8)"
    out=Chem.MolFromSmiles(rs.replace("[*]","*").replace("*",cage))
    return Chem.MolToSmiles(out) if out else None

FULL = Chem.MolFromSmarts("[#5]1~[#8]~[#6](=O)~[#6]~[#7](~[CH3])~[#6]~[#6](=O)~[#8]~1")
def normalise_inplace(s):
    """intact MIDA: add the dative B-N bond in place ([B-]/[N+]); keeps all stereo."""
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    em=Chem.RWMol(m); done=False
    for mt in m.GetSubstructMatches(FULL):
        b,n=mt[0],mt[5]
        if em.GetBondBetweenAtoms(b,n) is None:
            em.AddBond(b,n,Chem.BondType.SINGLE)
            em.GetAtomWithIdx(b).SetFormalCharge(-1); em.GetAtomWithIdx(n).SetFormalCharge(1)
            for i in (b,n): em.GetAtomWithIdx(i).SetNoImplicit(True); em.GetAtomWithIdx(i).SetNumExplicitHs(0)
            done=True
    try:
        mm=em.GetMol(); Chem.SanitizeMol(mm); return Chem.MolToSmiles(mm)
    except Exception: return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    v = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"], dtype=str)
    v = v[v.cansmi.str.contains(r"B(?!r)", regex=True, na=False)]
    rows = []
    for d, s, sh in zip(v.doi, v.cansmi, v.shifts):
        k = scan_class(s)
        if k == "MIDA_SUSPECT_partial":
            rows.append(dict(doi=d, cansmi=s, action="drop_record", value=rebuild(s) or "",
                             provenance="mida_misread_cage",
                             reason="MIDA boronate cage misread (arm lost/garbled, rings fused wrong); every such "
                                    "record read was wrong -> drop, script-rebuilt cage in value for reference",
                             verified_by="rule", match_shifts=sh))
        elif k == "MIDA_ok":
            fx = normalise_inplace(s)
            if fx and fx != s:
                rows.append(dict(doi=d, cansmi=s, action="structure_correction", value=fx,
                                 provenance="mida_normalised",
                                 reason="MIDA cage written in one form (dative [B-]/[N+]); constitution unchanged "
                                        "apart from B-N bond", verified_by="rule", match_shifts=sh))
    o = pd.DataFrame(rows, columns=COLS)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    o.to_csv(a.out_dir / "mida_patch_rows.csv", index=False)
    print(f"boron records {len(v):,}")
    print(o.groupby(["provenance", "action"]).size().to_string())


if __name__ == "__main__":
    main()
