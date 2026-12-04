"""1H step 2 decisions: the model-free flags (checks_1h.py) -> patch rows and extra enol records (SI S2.1, Table S2.1).

Curation rules:
  * dropped: a line above 20 ppm, below -1 ppm (impossible_low), at 14-20 ppm without exchangeable H; one list on two
    structures of a paper; a record its replicates disagree with. Repairs might exist, but dropping is the safe option.
  * 1,3-dicarbonyls drawn keto whose list shows the chelated enol OH (enol_tautomer flags):
      symmetric (both enols are the same molecule): a structure correction to the enol;
      unsymmetrical, or several 1,3-dicarbonyl units: which carbonyl enolises is not known, so EVERY enol form gets a
      record with the same list (all non-overlapping units enolised, every orientation, at most 4 forms): the first as
      a structure correction of the drawn record, the others as added records.
  * shared_list_cross and paper_offset are information only (shared_list_cross goes to the model screen).

Out (in --out): patches_model_free.csv (patch-list schema, step 2), additions_1h.csv, enol_cases.csv.
usage: python build_patches_1h.py --flags h1_flags.csv --out <dir>
"""
import argparse
from itertools import product
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
DROP_CHECKS = {
    "impossible_high": ("h1_impossible_high", "a line above 20 ppm: no diamagnetic 1H shift goes there (13C value or lost decimal point)"),
    "impossible_low": ("h1_impossible_low", "a line below -1 ppm in a molecule without metal, B/Si-type atom or macrocycle"),
    "high_no_exch": ("h1_high_no_exch", "a line at 14-20 ppm but the molecule has no exchangeable H and no 1,3-dicarbonyl"),
    "shared_list_paper": ("h1_shared_list", "one peak list on two structures of different connectivity in this paper; ownership not established"),
    "replicate": ("h1_replicate", "independent replicates (>= 2 distinct lists, same solvent) agree with each other and not with this record"),
}
DICARB = Chem.MolFromSmarts("[CX3](=O)[CX4;H1,H2][CX3](=O)")


def dicarbonyl_units(m):
    """non-overlapping 1,3-dicarbonyl units: ((c1, o1), (c3, o3), middle carbon)"""
    units, used = [], set()
    for c1, o1, c2, c3, o3 in m.GetSubstructMatches(DICARB):
        if used & {c1, c2, c3}:
            continue
        used |= {c1, c2, c3}
        units.append(((c1, o1), (c3, o3), c2))
    return units


def enol_forms(smi, cap=4):
    """every fully enolised form of the molecule's non-overlapping 1,3-dicarbonyl units (each unit: OH on either side)"""
    m = Chem.MolFromSmiles(smi)
    units = dicarbonyl_units(m)
    out = set()
    for choice in product((0, 1), repeat=len(units)):
        rw = Chem.RWMol(m)
        for (a, b, mid), k in zip(units, choice):
            cc, oo = (a, b)[k]
            rw.GetBondBetweenAtoms(cc, oo).SetBondType(Chem.BondType.SINGLE)
            rw.GetBondBetweenAtoms(cc, mid).SetBondType(Chem.BondType.DOUBLE)
            rw.GetAtomWithIdx(mid).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            for i in (cc, oo, mid):
                rw.GetAtomWithIdx(i).SetNoImplicit(False)
                rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
        try:
            x = rw.GetMol()
            Chem.SanitizeMol(x)
            out.add(Chem.MolToSmiles(x))
        except Exception:
            continue
    return sorted(out)[:cap]


def enol_cases(F):
    """the enol_tautomer flags, classified: symmetric / unsymmetrical / multiple 1,3-dicarbonyls"""
    E = F[F.check == "enol_tautomer"].copy()
    kinds, enols = [], []
    for smi in E.cansmi:
        forms = enol_forms(smi)
        n_units = len(Chem.MolFromSmiles(smi).GetSubstructMatches(DICARB))
        if n_units > 1:
            kinds.append("multiple 1,3-dicarbonyls")
        elif len(forms) == 1:
            kinds.append("symmetric")
        else:
            kinds.append("unsymmetrical")
        enols.append("" if n_units > 1 else forms[0] if len(forms) == 1 else str(forms))
    E["kind"], E["enol"] = kinds, enols
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv(a.flags)
    E = enol_cases(F)
    E.to_csv(a.out / "enol_cases.csv", index=False)
    rows = []
    for c, (prov, why) in DROP_CHECKS.items():
        for r in F[F.check == c].itertuples(index=False):
            rows.append(dict(doi=r.doi, cansmi=r.cansmi, action="drop_record", value="", provenance=prov,
                             reason=f"{why} ({r.detail})", verified_by="rule", match_shifts=r.shifts))
    for r in E[E.kind == "symmetric"].itertuples(index=False):
        rows.append(dict(doi=r.doi, cansmi=r.cansmi, action="structure_correction", value=r.enol, provenance="h1_enol",
                         reason=f"symmetric 1,3-diketone drawn keto; the list shows the chelated enol (OH {r.detail} ppm, "
                                f"vinyl CH): redrawn as the enol (both enols are the same molecule)",
                         verified_by="rule", match_shifts=r.shifts))
    adds = []
    for r in E[E.kind != "symmetric"].itertuples(index=False):
        forms = enol_forms(r.cansmi)
        if not forms:
            continue
        why = (f"1,3-dicarbonyl drawn keto; the list shows the chelated enol (OH {r.detail} ppm). Which carbonyl enolizes "
               f"is not known, so each of the {len(forms)} enol forms carries the list")
        rows.append(dict(doi=r.doi, cansmi=r.cansmi, action="structure_correction", value=forms[0], provenance="h1_enol_split",
                         reason=why, verified_by="rule", match_shifts=r.shifts))
        for f in forms[1:]:
            adds.append(dict(doi=r.doi, source_cansmi=r.cansmi, shifts=r.shifts, cansmi=f, provenance="h1_enol_split",
                             reason=why))
    pd.DataFrame(adds).to_csv(a.out / "additions_1h.csv", index=False)
    led = pd.DataFrame(rows).drop_duplicates(subset=["doi", "cansmi", "match_shifts", "action"])
    led.insert(0, "step", "2")
    led.to_csv(a.out / "patches_model_free.csv", index=False)
    print(f"enol cases {len(E):,}: {E.kind.value_counts().to_dict()}")
    print(f"patch rows {len(led):,}: {led.provenance.value_counts().to_dict()}; addition rows {len(adds):,}")


if __name__ == "__main__":
    main()
