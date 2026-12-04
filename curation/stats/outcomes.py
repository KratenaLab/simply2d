"""What became of every as-mined 13C record (SI S1.1, Table S1.1).

Each as-mined record is followed through stage 1 (filter_13c.py with the listed exclusions) and the patch list
(apply_patches.py, in memory, keeping the as-mined row number) and classed by comparing its final structure and list
with the as-mined ones (lists compared sorted, at 0.01 ppm): structure corrected, list repaired, both, removed, or
unchanged; added records are counted separately. Structure corrections are split into the nitrile/isocyanide swap,
other changes of constitution, and stereochemistry only. Both corpora are built (published = NMRexp-C as released;
training = the corpus the models were trained on) and compared record by record.

  python stats/outcomes.py <as-mined.csv> <stage1_excluded_13c.csv> <patch_list_13c.csv> <additions_13c.csv> <out.md>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apply_patches as AP          # noqa: E402
import filter_13c as F              # noqa: E402

RDLogger.DisableLog("rdApp.*")
STAGES = {"published": ("both", "review"), "training": ("both", "training")}
ORDER = ["structure corrected, list unchanged", "list repaired, structure unchanged", "structure and list both changed",
         "removed", "unchanged"]


def norm(s):
    return ";".join(f"{x:.2f}" for x in sorted(float(t) for t in str(s).split(";") if t.strip()))


def kind(a, b):
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return "other constitution"
    if Chem.MolToSmiles(ma, isomericSmiles=False) == Chem.MolToSmiles(mb, isomericSmiles=False):
        return "stereochemistry only"
    if CalcMolFormula(ma) == CalcMolFormula(mb) and ("[C-]#[N+]" in a) != ("[C-]#[N+]" in b):
        return "nitrile/isocyanide swap"
    return "other constitution"


def load(src, excluded):
    """As-mined records (with _row), the records kept by stage 1, and the stage-1 removal mask."""
    am = pd.read_csv(src)
    am["_row"] = np.arange(len(am))
    H = F.flags(am)
    rm = np.logical_or.reduce([H[h] for h in F.APPLIED])
    rm[pd.read_csv(excluded).row.to_numpy()] = True
    return am, am[~rm].reset_index(drop=True), rm


def build(kept, patches, additions, corpus):
    """Final (cansmi, shifts) per as-mined row of `corpus`, and the number of added records."""
    rp = pd.read_csv(patches)
    rp = rp[rp.stage.isin(STAGES[corpus])].drop(columns="stage").reset_index(drop=True)
    out = AP.apply_patch_list(kept.copy(), rp)["records"]
    n_add = len(AP.build_additions(pd.read_csv(additions), out)["records"])
    return out.set_index("_row")[["cansmi", "shifts"]], n_add


def classify(am, fin):
    cls = pd.Series("removed", index=am.index)
    kinds = {}
    a_smi, a_sh = am.cansmi.to_numpy(), am.shifts.map(norm).to_numpy()
    for r, smi, sh in zip(fin.index, fin.cansmi, fin.shifts.map(norm)):
        st, li = a_smi[r] != smi, a_sh[r] != sh
        cls[r] = ORDER[2] if st and li else ORDER[0] if st else ORDER[1] if li else ORDER[4]
        if st:
            k = kind(a_smi[r], smi)
            kinds[k] = kinds.get(k, 0) + 1
    return cls, kinds


def table(title, d, total=True):
    rows = [f"### {title}", "", "| | records |", "|---|---:|"] + [f"| {k} | {v:,} |" for k, v in d.items()]
    return "\n".join(rows + ([f"| total | {sum(d.values()):,} |"] if total else []) + [""])


def main(src, excluded, patches, additions, out_md):
    am, kept, rm = load(src, excluded)
    md = [f"# Outcomes of the as-mined 13C records\n\nas-mined records: {len(am):,}; removed in stage 1: "
          f"{int(rm.sum()):,}\n"]
    fins = {}
    for corpus in ("published", "training"):
        fin, n_add = build(kept, patches, additions, corpus)
        fins[corpus] = fin
        cls, kinds = classify(am, fin)
        c = cls.value_counts()
        d = {k: int(c.get(k, 0)) for k in ORDER}
        d = dict(list(d.items())[:4] + [("added (enol forms of 1,3-dicarbonyls)", n_add)] + list(d.items())[4:])
        md += [table(f"{corpus} corpus: outcome per record ({len(fin) + n_add:,} records)", d),
               table(f"{corpus} corpus: structure corrections by kind",
                     dict(sorted(kinds.items(), key=lambda x: -x[1])))]
    p, t = fins["published"], fins["training"]
    both = p.index.intersection(t.index)
    diff = int(((p.loc[both, "cansmi"] != t.loc[both, "cansmi"]) |
                (p.loc[both, "shifts"].map(norm) != t.loc[both, "shifts"].map(norm))).sum())
    md.append(table("training -> published (final verification rounds)",
                    {"recovered (removed in training, kept in published)": len(p.index.difference(t.index)),
                     "further removed (kept in training, removed in published)": len(t.index.difference(p.index)),
                     "changed (kept in both, structure or list differs)": diff}, total=False))
    Path(out_md).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:6])
