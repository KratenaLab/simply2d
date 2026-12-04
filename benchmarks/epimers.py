"""Single-centre epimer benchmark (SI S9.1, Table S9.1): can a 13C predictor tell two epimers apart, in the right
direction?

Pairs (`pairs`): natural products of our curated natural-product database (the source of NP400) with the same
constitution that differ in exactly one stereocentre (CIP labels; every other centre and every double-bond geometry
identical), both with a complete per-atom 13C assignment from the original paper; one record per stereoisomer.
Scored (`evaluate`): pairs measured in the same solvent. Per pair, carbons assigned in both records (at least three),
aligned by the atom map A -> B:
  assignment  the true pairing of predictions with spectra has a strictly lower total absolute error than the swapped
              one: sum |pred_A - exp_A| + |pred_B - exp_B| < sum |pred_A - exp_B| + |pred_B - exp_A|
  direction   carbons with |exp_A - exp_B| >= 0.5 ppm: sign of pred_A - pred_B against exp_A - exp_B
  magnitude   least-squares slope through the origin of the predicted on the experimental differences (same carbons)
  epimeric C  the epimeric carbon itself (|Δexp| >= 0.5 ppm): sign agreement, median |Δpred| / |Δexp|
Subsets: all; epimeric carbon bears OH (3α/3β type); epimeric centre in a ring.

  python epimers.py pairs <natural-product database jsonl> <pairs.jsonl>
  python epimers.py evaluate <pairs.jsonl> <model>=<predictions.json> [...]
predictions.json: {smiles: {atom: ppm}} or {smiles: {"13C": {atom: ppm}}} (simply2d/predict.py writes the latter);
the molecules to predict are data/benchmarks_build/epimers/molecules.csv (smiles, solvent).
"""
import itertools
import json
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdCIPLabeler

RDLogger.DisableLog("rdApp.*")


def labels(m):
    rdCIPLabeler.AssignCIPLabels(m)
    c = {a.GetIdx(): a.GetProp("_CIPCode") for a in m.GetAtoms() if a.HasProp("_CIPCode")}
    b = {tuple(sorted((x.GetBeginAtomIdx(), x.GetEndAtomIdx()))): x.GetProp("_CIPCode") for x in m.GetBonds() if x.HasProp("_CIPCode")}
    return c, b


def shifts(r):
    """database 13C atom_idx are atom positions in compound.smiles_mapped -> index in compound.smiles by isomorphism"""
    mm = Chem.MolFromSmiles(r["compound"]["smiles_mapped"]); ms = Chem.MolFromSmiles(r["compound"]["smiles"])
    if mm is None or ms is None: return {}
    mt = mm.GetSubstructMatch(ms, useChirality=True) or mm.GetSubstructMatch(ms)      # mt[i_s] = i_m
    if len(mt) != ms.GetNumAtoms(): return {}
    inv = {i_m: i_s for i_s, i_m in enumerate(mt)}
    s = {}
    for e in r["c13"]:
        for i_m in e.get("atom_idx") or []:
            if i_m in inv: s[inv[i_m]] = e["shift"]
    return s


def find_pairs(db, out):
    recs = [json.loads(l) for l in open(db, encoding="utf8")]
    recs = [r for r in recs if (r.get("completeness") or {}).get("c13") == "full" and r.get("c13")]
    by = defaultdict(list)
    for r in recs: by[r["constitution_key"]].append(r)
    pairs, n_groups = [], 0
    for rs in by.values():
        if len({r["compound_key"] for r in rs}) < 2: continue
        n_groups += 1
        one = {}
        for r in rs: one.setdefault(r["compound_key"], r)              # one record per stereoisomer
        for ra, rb in itertools.combinations(one.values(), 2):
            ma, mb = Chem.MolFromSmiles(ra["compound"]["smiles"]), Chem.MolFromSmiles(rb["compound"]["smiles"])
            if ma is None or mb is None: continue
            ca, ba = labels(ma); cb, bb = labels(mb)
            if len(ca) != len(cb) or not ca: continue
            best = None
            for mt in mb.GetSubstructMatches(ma, useChirality=False, uniquify=False, maxMatches=2000):   # mt[i_a] = i_b
                diff = [i for i in ca if cb.get(mt[i]) != ca[i]]
                if len(diff) == 1:
                    bd = all(bb.get(tuple(sorted((mt[x], mt[y])))) == v for (x, y), v in ba.items())
                    if bd and set(mt[i] for i in ca) == set(cb):
                        best = (list(mt), diff[0]); break
            if not best: continue
            mt, epi = best
            sa, sb = shifts(ra), shifts(rb)
            if not sa or not sb: continue
            ea = ma.GetAtomWithIdx(epi)
            pairs.append(dict(a=ra["record_id"], b=rb["record_id"], smiles_a=ra["compound"]["smiles"], smiles_b=rb["compound"]["smiles"],
                              name_a=ra["compound"].get("name"), name_b=rb["compound"].get("name"),
                              solvent_a=ra["conditions"].get("solvent"), solvent_b=rb["conditions"].get("solvent"),
                              map_a_to_b=mt, epi_atom_a=epi, label_a=ca[epi], label_b=cb[mt[epi]], epi_element=ea.GetSymbol(),
                              epi_has_OH=any(n.GetSymbol() == "O" and n.GetTotalNumHs() == 1 for n in ea.GetNeighbors()),
                              epi_in_ring=ea.IsInRing(),
                              shifts_a={str(k): v for k, v in sa.items()}, shifts_b={str(k): v for k, v in sb.items()}))
    with open(out, "w", encoding="utf8") as fh:
        for p in pairs: fh.write(json.dumps(p) + "\n")
    print(f"{len(recs):,} complete records; {n_groups} constitutions with >= 2 stereoisomers; {len(pairs)} single-centre epimer pairs")
    print("same solvent:", sum(p["solvent_a"] == p["solvent_b"] for p in pairs), "| epimeric C-OH:", sum(p["epi_has_OH"] for p in pairs),
          "| in ring:", sum(p["epi_in_ring"] for p in pairs))


def per_pair(p, pred):
    pa, pb = pred.get(p["smiles_a"]), pred.get(p["smiles_b"])
    if not pa or not pb: return None
    ma = Chem.MolFromSmiles(p["smiles_a"]); mt = p["map_a_to_b"]
    ea, eb, xa, xb, ids = [], [], [], [], []
    for a in ma.GetAtoms():
        if a.GetSymbol() != "C": continue
        i, j = a.GetIdx(), mt[a.GetIdx()]
        if str(i) in p["shifts_a"] and str(j) in p["shifts_b"] and str(i) in pa and str(j) in pb:
            ea.append(p["shifts_a"][str(i)]); eb.append(p["shifts_b"][str(j)]); xa.append(pa[str(i)]); xb.append(pb[str(j)]); ids.append(i)
    if len(ea) < 3: return None
    ea, eb, xa, xb = map(np.array, (ea, eb, xa, xb))
    good = np.abs(xa - ea).sum() + np.abs(xb - eb).sum(); swap = np.abs(xa - eb).sum() + np.abs(xb - ea).sum()
    de, dp = ea - eb, xa - xb
    k = ids.index(p["epi_atom_a"]) if p["epi_atom_a"] in ids else None
    return dict(correct=good < swap, de=de, dp=dp, epi=(de[k], dp[k]) if k is not None else None,
                mae=(np.abs(xa - ea).mean() + np.abs(xb - eb).mean()) / 2)


def summary(rows, label):
    if not rows: return f"| {label} | 0 | | | | | | | |"
    corr = np.mean([r["correct"] for r in rows]) * 100
    de = np.concatenate([r["de"] for r in rows]); dp = np.concatenate([r["dp"] for r in rows]); big = np.abs(de) >= 0.5
    sign = np.mean(np.sign(dp[big]) == np.sign(de[big])) * 100
    slope = float((dp[big] * de[big]).sum() / (de[big] ** 2).sum())
    ep = [r["epi"] for r in rows if r["epi"] is not None and abs(r["epi"][0]) >= 0.5]
    esign = np.mean([np.sign(b) == np.sign(a) for a, b in ep]) * 100 if ep else float("nan")
    eratio = np.median([abs(b) / abs(a) for a, b in ep]) if ep else float("nan")
    mae = np.mean([r["mae"] for r in rows])
    return (f"| {label} | {len(rows)} | {mae:.2f} | {corr:.0f} % | {int(big.sum()):,} | {sign:.0f} % | {slope:.2f} | "
            f"{esign:.0f} % ({len(ep)}) | {eratio:.2f} |")


def evaluate(pairs, models):
    P = [json.loads(l) for l in open(pairs, encoding="utf8")]
    S = [p for p in P if p["solvent_a"] == p["solvent_b"]]
    print(f"{len(P)} pairs, {len(S)} in the same solvent (scored); epimeric C-OH {sum(p['epi_has_OH'] for p in S)}, "
          f"in a ring {sum(p['epi_in_ring'] for p in S)}\n")
    out = ["| model / subset | pairs | MAE (ppm) | pairs assigned correctly | carbons with |Δδ_exp| ≥ 0.5 ppm | sign right | "
           "slope Δδ_pred / Δδ_exp | epimeric C: sign right (n) | epimeric C: |Δδ_pred| / |Δδ_exp| (median) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, f in models:
        pred = {s: (v.get("13C", v) if isinstance(v, dict) else v) for s, v in json.load(open(f)).items() if not s.startswith("_")}
        R = [(p, per_pair(p, pred)) for p in S]; R = [(p, r) for p, r in R if r]
        for lab, sel in (("all", lambda p: True), ("C–OH epimers", lambda p: p["epi_has_OH"]),
                         ("centre in a ring", lambda p: p["epi_in_ring"])):
            out.append(summary([r for p, r in R if sel(p)], f"{name}, {lab}"))
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "pairs":
        find_pairs(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "evaluate":
        evaluate(sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]])
    else:
        sys.exit(__doc__)
