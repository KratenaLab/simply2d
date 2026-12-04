"""Convert competitor outputs to {smiles: {"<heavy atom index>": ppm}} (RDKit order of the given SMILES).

  sgnn    <rank csv from training/r0_sgnn_predict.py>  <smi> <out.json> <log>
          ranks (CanonicalRankAtoms breakTies=False on the SGNN 2022 label molecule, MolFromSmiles + RemoveHs)
          are expanded back to every carbon with that rank.
  cascade <cascade.json(l) from cascade1/run_cascade1.py> <smi> <out.json> <log>
  nmrnetpp <out.json from nmrnetpp/run_nmrnetpp.py bench> <smi> <out.json> <log> [<conformers.pkl>]
          molecules seen in training by every NMRNet++ fold ("_seen_by_all") are dropped and listed in the log.
"""
import json
import sys
from collections import Counter

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def main():
    mode, src, smi, out, logf = sys.argv[1:6]
    smis = [l.strip() for l in open(smi) if l.strip()]
    res, why = {}, {}
    extra = []
    if mode == "sgnn":
        df = pd.read_csv(src)
        g = {s: dict(zip(d["rank"], d.pred_ppm)) for s, d in df.groupby("cansmi")}
        for s in smis:
            if s not in g:
                why[s] = "not featurizable"
                continue
            m = Chem.RemoveHs(Chem.MolFromSmiles(s))
            assert m.GetNumAtoms() == Chem.MolFromSmiles(s).GetNumAtoms()
            rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
            d = {str(a.GetIdx()): round(float(g[s][rk[a.GetIdx()]]), 3)
                 for a in m.GetAtoms() if a.GetAtomicNum() == 6 and rk[a.GetIdx()] in g[s]}
            if d:
                res[s] = d
            else:
                why[s] = "no carbon predicted"
    elif mode == "cascade":
        recs = {}
        for l in open(src):
            if l.strip():
                r = json.loads(l)
                recs[r["smiles"]] = r
        for s in smis:
            r = recs.get(s)
            if r is None:
                why[s] = "not run"
            elif "status" in r:
                why[s] = r["status"][:80]
            elif not r["13C"]:
                why[s] = "no carbon predicted"
            else:
                res[s] = r["13C"]
    elif mode == "nmrnetpp":
        d = json.load(open(src))
        seen = set(d.pop("_seen_by_all", []))
        conf_flags = {}
        if len(sys.argv) > 6:
            import pickle
            conf_flags = {k: v["flag"] for k, v in pickle.load(open(sys.argv[6], "rb")).items()}
        folds = Counter()
        for s in smis:
            if s in seen:
                why[s] = "seen by all 5 folds (dropped)"
            elif s not in d:
                why[s] = "no conformer: " + conf_flags.get(s, "?")
            else:
                res[s] = d[s]["13C"]
                folds["5-fold mean" if d[s]["folds"] == "0|1|2|3|4" else "out-of-fold subset"] += 1
                if d[s]["flag"] != "ok":
                    extra.append(f"conformer flag {d[s]['flag']}: {s}")
        extra.insert(0, f"fold use among predicted: {dict(folds)}")
    json.dump(res, open(out, "w"), indent=0)
    with open(logf, "w") as f:
        f.write(f"{mode}: {len(smis)} structures, {len(res)} predicted, {len(why)} failed\n")
        f.write(f"carbons predicted: {sum(len(v) for v in res.values())}\n")
        for k, v in Counter(w.split(':')[0] if mode != 'cascade' else w.split(' ')[0] for w in why.values()).items():
            f.write(f"  {v} x {k}\n")
        for line in extra:
            f.write(line + "\n")
        for s, w in why.items():
            f.write(f"FAILED\t{w}\t{s}\n")
    print(open(logf).read()[:1500])


if __name__ == "__main__":
    main()
