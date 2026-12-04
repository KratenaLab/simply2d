"""Rule class "other attachment-atom swaps" (SI S1.4, Table S1.4): an ambidentate group drawn bonded through the wrong
atom: SCN <-> NCS, nitro <-> nitrite, isocyanate (incl. isocyanides drawn as isocyanates); Se read as S and similar
findings come back from the readers as hand structures.

Input: detectors/better_isomer.py output (classes ncs, scn, nitrite, nco). Records the spectra call `drawn` are left
alone, except nco, which is always read (isocyanides drawn as isocyanates).

  settle   locate the record's list in its SI, take the compound's name region and look for the names of the
           drawn group and of its isomer:
             ncs      drawn isothiocyanat* / isothiocyano      isomer thiocyanat* / thiocyano (not iso-)
             scn      the reverse
             nco      drawn isocyanat*                         isomer cyanat* (not iso-, thio-)
             nitrite  drawn nitrit*                            isomer nitro (not nitrogen, nitrous, nitrosat, nitrosyl)
           only the drawn name and delta <= 1 -> drawn; only the isomer name and delta >= -1 -> alt
           (nitrite `alt` by name is not accepted: a nitrate is possible, a reader decides)
           -> verdicts/auto.csv, located.csv
  packets  reader packets (reader_briefs/attachment_swap.md) for the records still open
  merge    lead review (verdicts/manual_*.csv) > reader (verdicts/packet_*.csv) > name (verdicts/auto.csv):
             drawn -> no row; isomer / alt -> structure_correction to the swapped isomer
             other / mixed with a reader structure (fix_smiles, RDKit-valid) -> structure_correction
             other / mixed without, unclear, wrong_compound -> drop_record
             never read (no SI / list not located) -> drop_record (attachment_swap_undecided)
           -> attach_swap_patch_rows.csv (keyed on the input records, pinned with match_shifts). Records that also
           carry a row of the isonitrile pass (same doi + list) are listed for a hand merge instead.

  python attachment_swap.py settle  <isomer_scored.csv> <si_index.csv> <work_dir> [--text-cache D]
  python attachment_swap.py packets <work_dir> <si_index.csv> [--text-cache D] [--per 110]
  python attachment_swap.py merge   <work_dir> [--isonitrile-rows isonitrile_patch_rows.csv]
"""
import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from si_reading import si_text as T  # noqa: E402

RDLogger.DisableLog("rdApp.*")
W = {"ncs": (r"isothiocyanat|isothiocyano", r"(?<!iso)thiocyanat|(?<!iso)thiocyano"),
     "scn": (r"(?<!iso)thiocyanat|(?<!iso)thiocyano", r"isothiocyanat|isothiocyano"),
     "nco": (r"isocyanat", r"(?<!iso)(?<!thio)cyanat"),
     "nitrite": (r"nitrit", r"nitro(?!gen|us|sat|syl)")}
W = {k: (re.compile(a, re.I), re.compile(b, re.I)) for k, (a, b) in W.items()}
NAME = {"ncs": ("isothiocyanate R-N=C=S", "thiocyanate R-S-C#N"),
        "scn": ("thiocyanate R-S-C#N", "isothiocyanate R-N=C=S"),
        "nco": ("isocyanate R-N=C=O", "cyanate R-O-C#N"),
        "nitrite": ("nitrite R-O-N=O", "nitro R-NO2")}


def load(scored):
    d = pd.read_csv(scored)
    d = d[d.cls != "iso"].reset_index(drop=True)
    d["rid"] = d.index
    return d


def open_set(d):
    """records that need evidence: the spectra did not call `drawn`; nco always"""
    return d[(d.call != "drawn") | (d.cls == "nco")]


def settle_work(item):
    doi, recs, files, cache = item
    texts = [T.to_text(p, cache) for p in files]
    out, loc = [], []
    for r in recs:
        seg = None
        for t in texts:
            sp = T.locate(t, r["shifts"])
            if sp:
                seg = T.segment(t, sp[0])
                break
        loc.append((r["rid"], doi, int(seg is not None)))
        if seg is None:
            continue
        seg = T.flat_name_region(seg)
        wd, wa = W[r["cls"]]
        dn, an = wd.findall(seg), wa.findall(seg)
        v = None
        if dn and not an and r["delta"] <= 1:
            v = "drawn"
        elif an and not dn and r["delta"] >= -1:
            v = "alt"
        if v:
            m = (wd if v == "drawn" else wa).search(seg)
            out.append((r["rid"], v, "auto_name", seg[max(0, m.start() - 90): m.end() + 40]))
    return out, loc


def cmd_settle(a):
    d = load(a.scored)
    a.work_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.work_dir / "swap_scored.csv", index=False)
    rd = d[d.call != "drawn"]
    files = T.si_files(a.si_index)
    items, no_si = [], []
    for doi, g in rd.groupby("doi"):
        fs = files.get(doi.lower())
        if not fs:
            no_si += g.rid.tolist()
            continue
        items.append((doi, g.to_dict("records"), fs, a.text_cache))
    with Pool(a.workers) as pool:
        res = pool.map(settle_work, items, chunksize=1)
    v = pd.DataFrame([x for o, _ in res for x in o], columns=["rid", "verdict", "source", "evidence"])
    loc = pd.DataFrame([x for _, l in res for x in l], columns=["rid", "doi", "located"])
    loc = pd.concat([loc, pd.DataFrame({"rid": no_si, "doi": d.loc[no_si, "doi"], "located": -1})])
    (a.work_dir / "verdicts").mkdir(exist_ok=True)
    v.to_csv(a.work_dir / "verdicts/auto.csv", index=False)
    loc.to_csv(a.work_dir / "located.csv", index=False)
    print(f"records needing evidence {len(rd)} in {rd.doi.nunique()} papers; with SI {len(rd) - len(no_si)}"
          f"; list located {(loc.located == 1).sum()}; settled by name {len(v)}")
    j = rd.merge(v, on="rid")
    if len(j):
        print(pd.crosstab([j.cls, j.call], j.verdict).to_string())


def handled(work, d):
    nitrite = set(d[d.cls == "nitrite"].rid)
    done = set()
    for f in (work / "verdicts").glob("*.csv"):
        v = pd.read_csv(f)
        if f.name == "auto.csv":
            v = v[~((v.verdict == "alt") & v.rid.isin(nitrite))]
        done |= set(v.rid)
    for f in (work / "packets").glob("packet_*.md"):
        done |= {int(x) for x in re.findall(r"^### rid (\d+)", f.read_text(encoding="utf-8"), re.M)}
    return done


def packet_work(item):
    doi, recs, files, cache = item
    texts = [T.to_text(p, cache) for p in files]
    out = []
    for r in recs:
        for t in texts:
            sp = T.locate(t, r["shifts"])
            if sp:
                out.append((r, T.excerpt(t, sp)))
                break
    return out


def cmd_packets(a):
    OUT = a.work_dir / "packets"
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(a.work_dir / "swap_scored.csv")
    rd = open_set(d)
    rd = rd[~rd.rid.isin(handled(a.work_dir, d))]
    files = T.si_files(a.si_index)
    items = [(doi, g.to_dict("records"), files[doi.lower()], a.text_cache)
             for doi, g in rd.groupby("doi") if doi.lower() in files]
    with Pool(a.workers) as pool:
        res = [x for o in pool.map(packet_work, items, chunksize=1) for x in o]
    res.sort(key=lambda x: (x[0]["doi"], x[0]["rid"]))
    blocks = []
    for r, ex in res:
        dn, an = NAME[r["cls"]]
        blocks.append(f"""### rid {r['rid']}  |  doi {r['doi']}  |  class {r['cls']}
drawn  ({dn}): `{r['cansmi']}`
isomer ({an}): `{r['alt']}`
SGNN fit MAE: drawn {r['mae_drawn']:.2f} / isomer {r['mae_alt']:.2f} ppm
peaks: {r['shifts']}

```
{ex}
```
""")
    k0 = len(list(OUT.glob("packet_*.md")))
    for i in range(0, len(blocks), a.per):
        (OUT / f"packet_{k0 + i // a.per:03d}.md").write_text("\n".join(blocks[i:i + a.per]), encoding="utf-8")
    print(f"records to read {len(rd)}; packed {len(blocks)}; not located / no SI {len(rd) - len(blocks)}")


def _cat(V, pattern):
    fs = sorted(V.glob(pattern))
    return pd.concat([pd.read_csv(f, dtype={"fix_smiles": str}) for f in fs]) if fs else pd.DataFrame(
        columns=["rid", "verdict", "evidence", "fix_smiles"])


def canon(s):
    if not isinstance(s, str) or not s.strip():
        return None
    m = Chem.MolFromSmiles(s.strip())
    return Chem.MolToSmiles(m) if m is not None else "INVALID"


def cmd_merge(a):
    V = a.work_dir / "verdicts"
    d = pd.read_csv(a.work_dir / "swap_scored.csv")
    d = open_set(d).copy()
    reader, auto, man = _cat(V, "packet_*.csv"), _cat(V, "auto.csv"), _cat(V, "manual_*.csv")
    for x in (reader, man):
        assert not x.rid.duplicated().any(), "a rid has two verdicts"
        x["verdict"] = x.verdict.astype(str).str.strip().str.lower()
    auto = auto[~((auto.verdict == "alt") & auto.rid.isin(d[d.cls == "nitrite"].rid))]
    for x in (reader, auto, man):
        if "fix_smiles" not in x:
            x["fix_smiles"] = None

    def pick(src, name):
        return src[["rid", "verdict", "evidence", "fix_smiles"]].rename(
            columns={c: f"{c}_{name}" for c in ["verdict", "evidence", "fix_smiles"]})

    t = d.merge(pick(man, "man"), on="rid", how="left").merge(pick(reader, "rd"), on="rid", how="left") \
         .merge(pick(auto, "auto"), on="rid", how="left")

    def final(r):
        for k, src in (("man", "lead_review"), ("rd", "reader"), ("auto", "auto_name")):
            v = r[f"verdict_{k}"]
            if isinstance(v, str):
                return pd.Series([{"alt": "isomer"}.get(v, v), src, r[f"evidence_{k}"], r[f"fix_smiles_{k}"]])
        if r["call"] == "drawn":     # nco read for isocyanides; unread ones stay as the spectra called them
            return pd.Series(["drawn", "spectra", "not read; spectra favour the drawn isocyanate", None])
        return pd.Series(["no_evidence", "none", "SI not obtained or 13C list not located", None])

    t[["final", "source", "evidence", "fix"]] = t.apply(final, axis=1)
    t["fix"] = t.fix.map(canon)
    iso_keys = set()
    if a.isonitrile_rows and Path(a.isonitrile_rows).exists():
        iso = pd.read_csv(a.isonitrile_rows)
        iso_keys = set(zip(iso.doi, iso.match_shifts.astype(str)))
    rows, review = [], []
    for r in t.itertuples():
        if r.final == "drawn":
            continue
        if (r.doi, str(r.shifts)) in iso_keys:
            review.append((r.rid, r.doi, r.cls, r.cansmi, r.final, "also has an isonitrile-pass row: combine by hand"))
            continue
        base = dict(doi=r.doi, cansmi=r.cansmi, provenance={"reader": "attachment_swap_si_read", "lead_review": "attachment_swap_si_read", "auto_name": "attachment_swap_si_name", "none": "attachment_swap_undecided"}[r.source],
                    verified_by="reader" if r.source == "reader" else ("expert" if r.source == "lead_review" else "script"),
                    match_shifts=str(r.shifts))
        ev = str(r.evidence)[:160]
        if r.final == "isomer":
            rows.append(dict(base, action="structure_correction", value=r.alt,
                             reason=f"{r.cls}: group extracted bonded through the wrong atom; {ev}"))
        elif r.final in ("other", "mixed") and r.fix and r.fix != "INVALID":
            rows.append(dict(base, action="structure_correction", value=r.fix,
                             reason=f"{r.cls} pass, {r.final}: structure misdrawn; {ev}"))
        else:
            rows.append(dict(base, action="drop_record", value="", reason=f"{r.cls} pass: {r.final}; {ev}"))
    out = pd.DataFrame(rows, columns=["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by",
                                      "match_shifts"])
    out.to_csv(a.work_dir / "attach_swap_patch_rows.csv", index=False)
    pd.DataFrame(review, columns=["rid", "doi", "cls", "drawn", "final", "why"]).to_csv(
        a.work_dir / "attach_swap_hand_merge.csv", index=False)
    t.to_csv(a.work_dir / "swap_final.csv", index=False)
    print("final verdict by class:\n" + pd.crosstab(t.final, t.cls, margins=True).to_string())
    print("\npatch rows:\n" + out.groupby(["provenance", "action"]).size().to_string())


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="step", required=True)
    x = s.add_parser("settle")
    x.add_argument("scored", type=Path)
    x.add_argument("si_index", type=Path)
    x.add_argument("work_dir", type=Path)
    y = s.add_parser("packets")
    y.add_argument("work_dir", type=Path)
    y.add_argument("si_index", type=Path)
    y.add_argument("--per", type=int, default=110)
    for z in (x, y):
        z.add_argument("--text-cache", type=Path, default=Path("si_text_cache"))
        z.add_argument("--workers", type=int, default=4)
    m = s.add_parser("merge")
    m.add_argument("work_dir", type=Path)
    m.add_argument("--isonitrile-rows")
    a = ap.parse_args()
    dict(settle=cmd_settle, packets=cmd_packets, merge=cmd_merge)[a.step](a)


if __name__ == "__main__":
    main()
