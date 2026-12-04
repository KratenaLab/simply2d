"""Rule class "nitrile as isonitrile" (SI S1.4, Table S1.4, and the note below it): records drawn with an isocyanide
R-N+#C- whose compound is the nitrile R-C#N (or, on N, the cyanamide).

Input: detectors/better_isomer.py output (class `iso`: drawn isocyanide vs nitrile isomer, SGNN 2022 fits) and the
same SGNN predictions file. Four steps; nothing is edited before `merge`, which writes patch-list rows.

  triage   call per record: nitrile if the nitrile isomer fits better by > 1 ppm per line, isocyanide if worse by
           > 1, else undecided. A nitrile call is redrawn WITHOUT reading only when it wins by > 2 ppm per line and
           no guard fires:
             g_peak150  a line at 150-172 ppm that the nitrile's one-to-one assignment leaves unmatched or misses
                        by > 5 ppm (an isocyanide carbon the nitrile cannot explain)
             g_si_word  the paper's SI uses isocyanide / isonitrile / isocyano anywhere
             g_mixed    the same paper has records called isocyanide
             g_margin   the nitrile wins by <= 2 ppm
           action: redraw_nitrile | keep | read (undecided) | read_guard
  settle   for read / read_guard records with an SI: locate the record's list in the SI text, take the compound's
           name region (si_reading/si_text.segment) and look for the group's name.
             only "carbonitrile / nitrile / cyano" (not iso-, aceto-), spectra not favouring the isocyanide
               (delta >= -1)  -> nitrile
             only "isocyanide / isonitrile / isocyano", spectra not favouring the nitrile (delta <= 1) -> isocyanide
           -> verdicts/auto.csv (source auto_name)
  packets  reader packets (reader_briefs/isocyanide_nitrile.md) for the records still open: drawn and nitrile
           SMILES, both fits, the guards, the list and the SI excerpt ending at the list
  merge    lead review (verdicts/manual_*.csv) > second pass wrong_compound (verdicts/pass2_*.csv) > reader
           (verdicts/packet_*.csv) > name (verdicts/auto*.csv) > triage:
             nitrile -> structure_correction to the nitrile isomer      isocyanide -> no row
             fix (hand structure from the lead review) -> structure_correction
             other / mixed / unclear / wrong_compound -> drop_record
             redraw_nitrile, never read -> structure_correction (provenance nitrile_isocyanide_fit)
             read / read_guard, never read (no SI, list not located) -> drop_record (nitrile_isocyanide_undecided)
           -> isonitrile_patch_rows.csv, keyed (doi, cansmi) on the input records and pinned with match_shifts.
  reverse  the "vice versa" direction (an isocyanide drawn as a nitrile): a drawn nitrile with no line at 105-123
           ppm but a line at 150-172 ppm; every nitrile site is turned into the isocyanide in turn, and a site is
           redrawn when the isocyanide fits the record's list better by >= 1 ppm per line and reaches <= 2.5 ppm
           (assignment-free MAE, benchmarks/score.py, round-2 (final) model predictions from simply2d/predict.py)
           -> isocyanide_reverse_patch_rows.csv (isocyanide_drawn_as_nitrile)

  python isocyanide_nitrile.py triage  <isomer_scored.csv> <sgnn_preds.csv> <si_index.csv> <work_dir> [--text-cache D]
  python isocyanide_nitrile.py settle  <work_dir> <si_index.csv> [--text-cache D] [--workers 4]
  python isocyanide_nitrile.py packets <work_dir> <si_index.csv> [--text-cache D] [--per 120]
  python isocyanide_nitrile.py merge   <work_dir>
  python isocyanide_nitrile.py reverse <records.csv> <work_dir> [--predictions preds.json]
"""
import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from si_reading import si_text as T  # noqa: E402

NIT = re.compile(r"carbonitril|(?<!iso)(?<!aceto)nitrile|(?<!iso)cyano", re.I)
ISO = re.compile(r"isocyanide|isonitrile|isocyano", re.I)
SI_ISO_WORD = re.compile(r"isocyan|isonitril|isocyano", re.I)
GUARDS = ["g_peak150", "g_si_word", "g_mixed", "g_margin"]


# ------------------------------------------------------------------ triage
def unexplained_150(pred, shifts):
    pk = np.array([float(x) for x in str(shifts).split(";") if x])
    if pred is None or len(pk) == 0:
        return False
    C = np.abs(pred[:, None] - pk[None, :])
    r, c = linear_sum_assignment(C)
    err = np.full(len(pk), np.inf)
    err[c] = C[r, c]
    return bool((((pk > 150) & (pk < 172)) & (err > 5)).any())


def si_word_count(item):
    doi, files, cache = item
    text = "".join(T.to_text(p, cache) for p in files)
    return doi, (len(SI_ISO_WORD.findall(text)) if text else None)


def cmd_triage(a):
    s = pd.read_csv(a.scored)
    d = s[s.cls == "iso"].reset_index(drop=True).rename(
        columns={"cansmi": "smi", "alt": "nitrile_smi", "mae_drawn": "mae_iso", "mae_alt": "mae_nitrile"})
    pr = pd.read_csv(a.preds)
    pr = pr[pr.cansmi.isin(set(d.nitrile_smi))]
    P = {k: g.pred_ppm.values for k, g in pr.groupby("cansmi")}
    files = T.si_files(a.si_index)
    items = [(doi, files[doi.lower()], a.text_cache) for doi in sorted(set(d.doi)) if doi.lower() in files]
    with Pool(a.workers) as pool:
        words = dict(pool.map(si_word_count, items, chunksize=1))
    si_word = {k for k, v in words.items() if v}
    d["call"] = np.where(d.delta > 1, "nitrile", np.where(d.delta < -1, "isocyanide", "undecided"))
    iso_dois = set(d[d.call == "isocyanide"].doi)
    d["g_peak150"] = [unexplained_150(P.get(n), sh) if c == "nitrile" else False
                      for n, sh, c in zip(d.nitrile_smi, d.shifts, d.call)]
    d["g_si_word"] = d.doi.isin(si_word) & (d.call == "nitrile")
    d["g_mixed"] = d.doi.isin(iso_dois) & (d.call == "nitrile")
    d["g_margin"] = (d.call == "nitrile") & (d.delta <= 2)
    g = d[GUARDS].any(axis=1)
    d["action"] = np.select([d.call == "isocyanide", d.call == "undecided", g],
                            ["keep", "read", "read_guard"], "redraw_nitrile")
    d["si_on_disk"] = d.doi.str.lower().isin(files)
    d["rid"] = d.index
    a.work_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.work_dir / "iso_triage.csv", index=False)
    print(d.call.value_counts().to_string(), "\n")
    print(d.action.value_counts().to_string(), "\n")
    n = d[d.call == "nitrile"]
    for c in GUARDS:
        print(f"  guard {c:10s}: {int(n[c].sum()):5d} nitrile-call records")
    sw = pd.Series(words)
    print(f"papers with an SI on disk {len(sw)}; SI uses isocyan* {int((sw > 0).sum())}")


# ------------------------------------------------------------------ settle
def settle_work(item):
    doi, recs, files, cache = item
    texts = [T.to_text(p, cache) for p in files]
    out = []
    for r in recs:
        seg = None
        for t in texts:
            loc = T.locate(t, r["shifts"])
            if loc:
                seg = T.segment(t, loc[0])
                break
        if seg is None:
            continue
        seg1 = T.flat_name_region(seg)
        seg1 = re.sub(r"benzonitrile(?= \()", "", seg1)    # the solvent "benzonitrile (2 mL)"
        n, i = NIT.findall(seg1), ISO.findall(seg1)
        v = None
        if n and not i and r["delta"] >= -1:
            v = "nitrile"
        elif i and not n and r["delta"] <= 1:
            v = "isocyanide"
        if v:
            m = (NIT if v == "nitrile" else ISO).search(seg1)
            out.append((r["rid"], v, "auto_name", seg1[max(0, m.start() - 90): m.end() + 40]))
    return out


def handled(work):
    """rids that already have a verdict or sit in a packet"""
    done = set()
    for f in (work / "verdicts").glob("*.csv"):
        done |= set(pd.read_csv(f).rid)
    for f in (work / "packets").glob("packet_*.md"):
        done |= {int(x) for x in re.findall(r"^### rid (\d+)", f.read_text(encoding="utf-8"), re.M)}
    return done


def cmd_settle(a):
    tri = pd.read_csv(a.work_dir / "iso_triage.csv")
    rd = tri[tri.action.isin(["read", "read_guard"])]
    rd = rd[~rd.rid.isin(handled(a.work_dir))]
    files = T.si_files(a.si_index)
    items = [(doi, g.to_dict("records"), files[doi.lower()], a.text_cache)
             for doi, g in rd.groupby("doi") if doi.lower() in files]
    with Pool(a.workers) as pool:
        res = [x for chunk in pool.map(settle_work, items, chunksize=1) for x in chunk]
    v = pd.DataFrame(res, columns=["rid", "verdict", "source", "evidence"])
    V = a.work_dir / "verdicts"
    V.mkdir(exist_ok=True)
    k = len(list(V.glob("auto*.csv")))
    v.to_csv(V / f"auto{'' if k == 0 else k + 1}.csv", index=False)
    print(f"reader records {len(rd)}; settled by name: {len(v)}  "
          f"({(v.verdict == 'nitrile').sum()} nitrile, {(v.verdict == 'isocyanide').sum()} isocyanide)")
    j = rd.merge(v, on="rid")
    if len(j):
        print(pd.crosstab(j.action, j.verdict).to_string())


# ------------------------------------------------------------------ packets
def packet_work(item):
    doi, recs, files, cache = item
    texts = [T.to_text(p, cache) for p in files]
    out = []
    for r in recs:
        ex = None
        for t in texts:
            loc = T.locate(t, r["shifts"])
            if loc:
                ex = T.excerpt(t, loc)
                break
        out.append((r, ex))
    return doi, out


def cmd_packets(a):
    OUT = a.work_dir / "packets"
    OUT.mkdir(exist_ok=True)
    tri = pd.read_csv(a.work_dir / "iso_triage.csv")
    rd = tri[tri.action.isin(["read", "read_guard"])]
    rd = rd[~rd.rid.isin(handled(a.work_dir))]
    files = T.si_files(a.si_index)
    items, no_si = [], []
    for doi, g in rd.groupby("doi"):
        fs = files.get(doi.lower())
        if not fs:
            no_si += g.rid.tolist()
            continue
        items.append((doi, g.to_dict("records"), fs, a.text_cache))
    with Pool(a.workers) as pool:
        res = pool.map(packet_work, items, chunksize=1)
    blocks, unloc = [], []
    for doi, out in res:
        for r, ex in out:
            if ex is None:
                unloc.append(r["rid"])
                continue
            guards = ",".join(c[2:] for c in GUARDS if r[c]) or "-"
            blocks.append((doi, f"""### rid {r['rid']}  |  doi {doi}
- drawn (NMRexp):  `{r['smi']}`
- nitrile isomer:  `{r['nitrile_smi']}`
- spectra fit: drawn {r['mae_iso']:.2f} ppm, nitrile {r['mae_nitrile']:.2f} ppm; call {r['call']}; guards {guards}
- 13C peaks: {str(r['shifts']).replace(';', ', ')}

SI excerpt (ends at this compound's 13C list):
```
{ex.strip()}
```
"""))
    pk, cur, n, last = [], [], 0, None
    for doi, b in blocks:          # a DOI's records stay together
        if n >= a.per and doi != last:
            pk.append(cur)
            cur, n = [], 0
        cur.append(b)
        n += 1
        last = doi
    if cur:
        pk.append(cur)
    start = len(list(OUT.glob("packet_*.md")))
    for i, p in enumerate(pk):
        (OUT / f"packet_{start + i:03d}.md").write_text("\n".join(p), encoding="utf-8")
    pd.DataFrame({"rid": no_si + unloc, "why": ["no SI"] * len(no_si) + ["list not located"] * len(unloc)}) \
        .to_csv(OUT / "unlocated.csv", index=False)
    print(f"packed {len(blocks)} records in {len(pk)} packets; no SI {len(no_si)}; list not located {len(unloc)}")


# ------------------------------------------------------------------ merge
def _cat(V, pattern, cols):
    fs = sorted(V.glob(pattern))
    return pd.concat([pd.read_csv(f, dtype={"fix_smiles": str}) for f in fs]) if fs else pd.DataFrame(columns=cols)


def final_verdict(r):
    if isinstance(r.v_man, str):
        return r.v_man, "lead_review", r.ev_man
    if isinstance(r.ev_pass2, str):
        return "wrong_compound", "reader_pass2", r.ev_pass2
    if isinstance(r.v_reader, str):
        return r.v_reader, "reader", r.ev_reader
    if isinstance(r.v_auto, str):
        return r.v_auto, "auto_name", r.ev_auto
    if r.action == "redraw_nitrile":
        return "nitrile", "spectra", f"nitrile isomer fits {r.mae_nitrile:.2f} vs drawn {r.mae_iso:.2f} ppm"
    if r.action == "keep":
        return "isocyanide", "spectra", f"drawn fits {r.mae_iso:.2f} vs nitrile {r.mae_nitrile:.2f} ppm"
    return "no_evidence", "none", "SI not obtained or 13C list not located"


def cmd_merge(a):
    V = a.work_dir / "verdicts"
    t = pd.read_csv(a.work_dir / "iso_triage.csv")
    reader = _cat(V, "packet_*.csv", ["rid", "verdict", "evidence"])
    auto = _cat(V, "auto*.csv", ["rid", "verdict", "evidence"])
    p2 = _cat(V, "pass2_*.csv", ["rid", "check", "evidence"])
    man = _cat(V, "manual_*.csv", ["rid", "verdict", "evidence", "fix_smiles"])
    assert not reader.rid.duplicated().any(), "a rid has two reader verdicts"
    assert not man.rid.duplicated().any()
    reader["verdict"] = reader.verdict.astype(str).str.strip().str.lower()
    t = t.merge(reader[["rid", "verdict", "evidence"]].rename(columns={"verdict": "v_reader", "evidence": "ev_reader"}),
                on="rid", how="left")
    t = t.merge(auto.drop_duplicates("rid")[["rid", "verdict", "evidence"]]
                .rename(columns={"verdict": "v_auto", "evidence": "ev_auto"}), on="rid", how="left")
    t = t.merge(p2[p2.check.astype(str).str.strip() == "wrong_compound"][["rid", "evidence"]]
                .rename(columns={"evidence": "ev_pass2"}), on="rid", how="left")
    if "fix_smiles" not in man:
        man["fix_smiles"] = None
    t = t.merge(man[["rid", "verdict", "evidence", "fix_smiles"]].rename(columns={"verdict": "v_man", "evidence": "ev_man"}),
                on="rid", how="left")
    t[["final", "source", "evidence"]] = t.apply(lambda r: pd.Series(final_verdict(r)), axis=1)
    rows = []
    for r in t.itertuples():
        if r.final == "isocyanide":
            continue
        base = dict(doi=r.doi, cansmi=r.smi, provenance={"reader": "nitrile_isocyanide_si_read", "reader_pass2": "nitrile_isocyanide_si_read", "lead_review": "nitrile_isocyanide_si_read", "auto_name": "nitrile_isocyanide_si_name", "spectra": "nitrile_isocyanide_fit", "none": "nitrile_isocyanide_undecided"}[r.source],
                    verified_by="reader" if r.source.startswith("reader") else "script", match_shifts=str(r.shifts))
        if r.final == "nitrile":
            rows.append(dict(base, action="structure_correction", value=r.nitrile_smi,
                             reason=f"cyano group extracted N-bound (drawn as isocyanide); {str(r.evidence)[:160]}"))
        elif r.final == "fix":
            rows.append(dict(base, action="structure_correction", value=r.fix_smiles,
                             reason=f"isocyano and cyano groups swapped by the extraction; {str(r.evidence)[:160]}"))
        else:
            rows.append(dict(base, action="drop_record", value="",
                             reason=f"isonitrile pass: {r.final}; {str(r.evidence)[:160]}"))
    out = pd.DataFrame(rows, columns=["doi", "cansmi", "action", "value", "provenance", "reason", "verified_by",
                                      "match_shifts"])
    out.to_csv(a.work_dir / "isonitrile_patch_rows.csv", index=False)
    t.to_csv(a.work_dir / "iso_final.csv", index=False)
    print("final verdict by source:\n" + pd.crosstab(t.final, t.source, margins=True).to_string())
    print("\npatch rows:\n" + out.groupby(["provenance", "action"]).size().to_string())
    print(f"kept as isocyanide (no row): {(t.final == 'isocyanide').sum()}")


# ------------------------------------------------------------------ reverse direction
def reverse_candidates(rec):
    """drawn nitrile, no line at 105-123 ppm, a line at 150-172 ppm -> one isocyanide isomer per nitrile site"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    nit_any = Chem.MolFromSmarts("[CX2;!$([C-])]#[NX1]")
    nit = Chem.MolFromSmarts("[CX4,c,C;!$([C-])]-[CX2:1]#[NX1:2]")
    jobs = []
    for d, s_, sh in zip(rec.doi, rec.cansmi, rec.shifts):
        if "#N" not in str(s_) and "N#" not in str(s_):
            continue
        v = np.array([float(x) for x in str(sh).split(";") if x.strip()])
        m = Chem.MolFromSmiles(s_)
        if m is None or not m.HasSubstructMatch(nit_any):
            continue
        if ((v >= 105) & (v <= 123)).any() or not ((v >= 150) & (v <= 172)).any():
            continue
        for r, cc, nn in m.GetSubstructMatches(nit):
            rw = Chem.RWMol(m)   # swap the two element types in place, so the chiral tag of r stays valid
            rw.GetAtomWithIdx(cc).SetAtomicNum(7)
            rw.GetAtomWithIdx(cc).SetFormalCharge(1)
            rw.GetAtomWithIdx(nn).SetAtomicNum(6)
            rw.GetAtomWithIdx(nn).SetFormalCharge(-1)
            try:
                x = rw.GetMol()
                Chem.SanitizeMol(x)
                jobs.append((d, s_, sh, Chem.MolToSmiles(x)))
            except Exception:
                pass
    return pd.DataFrame(jobs, columns=["doi", "cansmi", "shifts", "alt"])


def cmd_reverse(a):
    rec = pd.read_csv(a.records, usecols=["doi", "cansmi", "shifts"], dtype=str)
    J = reverse_candidates(rec)
    a.work_dir.mkdir(parents=True, exist_ok=True)
    if not a.predictions:
        pd.concat([J[["doi", "cansmi", "shifts"]], J[["doi", "alt", "shifts"]].rename(columns={"alt": "cansmi"})]) \
            .drop_duplicates("cansmi").to_csv(a.work_dir / "reverse_structures.csv", index=False)
        print(f"reverse candidates: {len(J):,} (records {J[['doi', 'cansmi', 'shifts']].drop_duplicates().shape[0]:,}); "
              f"structures to predict -> reverse_structures.csv")
        return
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from score import parse_lines, score_c13
    P = {k: {int(i): float(x) for i, x in v.get("13C", {}).items()} for k, v in json.load(open(a.predictions)).items()}
    sc = lambda smi, sh: score_c13(smi, parse_lines(sh), P[smi]) if smi in P else np.nan
    J["mae_drawn"] = [sc(s_, sh) for s_, sh in zip(J.cansmi, J.shifts)]
    J["mae_alt"] = [sc(s_, sh) for s_, sh in zip(J.alt, J.shifts)]
    J["gain"] = J.mae_drawn - J.mae_alt
    J["propose"] = (J.gain >= 1.0) & (J.mae_alt <= 2.5)
    J.to_csv(a.work_dir / "reverse_scored.csv", index=False)
    p = J[J.propose].sort_values("gain", ascending=False).drop_duplicates(["doi", "cansmi", "shifts"])
    rows = [dict(doi=r.doi, cansmi=r.cansmi, action="structure_correction", value=r.alt,
                 provenance="isocyanide_drawn_as_nitrile",
                 reason=f"isocyanide drawn as nitrile (reverse direction); assignment-free MAE drawn {r.mae_drawn:.2f} -> "
                        f"{r.mae_alt:.2f} ppm against the record's own list", verified_by="rule", match_shifts=r.shifts)
            for r in p.itertuples()]
    pd.DataFrame(rows).to_csv(a.work_dir / "isocyanide_reverse_patch_rows.csv", index=False)
    print(f"reverse candidates {len(J):,}; proposed {len(p):,} records in {p.doi.nunique():,} papers")


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="step", required=True)
    r = s.add_parser("reverse")
    r.add_argument("records", type=Path)
    r.add_argument("work_dir", type=Path)
    r.add_argument("--predictions", type=Path, help="simply2d/predict.py JSON of the round-2 model for "
                                                    "reverse_structures.csv (without it: write that file and stop)")
    x = s.add_parser("triage")
    x.add_argument("scored", type=Path)
    x.add_argument("preds", type=Path)
    x.add_argument("si_index", type=Path)
    x.add_argument("work_dir", type=Path)
    for k in ("settle", "packets"):
        y = s.add_parser(k)
        y.add_argument("work_dir", type=Path)
        y.add_argument("si_index", type=Path)
        if k == "packets":
            y.add_argument("--per", type=int, default=120)
    for y in (x, s.choices["settle"], s.choices["packets"]):
        y.add_argument("--text-cache", type=Path, default=Path("si_text_cache"))
        y.add_argument("--workers", type=int, default=4)
    m = s.add_parser("merge")
    m.add_argument("work_dir", type=Path)
    a = ap.parse_args()
    dict(triage=cmd_triage, settle=cmd_settle, packets=cmd_packets, merge=cmd_merge, reverse=cmd_reverse)[a.step](a)


if __name__ == "__main__":
    main()
