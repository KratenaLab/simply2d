"""Stage 2: apply the patch list to the stage-1 13C records -> NMRexp-C (SI S1.1, S1.3).

The patch list (patch_list_13c.csv) has one row per record and action, keyed by (doi, as-mined cansmi), each with its
provenance, reason and verifier:
  structure_correction  value = the corrected SMILES; the list is kept
  repair_peaks          value = a ';'-separated list that replaces the record's list (must name exactly one record)
  remove_peak           value = a line to remove (within --tol ppm)
  add_peak              value = a line to add (provenance `from_paper`: printed in the SI; `reconstructed`: an estimate,
                        flagged in --emit-flags and excluded from anchors and evaluation)
  drop_record           the record is removed
A key can name several records of one paper (the same compound mined twice). The optional column match_shifts pins a
row to the record whose as-mined list it matches (within --pin-tol ppm); a list-replacing row on an unpinned key with
several different lists is withheld and reported in --report-keys. Rows are applied in file order. Order rules: a row
whose key's records were structure-corrected by an earlier row no longer reaches them (a removal must precede the
correction it overrides); a line edit (remove_peak, add_peak) on a record an earlier row removed is skipped, while
repair_peaks on such a record restores it with the repaired list; a pinned list edit matches its record within
0.051 ppm (the pin is that record's own list), other pinned rows within --pin-tol. n_c_atoms and n_c_envs are
carried over from the input record (recompute them from cansmi after a structure correction). The column `stage`
selects the corpus: published = NMRexp-C as released
(stages both + review), training = the corpus the models were trained on (stages both + training).
The additions file (additions_13c.csv) holds whole records for compounds without a record (the enol forms of
1,3-dicarbonyls); derived fields are recomputed, and a key that already has a record is refused. Records whose lines
were read off a plotted spectrum are listed in --emit-record-flags.

  python apply_patches.py --records stage1.csv --patches patch_list_13c.csv --additions additions_13c.csv
                          --corpus published --out nmrexp_c_13c.csv
  python apply_patches.py --selftest
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

KETONE = Chem.MolFromSmarts("[CX3](=O)([CX4])[CX4]")
SOLVENTS = {"CDCL3": 77.16, "DMSO": 39.52, "CD3OD": 49.00, "CD2CL2": 53.84}


PLOT_PROVENANCE = {"plotted_spectrum_read"}


WHOLESALE = {"repair_peaks"}

ACTIONS = {"remove_peak", "add_peak", "drop_record", "structure_correction",
           "repair_peaks"}


SOLVENT_CENTRES = {"CDCL3": 77.16, "DMSO": 39.52, "CD3OD": 49.00,
                   "CD2CL2": 53.84, "C6D6": 128.06, "CD3CN": 118.26,
                   "ACETONE": 29.84, "THF": 67.21}


def parse(s):
    return [float(x) for x in str(s).split(";") if x != ""]


def list_gap(a, b):
    """Symmetric worst nearest-neighbour distance between two lists (0 for identical lists)."""
    if not a or not b:
        return float("inf")
    A, B = np.array(a), np.array(b)
    return float(max(np.abs(A[:, None] - B[None, :]).min(axis=1).max(),
                     np.abs(B[:, None] - A[None, :]).min(axis=1).max()))


def apply_patch_list(df, rp, tol=0.05, pin_tol=1.0):
    """Apply the patch-list rows `rp` to the records `df` in memory; returns the records and statistics."""
    key = df["doi"].astype(str) + "||" + df["cansmi"].astype(str)
    idx_of = {}
    for i, k in enumerate(key):
        idx_of.setdefault(k, []).append(i)

    shifts = [parse(s) for s in df["shifts"]]
    shifts0 = [list(s) for s in shifts]
    smiles = df["cansmi"].tolist()
    st = dict(add=0, rm=0, miss=0, fix=0, repair=0, repair_noop=0)
    recon = []
    noop = []
    ambiguous = []
    withheld = []
    plot_records = []
    has_pin = "match_shifts" in rp.columns


    corrected = set()
    order = ([r for r in rp.itertuples(index=False)
              if r.action == "structure_correction"] +
             [r for r in rp.itertuples(index=False)
              if r.action != "structure_correction"])
    for r in order:
        k = f"{r.doi}||{r.cansmi}"
        cands = idx_of.get(k, [])
        rows = [j for j in cands if j not in corrected]
        if not rows and len(cands) == 1 and r.action in ("remove_peak", "add_peak", "repair_peaks"):
            rows = cands


        if len(cands) > 1 and has_pin and str(getattr(r, "match_shifts", "")) not in ("", "nan"):
            want = parse(r.match_shifts)
            if r.action in ("remove_peak", "add_peak", "repair_peaks"):
                hit = [j for j in cands if shifts[j] is not None and list_gap(want, shifts0[j]) <= 0.051]
                if hit:
                    rows = hit
            elif len(rows) == 1 and list_gap(want, shifts0[rows[0]]) > pin_tol:
                rows = []
        if not rows:
            st["miss"] += 1
            continue
        if not rows:
            st["miss"] += 1
            continue

        one_spectrum = False
        if len(rows) > 1:
            pin = getattr(r, "match_shifts", None) if has_pin else None
            if pin is not None and str(pin) not in ("", "nan"):
                want = parse(pin)
                scored = [(list_gap(want, shifts0[j]), j) for j in rows]
                scored.sort()
                if scored[0][0] <= pin_tol:


                    best = scored[0][1]
                    rows = [j for j in rows
                            if list_gap(shifts0[best], shifts0[j]) <= 1e-9]
                    one_spectrum = True
                else:
                    ambiguous.append((r, rows, "pin matched nothing"))
            elif max(list_gap(shifts0[rows[0]], shifts0[j])
                     for j in rows[1:]) > 3.0:


                ambiguous.append((r, rows, "unpinned, spectra differ"))
        if len(rows) > 1 and r.action in WHOLESALE and not one_spectrum:


            if ambiguous and ambiguous[-1][0] is r:

                ambiguous.pop()
            withheld.append((r, rows,
                             f"{r.action} on a key naming {len(rows)} "
                             f"records; pin it with match_shifts"))
            continue
        if r.action in ("remove_peak", "add_peak"):
            rows = [i for i in rows if shifts[i] is not None]
        if not rows:
            st["miss"] += 1
            continue
        for i in rows:
            if r.action == "remove_peak":
                before = len(shifts[i])
                shifts[i] = [p for p in shifts[i]
                             if abs(p - float(r.value)) > tol]
                st["rm"] += before - len(shifts[i])
            elif r.action == "add_peak":
                shifts[i] = sorted(shifts[i] + [float(r.value)])
                st["add"] += 1
                if str(r.provenance) == "reconstructed":
                    recon.append((r.cansmi, float(r.value), r.doi))
            elif r.action == "repair_peaks":


                new = sorted(parse(r.value))
                if not new:
                    raise SystemExit(
                        f"repair_peaks with an empty list: {r.doi} / "
                        f"{str(r.cansmi)[:40]}")


                if shifts[i] is not None and len(new) == len(shifts[i]) and all(
                        abs(a - b) <= 0.011
                        for a, b in zip(new, sorted(shifts[i]))):
                    st["repair_noop"] += 1
                    noop.append((r, i))
                shifts[i] = new
                st["repair"] += 1
                if str(r.provenance) in PLOT_PROVENANCE:
                    plot_records.append(_plot_flag(
                        r, "repair_peaks", new, int(df["n_c_envs"].iloc[i]),
                        df["solvent"].iloc[i]))
            elif r.action == "drop_record":
                shifts[i] = None
            elif r.action == "structure_correction":


                smiles[i] = str(r.value)
                corrected.add(i)
                st["fix"] += 1
            else:
                raise SystemExit(f"unknown action {r.action!r}")

    keep = [s is not None for s in shifts]
    st["dropped"] = len(df) - sum(keep)
    out = df.copy()
    out["cansmi"] = smiles
    out = out[keep].copy()
    kept = [s for s in shifts if s is not None]
    out["shifts"] = [";".join(f"{p:g}" for p in s) for s in kept]
    out["n_peaks"] = [len(s) for s in kept]
    if st["fix"]:


        cache = {s: n_envs(s) for s in out["cansmi"].unique()}
        out["n_c_envs"] = out["cansmi"].map(cache)
    return dict(records=out, stats=st, recon=recon, ambiguous=ambiguous,
                withheld=withheld, plot_records=plot_records, shifts0=shifts0,
                noop=noop)


def _text(v):
    """A CSV cell as a string, with pandas' float NaN read as empty."""
    s = "" if v is None else str(v)
    return "" if s in ("nan", "NaN", "None") else s


def solvent_hits(peaks, solvent, win=0.15):
    """Lines sitting on the record's own solvent centre."""
    s = str(solvent).upper().replace("-", "").replace(" ", "")
    for k, c in SOLVENT_CENTRES.items():
        if k in s:
            return sum(1 for p in peaks if abs(p - c) <= win)
    return 0


def _plot_flag(r, route, peaks, envs, solvent):
    return dict(doi=r.doi, cansmi=r.cansmi, route=route,
                provenance=r.provenance, n_peaks=len(peaks), n_c_envs=envs,
                extra_peaks=max(0, len(peaks) - envs),
                solvent_line=solvent_hits(peaks, solvent))


def build_additions(add, records, strict=False):
    """Turn the additions file into records: recompute cansmi and the counts, refuse a key that already has a record, flag plot-derived lists with extra lines or a solvent line."""
    have = set(records["doi"].astype(str) + "||" +
               records["cansmi"].astype(str))
    rows, refused, flagged, plot = [], [], [], []
    for r in add.itertuples(index=False):
        def no(why):
            refused.append(dict(doi=r.doi, cansmi=r.cansmi, why=why))
        smi = str(r.cansmi)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            no("rdkit cannot read the cansmi")
            continue
        canon = Chem.MolToSmiles(m)
        if canon != smi:


            no(f"cansmi is not canonical; rdkit says {canon}")
            continue
        peaks = sorted(parse(r.shifts))
        if not peaks:
            no("no peaks")
            continue
        k = f"{r.doi}||{canon}"
        if k in have:
            no("a record for this (doi, cansmi) already exists -- use "
               "repair_peaks, or drop it in the patch list first")
            continue
        envs = n_envs(canon)
        extra = max(0, len(peaks) - envs)
        solv = solvent_hits(peaks, r.solvent)
        if str(r.provenance) in PLOT_PROVENANCE and (extra or solv):
            flagged.append(dict(doi=r.doi, cansmi=canon, extra_peaks=extra,
                                solvent_line=solv))
            if strict:
                no(f"strict: {extra} peak(s) beyond the {envs} symmetry-"
                   f"unique carbons, {solv} on the solvent centre")
                continue
        have.add(k)
        if str(r.provenance) in PLOT_PROVENANCE:
            plot.append(_plot_flag(r, "add_record", peaks, envs, r.solvent))


        raw = _text(getattr(r, "smiles_raw", "")) or canon
        rows.append(dict(
            doi=r.doi, smiles_raw=raw,
            cansmi=canon, solvent=_text(r.solvent),
            freq_mhz=_text(getattr(r, "freq_mhz", "")), n_peaks=len(peaks),
            shifts=";".join(f"{p:g}" for p in peaks),
            n_c_atoms=sum(1 for at in m.GetAtoms()
                          if at.GetAtomicNum() == 6),
            n_c_envs=envs, decl_atom_number="", decl_diff_env=""))
    out = pd.DataFrame(rows)
    if len(out):
        for c in records.columns:
            if c not in out.columns:
                out[c] = ""
        out = out[list(records.columns)]
    return dict(records=out, refused=refused, flagged=flagged, plot=plot)


def n_envs(smi):
    """Symmetry-unique carbon count, or 0 for a SMILES rdkit will not read."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0
    rk = Chem.CanonicalRankAtoms(m, breakTies=False)
    return len({int(rk[at.GetIdx()]) for at in m.GetAtoms()
                if at.GetAtomicNum() == 6})


REC_COLS = ["doi", "smiles_raw", "cansmi", "solvent", "freq_mhz", "n_peaks",
            "shifts", "n_c_atoms", "n_c_envs", "decl_atom_number",
            "decl_diff_env"]


def _rec(doi, smi, sh, solvent="CDCl3"):
    p = [float(x) for x in sh.split(";")]
    m = Chem.MolFromSmiles(smi)
    return dict(doi=doi, smiles_raw=smi, cansmi=Chem.MolToSmiles(m),
                solvent=solvent, freq_mhz="101 MHz", n_peaks=len(p),
                shifts=sh,
                n_c_atoms=sum(1 for a in m.GetAtoms()
                              if a.GetAtomicNum() == 6),
                n_c_envs=n_envs(smi), decl_atom_number="", decl_diff_env="")


def _led(**kw):
    row = dict(doi="", cansmi="", action="", value="", provenance="",
               reason="selftest", verified_by="selftest", date="2000-01-01",
               match_shifts="")
    row.update(kw)
    return row


def selftest():
    can = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
    TOL, ANI, XYL = can("Cc1ccccc1"), can("COc1ccccc1"), can("Cc1ccccc1C")
    ok = True

    def chk(name, got, want):
        nonlocal ok
        good = got == want
        ok = ok and good
        print(f"  {'OK  ' if good else 'FAIL'}  {name}\n"
              f"          got {got!r}\n         want {want!r}")


    df = pd.DataFrame([
        _rec("10.1/a", "Cc1ccccc1", "137.8;129.1;128.3;125.4;77.16;21.4"),
        _rec("10.1/b", "COc1ccccc1", "159.7;129.6;120.8;114.1;55.2"),
        _rec("10.1/c", "Cc1ccccc1C", "136.4;129.8;125.8;19.8"),
        _rec("10.1/d", "Cc1ccccc1C", "136.4;129.8;125.8;19.8"),
    ])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.1/a", cansmi=TOL, action="remove_peak", value="77.16",
             provenance="solvent"),
        _led(doi="10.1/b", cansmi=ANI, action="add_peak", value="205.1",
             provenance="reconstructed"),
        _led(doi="10.1/c", cansmi=XYL, action="drop_record", value="",
             provenance="expert_decision"),
        _led(doi="10.1/d", cansmi=XYL, action="structure_correction",
             value=TOL, provenance="expert_decision"),
    ])
    r = apply_patch_list(df, rp)
    o = r["records"]
    chk("A1 remove_peak drops the solvent line", r["stats"]["rm"], 1)
    chk("A2 add_peak lands", r["stats"]["add"], 1)
    chk("A3 drop_record removes one record", r["stats"]["dropped"], 1)
    chk("A4 structure_correction rewrites cansmi",
        o[o["doi"] == "10.1/d"]["cansmi"].iloc[0], TOL)
    chk("A5 structure_correction refreshes n_c_envs",
        int(o[o["doi"] == "10.1/d"]["n_c_envs"].iloc[0]), 5)
    chk("A6 reconstructed peak is flagged", len(r["recon"]), 1)


    df = pd.DataFrame([
        _rec("10.2/a", "Cc1ccccc1", "137.8;129.1;128.3;125.4;21.4"),
    ])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.2/a", cansmi=TOL, action="repair_peaks",
             value="137.81;129.07;128.25;125.33;21.43",
             provenance="plotted_spectrum_read"),
    ])
    try:
        r = apply_patch_list(df, rp)
        o = r["records"]
        chk("B1 repair_peaks replaces the list",
            o["shifts"].iloc[0], "21.43;125.33;128.25;129.07;137.81")
        chk("B2 repair_peaks refreshes n_peaks", int(o["n_peaks"].iloc[0]), 5)
        chk("B3 plate provenance flagged at RECORD level",
            len(r.get("plot_records", [])), 1)
    except SystemExit as e:
        chk("B  repair_peaks is a known action", f"SystemExit: {e}", "applied")


    two = pd.DataFrame([
        _rec("10.3/a", "Cc1ccccc1", "137.8;129.1;128.3;125.4;21.4"),
        _rec("10.3/a", "Cc1ccccc1", "159.7;129.6;120.8;114.1;55.2"),
    ])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.3/a", cansmi=TOL, action="repair_peaks",
             value="1;2;3", provenance="plotted_spectrum_read",
             match_shifts="159.7;129.6;120.8;114.1;55.2"),
    ])
    try:
        r = apply_patch_list(two, rp)
        chk("C1 pinned repair_peaks moves exactly one co-keyed record",
            sorted(r["records"]["shifts"]),
            sorted(["137.8;129.1;128.3;125.4;21.4", "1;2;3"]))
    except SystemExit as e:
        chk("C1 pinned repair_peaks applies", f"SystemExit: {e}", "applied")

    rp = pd.DataFrame([
        _led(doi="10.3/a", cansmi=TOL, action="repair_peaks",
             value="1;2;3", provenance="plotted_spectrum_read"),
    ])
    try:
        r = apply_patch_list(two, rp)
        chk("C2 UNPINNED repair_peaks refused, not applied to both",
            sorted(r["records"]["shifts"]),
            sorted(["137.8;129.1;128.3;125.4;21.4",
                    "159.7;129.6;120.8;114.1;55.2"]))
        chk("C3 ...and the refusal is reported",
            len(r.get("withheld", [])), 1)


        chk("C4 a withheld row is not ALSO reported as applied",
            len(r.get("ambiguous", [])), 0)
    except SystemExit as e:
        chk("C2 unpinned repair_peaks refused", f"SystemExit: {e}", "refused")


    same = pd.DataFrame([_rec("10.3/c", "Cc1ccccc1",
                              "137.8;129.1;128.3;125.4;21.4")])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.3/c", cansmi=TOL, action="repair_peaks",
             value="21.4;125.4;128.3;129.1;137.8", provenance="plotted_spectrum_read"),
    ])
    try:
        r = apply_patch_list(same, rp)
        chk("C0 a repair that writes back the same list is counted",
            (r["stats"]["repair"], r["stats"]["repair_noop"]), (1, 1))
    except SystemExit as e:
        chk("C0 no-op repair applies", f"SystemExit: {e}", "applied")


    dup = pd.DataFrame([
        _rec("10.3/b", "Cc1ccccc1", "137.8;129.1;128.3;125.4;21.4"),
        _rec("10.3/b", "Cc1ccccc1", "137.8;129.1;128.3;125.4;21.4"),
        _rec("10.3/b", "Cc1ccccc1", "159.7;129.6;120.8;114.1;55.2"),
    ])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.3/b", cansmi=TOL, action="drop_record",
             provenance="shared_list",
             match_shifts="137.8;129.1;128.3;125.4;21.4"),
    ])
    try:
        r = apply_patch_list(dup, rp)
        chk("C5 a pinned drop removes EVERY duplicate of that spectrum",
            sorted(r["records"]["shifts"]), ["159.7;129.6;120.8;114.1;55.2"])
    except SystemExit as e:
        chk("C5 pinned drop applies", f"SystemExit: {e}", "applied")


    rp = pd.DataFrame([
        _led(doi="10.3/b", cansmi=TOL, action="repair_peaks", value="1;2;3",
             provenance="from_paper",
             match_shifts="137.8;129.1;128.3;125.4;21.4"),
    ])
    try:
        r = apply_patch_list(dup, rp)
        chk("C6 a pinned repair_peaks rewrites both duplicates, not one",
            sorted(r["records"]["shifts"]),
            sorted(["1;2;3", "1;2;3", "159.7;129.6;120.8;114.1;55.2"]))
    except SystemExit as e:
        chk("C6 pinned repair_peaks on duplicates applies",
            f"SystemExit: {e}", "applied")


    base = pd.DataFrame([_rec("10.4/a", "Cc1ccccc1",
                              "137.8;129.1;128.3;125.4;21.4")])[REC_COLS]
    add = pd.DataFrame([
        dict(doi="10.4/a", smiles_raw="COc1ccccc1", cansmi=ANI,
             solvent="CDCl3", freq_mhz="101 MHz",
             shifts="159.71;129.62;120.81;114.13;55.24",
             provenance="plotted_spectrum_read", reason="selftest",
             verified_by="selftest", date="2000-01-01"),
        dict(doi="10.4/a", smiles_raw="Cc1ccccc1", cansmi=TOL,
             solvent="CDCl3", freq_mhz="101 MHz", shifts="1;2;3;4;5",
             provenance="plotted_spectrum_read",
             reason="must be refused: this key already has a record",
             verified_by="selftest", date="2000-01-01"),


        dict(doi="10.4/b", cansmi=XYL, solvent="CDCl3", freq_mhz="101 MHz",
             shifts="136.41;129.81;125.83;19.76",
             provenance="plotted_spectrum_read", reason="selftest",
             verified_by="selftest", date="2000-01-01"),
    ])
    try:
        res = build_additions(add, base)
        new = res["records"]
        chk("D1 two additions admitted, one refused as a duplicate key",
            (len(new), len(res["refused"])), (2, 1))
        chk("D2 addition carries a computed n_c_envs",
            int(new["n_c_envs"].iloc[0]), 5)
        chk("D3 addition carries a computed n_peaks",
            int(new["n_peaks"].iloc[0]), 5)
        chk("D4 addition leaves the paper's DECLARED counts empty",
            str(new["decl_diff_env"].iloc[0]), "")
        chk("D5 a missing smiles_raw falls back to the cansmi, not 'nan'",
            str(new[new["doi"] == "10.4/b"]["smiles_raw"].iloc[0]), XYL)
        chk("D6 both plate-derived additions are flagged",
            len(res["plot"]), 2)
    except NameError as e:
        chk("D  build_additions exists", f"NameError: {e}", "callable")


    EST = can("COC(=O)c1ccc(-c2ccncc2)cc1")
    ACE = can("CC(=O)c1ccc(-c2ccncc2)cc1")
    good = "166.6;150.4;147.1;142.4;130.5;130.3;127;121.7;52.3"
    swap = "197.5;150.4;147;142.5;137.2;129.1;127.2;121.6;26.7"
    tw = pd.DataFrame([_rec("10.6/a", EST, good),
                       _rec("10.6/a", EST, swap)])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.6/a", cansmi=EST, action="remove_peak", value="26.7",
             provenance="selftest"),
        _led(doi="10.6/a", cansmi=EST, action="structure_correction",
             value=ACE, provenance="abbreviation_swap", match_shifts=swap),
    ])
    r = apply_patch_list(tw, rp)
    o = r["records"].set_index("cansmi")
    chk("F1 the pinned correction moves only the acetyl list",
        sorted(r["records"]["cansmi"]), sorted([EST, ACE]))
    chk("F2 an earlier unpinned row on the old key no longer reaches it",
        o.loc[ACE, "shifts"].count("26.7"), 1)
    chk("F3 ...and is not reported as applied to two spectra",
        len(r["ambiguous"]), 0)


    one = pd.DataFrame([_rec("10.6/b", EST, swap + ";3")])[REC_COLS]
    rp = pd.DataFrame([
        _led(doi="10.6/b", cansmi=EST, action="remove_peak", value="3",
             provenance="bled_locant"),
        _led(doi="10.6/b", cansmi=EST, action="structure_correction",
             value=ACE, provenance="abbreviation_swap"),
    ])
    r = apply_patch_list(one, rp)
    o = r["records"]
    chk("F4 a peak edit on a one-record key follows the corrected record",
        (o["cansmi"].iloc[0], o["shifts"].iloc[0].split(";").count("3")), (ACE, 0))


    rp = pd.DataFrame([
        _led(doi="10.6/c", cansmi=EST, action="repair_peaks",
             value="197.5;150.4;147;142.5;137.2;129.1;127.2;121.6;26.6",
             provenance="selftest"),
        _led(doi="10.6/c", cansmi=EST, action="structure_correction",
             value=ACE, provenance="abbreviation_swap"),
    ])
    one = pd.DataFrame([_rec("10.6/c", EST, swap + ";3")])[REC_COLS]
    r = apply_patch_list(one, rp)
    o = r["records"]
    chk("F5 repair_peaks on a one-record key follows the corrected record",
        (o["cansmi"].iloc[0], o["shifts"].iloc[0].split(";").count("26.6"),
         r["stats"]["miss"]), (ACE, 1, 0))


    rp = pd.DataFrame([_led(doi="10.4/a", cansmi=TOL, action="nonsense")])
    try:
        apply_patch_list(base, rp)
        chk("E1 unknown action aborts", "applied", "SystemExit")
    except SystemExit:
        chk("E1 unknown action aborts", "SystemExit", "SystemExit")

    print("\n" + ("ALL PASS" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path)
    ap.add_argument("--patches", type=Path)
    ap.add_argument("--additions", type=Path,
                    default=None,
                    help="record-shaped rows to ADD; absent file is fine")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--emit-flags", type=Path,
                    default=None)
    ap.add_argument("--emit-record-flags", type=Path,
                    default=None,
                    help="records whose peaks were read off a PLOT; exclude "
                         "these from anchors, eval sets and quoted metrics")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tol", type=float, default=0.05,
                    help="ppm tolerance when locating a peak to remove")
    ap.add_argument("--pin-tol", type=float, default=1.0,
                    help="ppm; how close a `match_shifts` list must sit to a "
                         "candidate record's own list to pin it")
    ap.add_argument("--report-keys", type=Path,
                    default=None,
                    help="where to list patch-list rows that resolve to more than "
                         "one record with materially different spectra")
    ap.add_argument("--strict-keys", action="store_true",
                    help="refuse to run while an ambiguous key is unpinned")
    ap.add_argument("--strict-additions", action="store_true",
                    help="refuse a plot-derived addition carrying extra "
                         "peaks or a solvent line, instead of flagging it")
    ap.add_argument("--corpus", choices=["training", "published"], default="published",
                    help="published: NMRexp-C as released (patch rows of stage both + review); training: the corpus the "
                         "models were trained on (stage both + training, i.e. before the final review)")
    a = ap.parse_args()
    t0 = time.time()

    if a.selftest:
        raise SystemExit(selftest())

    if not (a.records and a.patches and a.out):
        raise SystemExit("--records, --patches and --out are required")
    df = pd.read_csv(a.records)
    print(f"records: {len(df):,}", flush=True)


    rp = pd.read_csv(a.patches)
    if "stage" in rp:
        keep = {"published": ("both", "review"), "training": ("both", "training")}[a.corpus]
        rp = rp[rp.stage.isin(keep)].drop(columns="stage").reset_index(drop=True)
        print(f"patch list: {len(rp):,} rows for the {a.corpus} corpus", flush=True)
    print(f"patch list: {len(rp):,} edits over "
          f"{rp['doi'].nunique():,} papers", flush=True)
    for c in ("doi", "cansmi", "action", "value", "provenance"):
        if c not in rp.columns:
            raise SystemExit(f"patch list is missing column {c!r}")
    bad = sorted(set(rp["action"]) - ACTIONS)
    if bad:
        raise SystemExit(f"patch list has unknown action(s) {bad}")

    res = apply_patch_list(df, rp, tol=a.tol, pin_tol=a.pin_tol)
    out, st = res["records"], res["stats"]
    shifts0 = res["shifts0"]


    if res["ambiguous"] or res["withheld"]:
        rows_out = []
        for tag, lst in (("applied to all", res["ambiguous"]),
                         ("WITHHELD", res["withheld"])):
            for r, idxs, why in lst:
                rows_out.append(dict(
                    doi=r.doi, cansmi=r.cansmi, action=r.action,
                    provenance=r.provenance, n_records=len(idxs),
                    outcome=tag, why=why,
                    candidate_shifts=" || ".join(
                        ";".join(f"{p:g}" for p in shifts0[j]) for j in idxs)))
        if a.report_keys:
            pd.DataFrame(rows_out).to_csv(a.report_keys, index=False)
        if res["ambiguous"]:
            n_rec = sum(len(x[1]) for x in res["ambiguous"])
            print(f"\n  ** {len(res['ambiguous']):,} patch-list rows resolve to "
                  f"more than one record with materially different spectra, "
                  f"touching {n_rec:,} records **")
            print(f"     Each such edit is aimed at ONE of them and is being "
                  f"applied to all. Pin it with a `match_shifts` column.")
        if res["withheld"]:
            print(f"\n  ** {len(res['withheld']):,} WHOLESALE rows WITHHELD: "
                  f"a list-replacing action named a key holding more than one "
                  f"record and was NOT applied to any of them **")
        print(f"     listed in {a.report_keys}")
        if a.strict_keys and res["ambiguous"]:
            raise SystemExit("ABORT: --strict-keys and unpinned ambiguous "
                             "patch-list rows remain")


    plot_recs = list(res["plot_records"])
    n_added = 0
    if a.additions is not None and a.additions.exists():
        add = pd.read_csv(a.additions)
        for c in ("doi", "cansmi", "shifts", "solvent", "provenance",
                  "reason", "verified_by"):
            if c not in add.columns:
                raise SystemExit(f"additions file is missing column {c!r}")
        print(f"\nadditions file: {len(add):,} proposed records over "
              f"{add['doi'].nunique():,} papers", flush=True)
        ares = build_additions(add, out, strict=a.strict_additions)
        new = ares["records"]
        n_added = len(new)
        plot_recs += ares["plot"]
        if n_added:
            out = pd.concat([out, new], ignore_index=True)
        print(f"  admitted {n_added:,} | refused {len(ares['refused']):,}")
        for x in ares["refused"]:
            print(f"    ! {x['doi']} / {str(x['cansmi'])[:44]}: {x['why']}")
        for x in ares["flagged"]:
            print(f"    ~ {x['doi']} / {str(x['cansmi'])[:44]}: "
                  f"{x['extra_peaks']} extra peak(s), "
                  f"{x['solvent_line']} on the solvent centre")
    else:
        print("\n(no additions file -- nothing added)")

    out.to_csv(a.out, index=False)
    print(f"\npeaks removed {st['rm']} | peaks added {st['add']} | "
          f"lists replaced {st['repair']} | structures corrected {st['fix']} "
          f"| records dropped {st['dropped']} | records ADDED {n_added} | "
          f"patch-list rows with no matching record {st['miss']}")
    if st.get("repair_noop"):


        print(f"\n  ** {st['repair_noop']} repair_peaks rows wrote back the "
              f"list the record already held **\n"
              f"     They changed nothing. If the row was settling a "
              f"collision, that collision is still there.")
        for r, _ in res["noop"]:
            print(f"     {str(r.doi)[:34]:<36} {str(r.cansmi)[:44]:<46} "
                  f"{r.provenance}")
    print(f"wrote {a.out.name}: {len(out):,} records")

    if res["recon"] and a.emit_flags:
        pd.DataFrame(res["recon"],
                     columns=["cansmi", "value", "doi"]).to_csv(
            a.emit_flags, index=False)
        print(f"wrote {a.emit_flags.name}: {len(res['recon'])} RECONSTRUCTED "
              f"peaks -- exclude these from anchors and from any quoted metric")
    if plot_recs and a.emit_record_flags:
        pd.DataFrame(plot_recs).to_csv(a.emit_record_flags, index=False)
        n_x = sum(1 for x in plot_recs if x["extra_peaks"])
        n_s = sum(1 for x in plot_recs if x["solvent_line"])
        print(f"wrote {a.emit_record_flags.name}: {len(plot_recs)} records "
              f"whose peaks were read off a PLOT, not out of the text "
              f"({n_x} carry more peaks than the structure has environments, "
              f"{n_s} carry a line on the solvent centre)")
        print(f"  These are TRAINING DATA ONLY. Like `reconstructed`, they "
              f"must never enter a confirmed-assignment anchor, an evaluation "
              f"set, a parser-agreement metric, or a number quoted "
              f"externally.")
    print(f"[{(time.time()-t0)/60:.1f} min]")




if __name__ == "__main__":
    main()
