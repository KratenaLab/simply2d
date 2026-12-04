"""Who made the errors: the cause of every change to the 13C corpus (SI S1.6, Table S1.6) and the rule classes of
Table S4.

Every patch-list row gets one cause class from its provenance (and, for free-text provenances, its reason):
  EXTRACT   the published SI is right, the mining was wrong
            .structure  structure recognition (isocyanide for nitrile, attachment atoms, abbreviations, cages, stereo)
            .attach     list stored under the wrong structure (neighbouring compound, one printed list on two structures)
            .list       list parsing (page breaks, lost digits or minus signs, split decimals, bled headings)
  SOURCE    the published paper / SI is wrong
            .substantive  retracted, copy-pasted or self-contradictory lists, revision suspects, unusable SIs
            .minor        typos; solvent / impurity / grease lines printed inside the list
  CAUTION   removed without the cause being settled
  SCOPE     scope and normalisation (organometallics, elements outside the vocabulary, duplicates, tautomers, MIDA)
  PRE       removed in stage 1 (filter_13c.py), before the patch list
Each changed record of the published corpus (outcome from outcomes.py) takes one cause: a removed record the cause of
its first removal row, a corrected record the most serious cause among its other rows
(SOURCE.substantive > SOURCE.minor > EXTRACT.structure > EXTRACT.attach > EXTRACT.list > CAUTION > SCOPE).

  python stats/causes.py <as-mined.csv> <stage1_excluded_13c.csv> <patch_list_13c.csv> <additions_13c.csv> <out.md>
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import outcomes as O  # noqa: E402

PROV = {
    "EXTRACT.structure": ["nitrile_isocyanide_fit", "nitrile_isocyanide_si_read", "nitrile_isocyanide_si_name", "attachment_swap_si_read", "attachment_swap_si_name", "abbreviation_swap", "mida_misread_cage", "tes_drawn_as_tbs", "aldehyde_acid_swap", "isocyanide_drawn_as_nitrile", "ring_closure_misread", "tellurium_misread", "carborane", "enol_redrawn", "tes_minus_sign_undone"],
    "EXTRACT.attach": ["shared_list", "shared_list_si", "shared_list_plot", "shared_list_unresolved", "plotted_spectrum_read", "si_reread"],
    "EXTRACT.list": ["bled_locant", "decimal_split", "lost_leading_digit", "tbs_minus_sign", "list_truncated", "impossible_lines_removed", "replicate_impossible_line_removed", "si_list_parsing"],
    "SOURCE.substantive": ["unreliable_paper", "unreliable_si", "unreliable_si_read", "unreliable_paper_verification", "retracted"],
    "SOURCE.minor": ["solvent_line_printed"],
    "CAUTION": ["impossible_lines", "replicate_impossible_line", "replicate_outlier", "misfit_unresolved", "nitrile_isocyanide_undecided", "attachment_swap_undecided", "misfit_two_models", "shared_list_no_si", "conflicting_corrections", "unresolved_key"],
    "SCOPE": ["organometallic", "outside_vocabulary", "duplicate_record", "enol_form_added", "mida_normalised", "duplicate_stereo_record"],
}
P2C = {p: c for c, ps in PROV.items() for p in ps}
RANK = {"SOURCE.substantive": 0, "SOURCE.minor": 1, "EXTRACT.structure": 2, "EXTRACT.attach": 3, "EXTRACT.list": 4,
        "CAUTION": 5, "SCOPE": 6}
SRC_SUB = re.compile(r"self-contradict|copy-past|copy of|copied|unreliable|mis-?referenc|impossible for|omits|"
                     r"PAPER is wrong|HRMS off|SI error|retract|list itself is|misassign|not valid for|do not make sense|"
                     r"REVISION SUSPECT|revision suspect|implausible|SI repo|wrong in the SI|SI .{0,40}wrong", re.I)
SRC_MIN = re.compile(r"SI typo|typo in the SI|typo/misreport|\bmisprint|ethyl acetate|\bgrease|impurit|"
                     r"(also )?printed in (the )?SI list|SI 13C list itself includes|SI list includes", re.I)
CAUT = re.compile(r"medium-confidence constitution fix -> unsure|cannot be made right|not located|no SI|"
                  r"could not be determined|SI not obtained", re.I)
ATTACH = re.compile(r"list is \S+|mined under the wrong|neighbou?r|shifted-by-one|list belongs|belongs to|"
                    r"list on the wrong|wrong compound|merger of|printed under|unrelated|is the .{0,30}list", re.I)
LIST = re.compile(r"truncat|page break|line break|lost (its |the )?(leading |first )?digit|lost digit|fake_13|parse|"
                  r"garbled|negative values lost|minus|split .{0,20}decimal|clipped|header|solvent|CDCl3|CD3OD|DMSO", re.I)
SCOPE = re.compile(r"polysaccharide|outside the model vocabulary|ferrocen", re.I)
WHOLE = {"unreliable_paper", "unreliable_si", "unreliable_si_read", "unreliable_paper_verification", "retracted"}

# Table S1.4: records carrying a row of the class
CLASSES = {
    "nitrile/isocyanide (corrected)": ["nitrile_isocyanide_fit", "nitrile_isocyanide_si_read", "nitrile_isocyanide_si_name", "isocyanide_drawn_as_nitrile"],
    "nitrile/isocyanide undecidable (removed)": ["nitrile_isocyanide_undecided"],
    "  of which settled by the spectra": ["nitrile_isocyanide_fit"],
    "other attachment-atom swaps": ["attachment_swap_si_read", "attachment_swap_si_name"],
    "abbreviation swaps": ["abbreviation_swap"],
    "TBS methyl minus sign restored": ["tbs_minus_sign"],
    "TES drawn as TBS": ["tes_drawn_as_tbs", "tes_minus_sign_undone"],
    "decimal split": ["decimal_split"], "lost leading digit": ["lost_leading_digit"],
    "heading bleed": ["bled_locant"], "MIDA normalised": ["mida_normalised"],
    "MIDA broken cage": ["mida_misread_cage"], "1,3-dicarbonyl enol": ["enol_redrawn", "enol_form_added"],
    "organometallics (iron)": ["organometallic"], "carboranes": ["carborane"]}


def classify(prov, action, reason):
    if prov == "tes_minus_sign_undone" and action == "drop_record":
        return "CAUTION"
    if prov in P2C:
        return P2C[prov]
    if prov == "si_read_student":
        return "EXTRACT.attach" if re.search(r"merger|more than one record", reason) else "CAUTION"
    if prov == "expert_decision":
        return "SCOPE" if SCOPE.search(reason) else ("SOURCE.substantive" if SRC_SUB.search(reason)
                                                     else "EXTRACT.structure")
    if re.search(r"SUPERSEDES: medium-confidence", reason):
        return "CAUTION"
    if re.search(r"machine misread|misreading of (the )?drawing", reason) and not re.search(r"REVISION SUSPECT", reason):
        return "EXTRACT.structure"
    if SRC_MIN.search(reason) and not re.search(r"REVISION SUSPECT|self-contradict|copy", reason):
        return "SOURCE.minor"
    if SRC_SUB.search(reason):
        return "SOURCE.substantive"
    if SCOPE.search(reason):
        return "SCOPE"
    if action == "drop_record" and CAUT.search(reason):
        return "CAUTION"
    if ATTACH.search(reason):
        return "EXTRACT.attach"
    if action in ("add_peak", "remove_peak", "repair_peaks") or LIST.search(reason):
        return "EXTRACT.list"
    if action == "structure_correction":
        return "EXTRACT.structure"
    return "CAUTION"


def source_kind(prov, reason):
    if prov == "retracted" or re.search(r"RETRACTION WATCH: Retraction|retracted", reason, re.I):
        return "retracted"
    if re.search(r"Expression of concern", reason):
        return "expression of concern"
    if re.search(r"REVISION SUSPECT|revision suspect", reason):
        return "revision suspect (structure contradicted by own data)"
    if prov in ("unreliable_paper", "unreliable_si", "unreliable_si_read") or re.search(r"WHOLE-SI|whole SI|Whole SI",
                                                                                         reason):
        return "whole SI unreliable (copied / implausible lists)"
    if re.search(r"cop(y|ied)|swapped|pasted", reason, re.I):
        return "list copied / swapped between compounds"
    return "list inconsistent with own structure / data"


def main(src, excluded, patches, additions, out_md):
    am, kept, rm = O.load(src, excluded)
    rp = pd.read_csv(patches, dtype=str, keep_default_na=False)
    rp = rp[rp.stage.isin(O.STAGES["published"])].reset_index(drop=True)
    fin, _ = O.build(kept, patches, additions, "published")
    cls, _ = O.classify(am, fin)
    rp["cause"] = [classify(p, a, r) for p, a, r in zip(rp.provenance, rp.action, rp.reason)]
    G = {k: g for k, g in rp.groupby(["doi", "cansmi"], sort=False)}
    why = dict(zip(zip(rp.doi, rp.cansmi, rp.provenance), rp.reason))
    rows = []
    for i in am.index[(cls != "unchanged").to_numpy()]:
        o, key = cls[i], (am.doi.iat[i], am.cansmi.iat[i])
        g = G.get(key)
        if rm[i]:
            cause, prov = "PRE.stage1", ""
        elif g is None:
            cause, prov = "NONE", ""
        else:
            d = g[g.action == "drop_record"]
            if o == "removed" and len(d):
                best = d.iloc[0]
            else:
                h = g[g.action != "drop_record"] if o != "removed" else g
                h = h if len(h) else g
                best = h.loc[h.cause.map(RANK).idxmin()]
            cause, prov = best.cause, best.provenance
        rows.append(dict(doi=key[0], cansmi=key[1], outcome=o, cause=cause, provenance=prov,
                         all_prov=";".join(sorted(set(g.provenance))) if g is not None else "",
                         source_kind=source_kind(prov, why.get(key + (prov,), "")) if cause == "SOURCE.substantive"
                         else ""))
    rec = pd.DataFrame(rows)
    n = len(am)
    L = [f"# Causes of the changes (published corpus)\n\nas-mined {n:,} records; changed {len(rec):,} "
         f"({100 * len(rec) / n:.2f} %) in {rec.doi.nunique():,} papers\n", "```",
         pd.crosstab(rec.cause, rec.outcome, margins=True).to_string(), "```", ""]
    top = rec.cause.str.split(".").str[0]
    t = rec.groupby(top).agg(records=("doi", "size"), papers=("doi", "nunique"))
    t["share of changed %"] = (100 * t.records / len(rec)).round(1)
    t["share of dataset %"] = (100 * t.records / n).round(2)
    sub = rec.groupby("cause").agg(records=("doi", "size"))
    sub["share of changed %"] = (100 * sub.records / len(rec)).round(1)
    sub["share of dataset %"] = (100 * sub.records / n).round(2)
    L += ["Table S1.6, top level:", "```", t.to_string(), "```", "Table S1.6, sub-classes:", "```", sub.to_string(), "```"]
    sk = rec[rec.source_kind != ""].groupby("source_kind").agg(records=("doi", "size"), papers=("doi", "nunique"))
    L += ["substantive source errors by kind:", "```", sk.sort_values("records", ascending=False).to_string(), "```"]
    s = rec[rec.cause.str.startswith("SOURCE")].groupby("doi").size().sort_values(ascending=False)
    top10 = s.iloc[: max(1, round(0.1 * len(s)))].sum() / s.sum()
    whole = rec[rec.provenance.isin(WHOLE) | rec.source_kind.isin(
        ["retracted", "expression of concern", "whole SI unreliable (copied / implausible lists)"])]
    L += [f"SI-error papers {len(s):,}; with one record {int((s == 1).sum()):,}; the top 10 % of papers hold "
          f"{100 * top10:.1f} % of the SI-error records",
          f"papers removed whole / retracted / expression of concern: {whole.doi.nunique()} ({len(whole):,} records)", ""]
    ap = rec.all_prov.str.split(";")
    L += ["Table S1.4 classes (changed records carrying a row of the class):", "", "| class | records | outcomes |",
          "|---|---:|---|"]
    for name, ps in CLASSES.items():
        m = ap.map(lambda x: bool(set(x) & set(ps)))
        L.append(f"| {name} | {int(m.sum()):,} | {rec[m].outcome.value_counts().to_dict()} |")
    Path(out_md).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:6])
