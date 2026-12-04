"""Human review of the proposed 13C corrections (SI S1.3.4).

Input: review_cards_13c.csv, one row per (card, reviewer) with the verdict accept / reject / unsure. Correction cards
are counted (removal-sample cards are reported separately). A card seen by both reviewers takes the verdict of
--prefer (default D.F., who reviewed the later batches). Prints the card and reviewer counts, the verdict split and the
per-batch rejection rates.

With --corpus <as-mined.csv> <stage1_excluded_13c.csv> <patch_list_13c.csv> <additions_13c.csv>, also counts the
records the published corpus changes (structure and/or list; outcomes.py) that were never shown on a correction card,
split by the provenance label of their patch-list rows.

  python stats/review.py <review_cards_13c.csv> [--prefer D.F.] [--corpus <as-mined> <excluded> <patch list> <additions>]
"""
import sys
from pathlib import Path
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cards")
    ap.add_argument("--prefer", default="D.F.")
    ap.add_argument("--corpus", nargs=4)
    a = ap.parse_args()
    v = pd.read_csv(a.cards)
    c = v[v.kind == "correction"]
    per = c.groupby("card").reviewer.nunique()
    print(f"correction cards reviewed {c.card.nunique():,}; verdicts " +
          ", ".join(f"{r} {n:,}" for r, n in c.reviewer.value_counts().items()) + f"; cards seen by both {int((per > 1).sum()):,}")
    fin = c.assign(p=(c.reviewer != a.prefer)).sort_values(["card", "p"]).drop_duplicates("card")
    n = len(fin)
    print("final verdicts: " + ", ".join(f"{k} {m:,} ({100 * m / n:.1f} %)" for k, m in fin.verdict.value_counts().items()))
    b = fin.groupby("batch").verdict.value_counts().unstack(fill_value=0)
    b["cards"] = b.sum(axis=1)
    print(b.to_string())
    if a.corpus:
        coverage(v, *a.corpus)
    d = v[v.kind != "correction"].drop_duplicates("card")
    if len(d):
        print(f"removal-sample cards {len(d):,}: " + ", ".join(f"{k} {m:,}" for k, m in d.verdict.value_counts().items()))



def coverage(cards, src, excluded, patches, additions):
    """changed records of the published corpus that no correction card showed, by provenance"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import outcomes as O
    am, kept, _ = O.load(src, excluded)
    fin, _ = O.build(kept, patches, additions, "published")
    cls, _ = O.classify(am, fin)
    ch = am[cls.isin(O.ORDER[:3])]
    keys = set(zip(cards.doi, cards.cansmi_as_mined))
    seen = [(d, s) in keys for d, s in zip(ch.doi, ch.cansmi)]
    unseen = ch[[not x for x in seen]]
    p = pd.read_csv(patches, dtype=str, keep_default_na=False)
    p = p[(p.stage != "training") & (p.action != "drop_record")]      # rows applied to the published corpus
    prov = p.drop_duplicates(["doi", "cansmi"]).set_index(["doi", "cansmi"]).provenance
    lab = [prov.get((d, s), "(addition / other)") for d, s in zip(unseen.doi, unseen.cansmi)]
    print(f"records changed in the published corpus: {len(ch):,}; shown on a correction card: {sum(seen):,}; "
          f"not shown: {len(unseen):,}")
    print(pd.Series(lab).value_counts().to_string())


if __name__ == "__main__":
    main()
