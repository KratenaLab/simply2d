"""SI text helpers used by the rule scripts and the reader packets (SI S1.3.2, S1.4).

  to_text(pdf, cache)   the PDF's text layer (PyMuPDF), cached as <cache>/<stem>.txt
  locate(text, shifts)  character span of the record's 13C list in the SI text: the best run of the record's values
                        (within 0.051 ppm, in order, gaps of up to 6 foreign numbers allowed); needs >= 3 values and
                        >= 60 % of the list
  segment(text, start)  the NAME region of the compound whose list starts at `start`: after the previous compound's
                        last datum (found / calcd / HRMS / 13C header) and before this compound's 1H NMR header;
                        sentences that read like a procedure (equiv, mmol, added ...) are removed, so a reagent named
                        in the procedure is not taken for the product
  excerpt(text, span)   the reader excerpt: 1,800 characters before the list to 200 after
"""
import re
from pathlib import Path

NUM = re.compile(r"(?<![\d.])-?\d{1,3}\.\d{1,3}(?![\d.])")
H1 = re.compile(r"1\s*H\s*NMR|1H-NMR", re.I)
END = re.compile(r"found|calcd|HRMS|Anal\.|13\s*C\s*NMR", re.I)
REAGENT = re.compile(r"equiv|mmol|added|\bmL\b|\bmg\b|stirred|solution of", re.I)


def to_text(pdf, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    t = cache / (Path(pdf).stem + ".txt")
    if not t.exists():
        import pymupdf
        try:
            with pymupdf.open(pdf) as doc:
                s = "\n".join(pg.get_text() for pg in doc)
        except Exception:
            s = ""
        t.write_text(s, encoding="utf-8")
    return t.read_text(encoding="utf-8")


def locate(text, shifts):
    """Start/end char offsets of the best run of the record's shifts, or None."""
    want = [float(x) for x in str(shifts).split(";") if x]
    if len(want) < 3:
        return None
    nums = [(m.start(), m.end(), float(m.group())) for m in NUM.finditer(text)]
    best, best_i, best_j = 0, None, None
    w0 = want[0]
    for i, (_, _, v) in enumerate(nums):
        if abs(v - w0) > 0.051:
            continue
        k = j = 0
        hit = 0
        while i + j < len(nums) and k < len(want) and j < len(want) + 6:
            if abs(nums[i + j][2] - want[k]) < 0.051:
                hit += 1
                k += 1
            j += 1
        if hit > best:
            best, best_i, best_j = hit, i, i + j - 1
    if best >= max(3, int(0.6 * len(want))):
        return nums[best_i][0], nums[best_j][1]
    return None


def segment(text, a):
    h1 = [m.start() for m in H1.finditer(text, max(0, a - 6000), a)]
    stop = h1[-1] if h1 else a
    lo = max(0, stop - 1500)
    ends = [m.end() for m in END.finditer(text, lo, stop)]
    seg = text[ends[-1] if ends else lo: stop][-700:]
    return " ".join(s for s in re.split(r"(?<=[.;])\s+", seg) if not REAGENT.search(s))


def flat_name_region(seg):
    """join hyphenated line breaks inside names and collapse white space"""
    seg = re.sub(r"\s*-\s*\n\s*", "", seg)
    return re.sub(r"\s+", " ", seg)


def excerpt(text, span):
    a, b = span
    return text[max(0, a - 1800): b + 200]


def si_files(si_index):
    """doi (lower case) -> list of existing SI PDF paths, from a CSV with columns doi, pdf"""
    import pandas as pd
    ix = pd.read_csv(si_index, dtype=str).dropna(subset=["doi", "pdf"])
    out = {}
    for doi, p in zip(ix.doi, ix.pdf):
        if Path(p).exists() and Path(p).suffix.lower() == ".pdf":
            out.setdefault(doi.lower(), []).append(Path(p))
    return out
