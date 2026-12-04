"""Compound-block extractor for Supporting Information PDFs (SI S1.3.1 Table S1.3 "formula <-> HRMS", S1.3.2).

One extractor for every publisher layout. For each SI it writes one record per compound block: page, label, name,
the 1H / 13C / heteronuclear lists, and the HRMS (formula, calculated and found mass, and the NEUTRAL formula derived
from them, see `neutral_formula`).

    python extract_si.py <out_dir> <si.pdf> [<si.pdf> ...]      (or @list.txt, one PDF path per line)

Writes <out_dir>/<stem>.json and appends one row per SI to <out_dir>/funnel.tsv.

ANCHORING. A block is anchored on the NMR DATA announcements, not on a heading and not on the HRMS: an announcement
counts as data only when a shift list follows it, which rejects spectrum captions. A block closes when a nucleus
repeats or a long prose gap follows. The heading (name + label) is then searched for in the text BEFORE the block.

PARSING. Parenthesised spans are lifted out before a 13C list is split, (nC) degeneracy is recorded rather than
expanded, and every repair is RECORDED in `defects`, never silent.

HRMS. The printed formula is tested as the ion and as the neutral against the calculated mass (H, Na, K, NH4, Li, Ag
adducts; tolerance max(0.003 Da, 8 ppm); 81Br / 37Cl isotopologues allowed) and the neutral formula is returned.

THE FUNNEL. Every SI gets a row whether or not anything was found: pages -> data announcements -> blocks -> with
1H / 13C / HRMS -> with a label / a name -> carbon-count and proton-count plausibility. Those last two check the
EXTRACTION (a list cut short, a caption taken for data), not the paper.

Requires PyMuPDF (fitz) and molmass.
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import fitz
from molmass import Formula

# ---------------------------------------------------------------- text

DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹣－"), "-")


def norm(s):
    # Symbol-font glyphs land in the private-use area: U+F064 is the delta
    s = s.replace("\uf064", "δ").replace("\uf0b0", "°").replace("\uf0b1", "±")
    s = re.sub("[\ue000-\uf8ff]", " ", s)
    s = unicodedata.normalize("NFKC", s)          # superscript/subscript digits -> digits
    s = s.translate(DASHES)
    s = s.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    s = s.replace("’", "'").replace("′", "'")
    return s


def pdf_text(path):
    doc = fitz.open(path)
    pages = [norm(p.get_text()) for p in doc]
    # running headers / footers / page numbers: short lines repeated on many pages
    cnt = Counter()
    for p in pages:
        for ln in set(l.strip() for l in p.split("\n")):
            if ln and len(ln) < 60:
                cnt[ln] += 1
    furniture = {l for l, n in cnt.items() if n >= max(5, len(pages) // 3)
                 and not re.search(r"\d+\.\d+", l)}
    out = []
    for i, p in enumerate(pages):
        keep = [l for l in p.split("\n")
                if l.strip() not in furniture and not re.fullmatch(r"\s*S?\s?-?\d{1,3}\s*", l)]
        out.append((i + 1, "\n".join(keep)))
    return len(pages), out


# ---------------------------------------------------------------- announcements

NUC = r"(?P<nuc>1H|13C|19F|31P|11B|29Si|15N|77Se|119Sn|7Li|2H|195Pt|103Rh)"
DECOUPLE = r"(?:\s*[\{\[\(]\s*(?:1H|H|19F|31P)\s*[\}\]\)])?"
# "1H NMR (400 MHz, CDCl3) δ", "13C{1H} NMR (CDCl3, 101 MHz):", "1H-NMR: (...)"
ANN = re.compile(r"(?<![0-9A-Za-z])" + DECOUPLE + r"\s*" + NUC + DECOUPLE +
                 r"\s*-?\s*NMR\b\s*:?\s*(?P<acq>\((?:[^()]|\([^()]*\)){0,120}\))?"
                 r"\s*(?P<qual>\((?:major|minor|mixture|rotamers?|[^()]{0,40}isomer[^()]{0,20})\))?"
                 r"\s*[:,]?\s*(?:δ\s*[HCFPBN]?|d|\(?ppm\)?)?\s*[:=]?\s*")
SOLVENTS = [("DMSO", r"DMSO|\(CD3\)2SO"), ("CDCl3", r"CDCl3|CHCl3-d|chloroform-d"),
            ("CD3OD", r"CD3OD|MeOD|methanol-d4"), ("C6D6", r"C6D6|benzene-d6"),
            ("acetone", r"acetone-d6|\(CD3\)2CO"), ("CD2Cl2", r"CD2Cl2"),
            ("D2O", r"D2O"), ("CD3CN", r"CD3CN|acetonitrile-d3"),
            ("THF", r"THF-d8"), ("pyridine", r"pyridine-d5|C5D5N"), ("toluene", r"toluene-d8")]

# explicit run-up phrases only; a bare "major" in prose is not a mixed spectrum
MIXTURE = re.compile(r"mixture of (?:\w+ )?(?:dia)?stereomers|\bd\.?r\.?\s*(?:=|:|>|\d)|rotamer|"
                     r"\b[EZ]\s*/\s*[EZ]\b|inseparable|mixture of regioisomers|tautomer|"
                     r"(?:two|2) sets of signals|conformers", re.I)

# the last datum of a compound block: an HRMS "found" mass, an IR "cm-1", a
# rotation, a list's closing "ppm." -- the next heading starts after it
DATA_TAIL = re.compile(r"(?:found|Found|FOUND|obsd?\.?)\s*[:=]?\s*\d{2,4}\.\d{2,5}\s*\.?|"
                       r"cm\s*-\s*1\s*[.;]?|\bppm\s*\.|\(\s*c\s*=?\s*\d[^)]{0,40}\)\s*\.?")


def single_isomer(m, s):
    """`dr > 20:1` (or 10:1 and up) declares ONE isomer, not a mixture."""
    if not re.match(r"d\.?r", m.group(0), re.I):
        return False
    r = re.match(r"\s*[>:=≥]*\s*(\d+)\s*:\s*(\d+)", s[m.end():])
    return bool(r) and int(r.group(2)) and int(r.group(1)) / max(1, int(r.group(2))) >= 10


TERM = re.compile(r"\b(?:HRMS|HR-?MS|LRMS|MS\s*\(|ESI|IR\b|FT-?IR|m\.\s?p\.|mp\b|Mp\b|R\s?f\b|"
                  r"Anal\.|Elemental|\[\s?α\s?\]|\[a\]|Optical rotation|HPLC|SFC|UV|"
                  # the next nucleus: "19F NMR", "31P{1H} NMR", "31P (162 MHz"
                  r"\d{1,3}[A-Z][a-z]?\s*(?:[\{\[(]\s*1?H\s*[\}\])])?\s*(?:-?\s*NMR|\(\s*\d{2,3}(?:\.\d+)?\s*MHz))")


def acq_info(acq):
    acq = acq or ""
    mhz = re.search(r"(\d{2,4}(?:\.\d+)?)\s*MHz", acq)
    solv = next((s for s, pat in SOLVENTS if re.search(pat, acq, re.I)), None)
    return (float(mhz.group(1)) if mhz else None), solv


# ---------------------------------------------------------------- list parsers

def split_parens(seg):
    """Lift every top-level (...) out; return (text with \x02 marks, [paren contents])."""
    chunks, buf, depth, paren = [], "", 0, ""
    for ch in seg:
        if ch == "(":
            depth += 1
            if depth == 1:
                buf += "\x02"
                paren = ""
                continue
        if ch == ")" and depth:
            depth -= 1
            if depth == 0:
                chunks.append(paren)
                continue
        if depth >= 1:
            paren += ch
        else:
            buf += ch
    return buf, chunks


def parse_x(seg, defects):
    """13C / heteronuclear list: comma separated shifts with optional (...) per entry."""
    seg = TERM.split(seg)[0]
    n_stop = len(re.findall(r"(?<=\d)\.\s+(?=-?\d{1,3}\.\d)", seg))
    if n_stop:
        seg = re.sub(r"(?<=\d)\.\s+(?=-?\d{1,3}\.\d)", ", ", seg)
        defects.append(f"{n_stop} full stop(s) printed where a comma belongs")
    n_stop2 = len(re.findall(r"\)\s*\.\s*(?=-?\d)", seg))
    if n_stop2:
        seg = re.sub(r"\)\s*\.\s*(?=-?\d)", "), ", seg)
        defects.append(f"{n_stop2} full stop(s) after a (...) group")
    n_semi = len(re.findall(r"(?<=\d|\));\s*(?=-?\d{1,3}\.\d)", seg))
    if n_semi:
        seg = re.sub(r"(?<=\d|\));\s*(?=-?\d{1,3}\.\d)", ", ", seg)
    n_glue = len(re.findall(r"\)\s+(?=-?\d{1,3}\.\d)", seg))
    if n_glue:
        seg = re.sub(r"\)\s+(?=-?\d{1,3}\.\d)", "), ", seg)
        defects.append(f"{n_glue} missing comma(s) after a (...) group")
    buf, pars = split_parens(seg)
    peaks, pi = [], 0
    NUM = r"-?\d{1,4}(?:\.\d+)?"
    for item in buf.split(","):
        npar = item.count("\x02")
        ps = pars[pi:pi + npar]
        pi += npar
        item = item.replace("\x02", " ").strip()
        # a ranged entry for an unresolved multiplet: "120.9 - 105.1 (m, 4C)"
        item = re.sub(r"^(" + NUM + r")\s*-\s*(" + NUM + r")(?=\s|$)", r"\1~\2", item)
        parts = item.split()
        if not parts:
            if peaks:
                break
            continue
        last = False
        if len(parts) > 1 and all(re.fullmatch(r"-?\d{1,3}\.\d+[.;]?", p) for p in parts):
            defects.append(f"missing comma between `{item}`")
        elif len(parts) > 1:
            # the list ends inside this item ("25.8. (E)-2-(3-…", "62.9 and"): keep
            # the leading number, then stop
            if re.fullmatch(r"(?:" + NUM + r")(?:~" + NUM + r")?[.;:]?", parts[0]) and peaks:
                parts, last = parts[:1], True
            else:
                break
        stop = False
        for p in parts:
            p = p.rstrip(".;:")      # the list's closing punctuation: "14.2;" "25.8."
            m = re.fullmatch(r"(" + NUM + r")(?:~(" + NUM + r"))?", p)
            if not m:
                stop = True
                break
            a = float(m.group(1))
            b = float(m.group(2)) if m.group(2) else a
            if not -400.0 <= a <= 400.0 or "." not in m.group(1) and peaks == []:
                stop = True
                break
            n, note = 1, ""
            for q in ps:
                mm = re.search(r"(\d+)\s*C\b", q)
                if mm:
                    n = int(mm.group(1))
                elif q.strip():
                    note = q.strip()
            pk = {"v": (a + b) / 2, "n": n, "note": note}
            if b != a:
                pk["lo"], pk["hi"] = min(a, b), max(a, b)
            peaks.append(pk)
        if stop or last:
            break
    return peaks


SOLVENT13 = {"CDCl3": (76.5, 77.6), "DMSO": (38.8, 40.3), "CD3OD": (48.4, 49.7)}


def strip_solvent(peaks, solv, defects):
    """A solvent MULTIPLET printed in the 13C list (CDCl3 triplet, DMSO-d6 /
    CD3OD septet): two or more lines in the window, spaced like the multiplet
    (0.15-0.45 ppm). One lone line near 77 can be a real carbon and stays."""
    for s, (lo, hi) in SOLVENT13.items():
        if solv not in (s, None) or (solv is None and s != "CDCl3"):
            continue
        inside = sorted(p["v"] for p in peaks if lo <= p["v"] <= hi)
        gaps = [b - a for a, b in zip(inside, inside[1:])]
        # 0.15-0.45 between neighbours; the two OUTER lines alone (77.3 / 76.7,
        # middle line read as a carbon or omitted) sit 0.5-0.7 apart
        if len(inside) >= 2 and all(0.15 <= g <= 0.45 for g in gaps) or \
                len(inside) == 2 and 0.5 <= gaps[0] <= 0.7:
            defects.append(f"solvent ({s}) multiplet printed in the list: {inside}")
            return [p for p in peaks if not lo <= p["v"] <= hi]
    return peaks


H_SIG = re.compile(r"(?P<a>-?\d{1,2}\.\d+)\s*(?:(?:-|to)\s*(?P<b>-?\d{1,2}\.\d+))?\s*"
                   r"\((?P<par>[^()]*(?:\([^()]*\)[^()]*)*)\)")


def parse_h(seg, defects):
    """1H list: `7.25 (dd, J = 8.1, 1.2 Hz, 2H)` in any field order. A signal
    is kept while only separators lie between it and the previous one."""
    seg = TERM.split(seg)[0]
    out, last = [], 0
    for m in H_SIG.finditer(seg):
        gap = seg[last:m.start()]
        if out and re.search(r"[A-Za-z]{3,}", gap.replace("and", "")):
            break
        if not out and re.search(r"[A-Za-z]{4,}", gap):
            break
        last = m.end()
        par = m.group("par")
        a = float(m.group("a"))
        b = float(m.group("b")) if m.group("b") else a
        mh = re.search(r"(\d+(?:\.\d+)?)\s*H\b", par)
        mult = None
        for tok in re.split(r"[,;]\s*", par):
            t = tok.strip()
            if re.fullmatch(r"(?:br\.?\s*)?(?:s|d|t|q|p|m|dd|dt|td|tt|ddd|dq|qd|dddd|"
                            r"ddt|dtd|tdd|sext|sept|hept|quint|quin|sex|app\s*\w+|br|bs|brs|"
                            r"[a-z]{1,6})", t):
                mult = t
                break
        # J values live between "J =" and "Hz" only: "J = 12.2, 10.3, 4.7 Hz",
        # "J = 8.0 Hz, J = 2.0 Hz", "3JHH = 7.1 Hz" -- never the "3" of "OCH2CH3)"
        js = []
        for g in re.findall(r"J[A-Za-z0-9\-–]{0,6}\s*(?:\([^)]*\))?\s*=\s*([\d.,\s]+?)\s*Hz", par):
            js += re.findall(r"\d{1,3}(?:\.\d+)?", g)
        tag = re.findall(r"\b(major|minor)\b", par)
        if re.search(r"\d\s*H\s*,?\s*major\s*\+\s*\d", par):
            tag = ["both"]
        out.append({"lo": min(a, b), "hi": max(a, b), "mult": mult,
                    "iso": tag[0] if tag else None,
                    "nH": float(mh.group(1)) if mh else None,
                    "J": [float(x) for x in js], "raw": m.group(0)[:120]})
    if out and any(s["nH"] is None for s in out):
        defects.append(f"{sum(s['nH'] is None for s in out)} signal(s) with no integral")
    return out


# ---------------------------------------------------------------- HRMS

FORM = r"(?:\[?\(?C\s?\d{1,3}\s?(?:H\s?\d{0,3})?(?:\s?\(?(?:[A-Z][a-z]?|\d{1,2}[A-Z][a-z]?)\)?\s?\d{0,3})*\)?\]?)"
MASS = r"(\d{2,4}\.\d{3,5})"
ION = re.compile(r"\[\s*M\s*(?:[+-]\s*[A-Za-z0-9]+\s*)*\]\s*[+-]?|\(\s*M\s*[+-]\s*[A-Za-z0-9]+\s*\)\s*[+-]?|M\s*[+-]\s*(?:H|Na|K|NH4|Li)\b|M\+?\.?\+")


def parse_hrms(seg):
    m = re.search(r"\b(?:HRMS|HR-?MS|Exact mass|High[- ]resolution)", seg)
    if not m:
        return None
    w = seg[m.start():m.start() + 320]
    masses = [(x.start(), float(x.group(1))) for x in re.finditer(MASS, w)]
    if len(masses) < 2:
        return {"raw": w[:200], "status": "no_masses"}
    fpos = w.lower().find("found")
    if fpos < 0:
        fpos = w.lower().find("obs")
    found = next((v for p, v in masses if p > fpos), masses[1][1]) if fpos >= 0 else masses[1][1]
    calc = next((v for p, v in masses if v != found), masses[0][1])
    # blank the masses first, or "C19H27NOSiCl 348.1545" reads as element Cl x348
    wf = re.sub(MASS, " # ", w)
    forms = [re.sub(r"[\s\[\]()]", "", f.group(0)) for f in re.finditer(FORM, wf)]
    forms = [f for f in forms if re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", f) and len(f) > 2]
    ion = ION.search(w)
    return {"raw": w[:200], "formula": forms[0] if forms else None,
            "ion": re.sub(r"\s", "", ion.group(0)) if ion else None,
            "calc": calc, "found": found}


ADDUCTS = {"H": "H", "Na": "Na", "K": "K", "Li": "Li", "NH4": "NH4", "Ag": "Ag"}
E_MASS = 0.000548579909


def neutral_formula(h):
    """Decide whether the printed formula is the ion or the neutral by mass,
    and return the NEUTRAL formula (molmass object) or None."""
    f = h.get("formula")
    if not f or not h.get("calc"):
        return None, "no_formula"
    try:
        F = Formula(f)
        mono = F.isotope.mass
    except Exception:
        return None, "bad_formula"
    calc = h["calc"]
    ion = (h.get("ion") or "").replace("M+1", "M+H").replace("M + 1", "M+H")
    add = re.search(r"M\s*\+\s*(NH4|Na|Li|Ag|K|H)", ion)
    sub = re.search(r"M\s*-\s*(H)\b", ion)
    tol = max(0.003, calc * 8e-6)

    comp = {k: v.count for k, v in F.composition().items()}
    # the most intense ion of a Br/Cl compound is often an 81Br / 37Cl
    # isotopologue: reporting it is legitimate, so allow +1.998 per heavy isotope
    heavy = min(comp.get("Br", 0) + comp.get("Cl", 0), 3)
    shifts = [k * 1.9975 for k in range(heavy + 1)]

    def hit(m):
        for s in shifts:
            for e in (0.0, -E_MASS, E_MASS):
                if abs(m + s + e - calc) < tol:
                    if s:
                        h["isotopologue"] = round(s / 1.9975)
                    return True
        return False

    if hit(mono):
        if add:
            try:
                return _minus(F, add.group(1)), "ion_formula"
            except ValueError:
                return F, "ion_formula?"
        if sub:
            return _plus(F, "H"), "ion_formula"
        return F, "neutral_M"
    # the printed formula is the NEUTRAL and the adduct is not in it -- stated
    # ion, or inferred when none was printed
    for a in ([add.group(1)] if add else []) + ["H", "Na", "K", "NH4", "Li"]:
        if hit(Formula(f + a).isotope.mass):
            h["adduct_excluded"] = a
            return F, "neutral_formula"
    # off by a small group: a typed formula (C30 for C32) or a dropped atom.
    # The printed formula is taken as the ion; report what makes it fit.
    for d in ("H", "H2", "C", "C2", "O", "CH2", "N", "F", "Na", "H3", "NH", "OH", "S", "Cl"):
        for sign in (+1, -1):
            try:
                G = Formula(f + d) if sign > 0 else _minus(F, d)
            except (ValueError, Exception):
                continue
            if hit(G.isotope.mass):
                h["formula_fix"] = ("+" if sign > 0 else "-") + d
                return F, "mass_mismatch"
    # formula written for [M+H] while the mass was computed for [M+Na]
    try:
        if hit(_minus(Formula(f + "Na"), "H").isotope.mass):
            h["formula_fix"] = "+Na-H (calc is the Na adduct)"
    except ValueError:
        pass
    return F, "mass_mismatch"


def _minus(F, grp):
    comp = {k: v.count for k, v in F.composition().items()}
    for el, n in Formula(grp).composition().items():
        comp[el] = comp.get(el, 0) - n.count
        if comp[el] < 0:
            raise ValueError
    return Formula("".join(f"{el}{n}" for el, n in comp.items() if n))


def _plus(F, grp):
    return Formula(F.formula + grp)


def counts(F):
    if F is None:
        return None
    c = {k: v.count for k, v in F.composition().items()}
    return c


# ---------------------------------------------------------------- headings

LABEL = r"(?:\d{1,3}[a-z]{0,2}'{0,2}(?:-[A-Za-z]{1,4})?|S-?\d{1,3}[a-z]?|SI-?\d{1,3}[a-z]?|[A-Z]{1,2}-?\d{1,3}[a-z]?|\d{1,3}[a-z]?-(?:SM|NH|[a-z]{1,3}))"
PROSE = re.compile(r"\b(?:was|were|is|are|added|stirred|solution|mixture|procedure|according|"
                   r"using|afford|afforded|gave|give|obtained|yield|equiv|mmol|mL|purified|"
                   r"prepared|synthesi[sz]ed|following|reaction|General|the|with|from|then)\b", re.I)
HEADER = re.compile(r"\b(?:Synthesis|Preparation|Characteri[sz]ation|Spectral|Spectroscopic|"
                    r"Experimental|Capture|data|Data|Products?|Hemiaminals|Substrates?|"
                    r"Intermediates?)\b")
CHEM = re.compile(r"(?:yl|ane|ene|yne|one|ol|ate|ide|ine|amide|acid|oxy|ium|al|ole|ane|ester|"
                  r"benz|phen|pyr|ind|quinol|furan|thio)", re.I)


def find_heading(pre):
    """Return (name, label, how). `pre` is the text between the previous
    block's end and this block's first announcement."""
    flat = re.sub(r"\s*\n\s*", " ", pre).strip()
    lines = [l.strip() for l in pre.split("\n")]

    def name_before(i, head):
        # the name ends at the label; a long name wraps, so walk back over
        # the lines it continues from until a blank, a sentence or prose
        parts, j = [head.strip()], i - 1
        while j >= 0 and len(parts) < 6:
            prev = lines[j]
            if (not prev or prev.endswith(".") or PROSE.search(prev) or HEADER.search(prev)
                    or re.search(r"\d+\.\d+|:\s|°|\bmp\b", prev)):
                break
            parts.insert(0, prev)
            j -= 1
        name = ""
        for p in parts:
            if not p:
                continue
            if name.endswith("-") and re.search(r"[a-z]{2}-$", name) and p[:1].islower() \
                    and not re.search(r"\b(?:tert|sec|iso|cis|trans|endo|exo|syn|anti|meso|neo)-$", name):
                name = name[:-1]           # a hyphenation at the margin ("inde-" / "ne")
                glue = ""
            # a margin wrap splits a word ("…inde" / "ne"): glue, don't space
            else:
                glue = "" if (not name or name.endswith("-") or
                              (name[-1].isalpha() and p[:1].islower() and len(lines[j + 1]) >= 50)) else " "
            name += glue + p
        return clean_name(name)

    def clean_name(name):
        # a hyphenation glued within one line: "…cyclopropa[a]In-dene"
        name = re.sub(r"(?i)(?<=[a-z]{2})-(?=dene$|ne$|ole$|ine$|ane$)", "", name)
        # a section header on the same line: "Synthesis of …", "Spectral data of products …"
        m = re.search(r"\b(?:of|Compound|Intermediate|products?)\s+(?=\S)", name)
        while m and HEADER.search(name[:m.start()] + " " + m.group(0)):
            name = name[m.end():]
            m = re.search(r"\b(?:of|Compound|Intermediate|products?)\s+(?=\S)", name)
        # section numbers, "Compound", lab-notebook codes "(WXH-3-164BP)"
        name = re.sub(r"^(?:\d+(?:[-.]\d+)*\.?\s+|Compound\s+|\([A-Z]{2,}[-\w]*\)\s*)", "", name)
        # labels from the structure drawing in front of the name: "OH tBu", "Bpin",
        # "CO2 iPr CO2 iPr", "nPrO2C CO2nPr" -- short or digit-bearing, no hyphen/bracket
        toks = name.split(" ")
        while len(toks) > 1 and re.fullmatch(r"[^-()\[\]]*", toks[0]) and (
                len(toks[0]) <= 4 or re.search(r"\d", toks[0])) and not re.fullmatch(
                r"(?i)(?:di|tri|bis)?(?:methyl|ethyl|allyl|benzyl)", toks[0]):
            toks = toks[1:]
        name = " ".join(toks)
        # fusion names broken at a space: "benzo[g] isoindolo", "prop[1] eno", "eno [1,2-a]"
        name = re.sub(r"\]\s+(?=[a-z])", "]", name)
        name = re.sub(r"(?<=[a-z])\s+(?=\[\d+(?:,\d+)*-[a-z]\])", "", name)
        return name.strip(" :")

    def name_ok(name, min_len=4):
        return (min_len <= len(name) <= 400 and not PROSE.search(name) and CHEM.search(name)
                and not re.search(r"[=:]\s|λ|\bnm\b|°", name))

    # the LAST "name (label)" before the data: an earlier one is a general
    # procedure's reagent ("Triethyl phosphite (3a)"), not this product
    found = None
    for i, ln in enumerate(lines):
        for m in re.finditer(r"\((?P<lab>" + LABEL + r")\)\s*[:.]?", ln):
            name = name_before(i, ln[:m.start()])
            if name_ok(name):
                found = (name, m.group("lab"), "name(label)")
    if found:
        return found
    # bare label after the name: "3-Hydroxy-3-phenylisoindolin-1-one 1a.1b Colorless solid"
    for i, ln in enumerate(lines):
        m = re.search(r"\s(?P<lab>" + LABEL + r")(?:\s*[.:](?:\d[a-z]?)?(?=\s|$)|\s*$)", ln)
        if m and re.search(r"[A-Za-z)\]]$", ln[:m.start()].rstrip()):
            name = name_before(i, ln[:m.start()])
            name = re.sub(r"^" + re.escape(m.group("lab")) + r"\s+", "", name)
            if name_ok(name, 8):
                return name, m.group("lab"), "name label"
    # label-only conventions: "1b Prepared ...", "Compound 3a", "to give S2 (", "afford 1a ("
    m = (re.search(r"(?:^|\n|\.\s)\s*(?:Compound\s+)?(?P<lab>" + LABEL + r")\s*[:.]?\s+"
                   r"(?:Prepared|Synthesi[sz]ed|Following|According|Obtained|was|The)\b", pre)
         or re.search(r"(?:afford(?:ed)?|give|gave|yield(?:ed)?|obtain(?:ed)?|furnish(?:ed)?|provide[ds]?)"
                      r"\s+(?:the\s+)?(?:title\s+)?(?:compound\s+|product\s+)?(?P<lab>" + LABEL + r")\b",
                      flat[-1500:]))
    if m:
        return None, m.group("lab"), "label_only"
    return None, None, "none"


# ---------------------------------------------------------------- blocks

def extract(path):
    npages, pages = pdf_text(path)
    text, pmap = "", []
    for pg, t in pages:
        pmap.append((len(text), pg))
        text += t + "\n"

    def page_of(pos):
        pg = 1
        for off, p in pmap:
            if off > pos:
                break
            pg = p
        return pg

    anns = []
    for m in ANN.finditer(text):
        nuc = m.group("nuc")
        rest = text[m.end():m.end() + 6000]
        if nuc == "1H":
            ok = re.match(r"\s*[^\dA-Za-z]{0,3}\s*-?\d{1,2}\.\d+\s*(?:-\s*\d{1,2}\.\d+\s*)?\(", rest)
        else:
            ok = re.match(r"\s*[^\dA-Za-z]{0,3}\s*-?\d{1,3}\.\d+\s*(?:-\s*-?\d{1,3}\.\d+\s*)?"
                          r"(?:\((?:[^()]|\([^()]*\))*\)\s*)?[,;.]", rest)
        anns.append((m.start(), m.end(), nuc, m.group("acq"), m.group("qual"), bool(ok)))
    data = [a[:5] for a in anns if a[5]]
    n_caption = len(anns) - len(data)

    blocks, cur, prev_end = [], None, 0
    for k, (s, e, nuc, acq, qual) in enumerate(data):
        gap = text[prev_end:s] if cur else ""
        new = (cur is None or nuc in cur["nmr"]
               or len(re.findall(r"[A-Za-z]{3,}", gap)) > 60)
        prev_end = e
        if new:
            if cur:
                blocks.append(cur)
            cur = {"start": s, "nmr": {}, "quals": []}
        stop = data[k + 1][0] if k + 1 < len(data) else min(len(text), e + 6000)
        seg = re.sub(r"\s+", " ", text[e:stop])
        defects = []
        mhz, solv = acq_info(acq)
        if nuc == "1H":
            sig = parse_h(seg, defects)
            body = {"signals": sig}
            if any(x["iso"] for x in sig):
                cur["quals"].append("major/minor tags")
        else:
            pk = parse_x(seg, defects)
            if nuc == "13C":
                pk = strip_solvent(pk, solv, defects)
            body = {"peaks": pk}
            if any(re.search(r"\b(?:major|minor)\b", p["note"]) for p in pk):
                cur["quals"].append("major/minor tags")
        if qual:
            cur["quals"].append(qual.strip("()"))
        cur["nmr"][nuc] = {"acq": (acq or "").strip("() ")[:120], "MHz": mhz, "solvent": solv,
                           **body, "defects": defects, "raw": TERM.split(seg)[0][:700]}
        cur["last_e"] = e
    if cur:
        blocks.append(cur)

    recs = []
    for k, b in enumerate(blocks):
        # the heading sits between the previous block's last datum and this
        # block: cut the previous block's list / HRMS / IR / rotation tail off
        lo = blocks[k - 1]["last_e"] if k else max(0, b["start"] - 2500)
        pre = text[lo:b["start"]]
        full = pre[-2500:]
        tails = list(DATA_TAIL.finditer(pre))
        if tails:
            pre = pre[tails[-1].end():]
        pre = pre[-2500:]
        name, label, how = find_heading(pre)
        if not name and pre != full:
            # some layouts put m.p./rotation/HPLC BETWEEN heading and NMR, so the
            # last "tail" belongs to this block: retry on the untrimmed run-up
            n2, l2, h2 = find_heading(full)
            if n2 or (l2 and not label):
                name, label, how, pre = n2, l2, h2, full
        # HRMS lives after the NMR, before the next block
        nxt = blocks[k + 1]["start"] if k + 1 < len(blocks) else len(text)
        after = re.sub(r"\s+", " ", text[b["start"]:min(nxt, b["start"] + 8000)])
        h = parse_hrms(after)
        rec = {"page": page_of(b["start"]), "label": label, "name": name, "heading": how,
               "nmr": b["nmr"], "pre_tail": pre[-400:]}
        cue = b["quals"] or [m.group(0) for m in MIXTURE.finditer(pre[-800:])
                             if not single_isomer(m, pre[-800:])]
        if cue:
            rec["mixture"] = cue[0]
        if h:
            F, fhow = neutral_formula(h) if "calc" in h else (None, h.get("status"))
            h["formula_status"] = fhow
            h["neutral"] = F.formula if F is not None else None
            if "calc" in h and h.get("formula"):
                try:
                    G = Formula(h["formula"])
                    h["printed_formula_mass"] = round(G.isotope.mass, 5)
                except Exception:
                    pass
            rec["hrms"] = h
        rec["checks"] = plaus(rec)
        recs.append(rec)
    funnel = {"pages": npages, "chars": len(text),
              "ann_all": len(anns), "ann_caption": n_caption,
              "ann_1H": sum(a[2] == "1H" for a in data), "ann_13C": sum(a[2] == "13C" for a in data),
              "blocks": len(recs),
              "with_1H": sum("1H" in r["nmr"] for r in recs),
              "with_13C": sum("13C" in r["nmr"] for r in recs),
              "with_hrms": sum("hrms" in r for r in recs),
              "hrms_formula": sum(bool(r.get("hrms", {}).get("neutral")) for r in recs),
              "with_label": sum(bool(r["label"]) for r in recs),
              "with_name": sum(bool(r["name"]) for r in recs),
              "C_ok": sum(r["checks"].get("C") == "ok" for r in recs),
              "C_checked": sum("C" in r["checks"] for r in recs),
              "H_ok": sum(r["checks"].get("H") == "ok" for r in recs),
              "H_checked": sum("H" in r["checks"] for r in recs),
              "mixture": sum(bool(r.get("mixture")) for r in recs)}
    return recs, funnel


def plaus(rec):
    """Extraction plausibility against the HRMS formula. C: Σ(nC) of the 13C list
    within [C/2, C] (symmetry merges, never adds). H: Σ integrals within the
    exchangeable allowance (N+O+S) of the formula's H."""
    out = {}
    nf = (rec.get("hrms") or {}).get("neutral")
    if not nf:
        return out
    try:
        c = counts(Formula(nf))
    except Exception:
        return out
    if "13C" in rec["nmr"] and c.get("C"):
        sc = sum(p["n"] for p in rec["nmr"]["13C"]["peaks"])
        out["C_list"], out["C_formula"] = sc, c["C"]
        out["C"] = "ok" if c["C"] / 2 <= sc <= c["C"] else ("over" if sc > c["C"] else "under")
        if out["C"] == "over" and rec.get("mixture") and sc <= 2 * c["C"]:
            out["C"] = "mixture"
    if "1H" in rec["nmr"] and c.get("H"):
        sig = rec["nmr"]["1H"]["signals"]
        if sig and all(s["nH"] is not None for s in sig):
            sh = sum(s["nH"] for s in sig)
            ex = c.get("N", 0) + c.get("O", 0) + c.get("S", 0)
            out["H_list"], out["H_formula"] = sh, c["H"]
            out["H"] = "ok" if abs(sh - c["H"]) <= max(ex, 0) or sh == c["H"] else (
                "over" if sh > c["H"] else "under")
            if out["H"] != "ok" and rec.get("mixture"):
                major = [s for s in sig if s.get("iso") in (None, "major", "both")]
                if any(s.get("iso") for s in sig):
                    sm = sum(s["nH"] for s in major if s.get("iso") != "both") + sum(
                        s["nH"] / 2 for s in major if s.get("iso") == "both")
                    out["H_major"] = sm
                    out["H"] = "ok" if abs(sm - c["H"]) <= ex else "mixture"
                elif sh > c["H"]:
                    out["H"] = "mixture"
    return out


FUNNEL_COLS = ["pages", "chars", "ann_all", "ann_caption", "ann_1H", "ann_13C", "blocks",
               "with_1H", "with_13C", "with_hrms", "hrms_formula", "with_label", "with_name",
               "C_checked", "C_ok", "H_checked", "H_ok", "mixture"]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fun = out / "funnel.tsv"
    if not fun.exists():
        fun.write_text("si\t" + "\t".join(FUNNEL_COLS) + "\tstatus\n", encoding="utf8")
    # "@list.txt" = one PDF path per line: 3,000 paths overflow the Windows
    # 32 KB command line
    args = []
    for a in sys.argv[2:]:
        args += Path(a[1:]).read_text(encoding="utf8").split() if a.startswith("@") else [a]
    for p in map(Path, args):
        try:
            recs, f = extract(p)
            (out / (p.stem + ".json")).write_text(json.dumps(recs, indent=1, ensure_ascii=False),
                                                  encoding="utf8")
            row = [p.stem] + [str(f[c]) for c in FUNNEL_COLS] + ["ok"]
        except Exception as e:
            row = [p.stem] + [""] * len(FUNNEL_COLS) + ["error:" + type(e).__name__ + ":" + str(e)[:80]]
        with open(fun, "a", encoding="utf8") as fh:
            fh.write("\t".join(row) + "\n")
        print("\t".join(row), flush=True)


if __name__ == "__main__":
    main()
