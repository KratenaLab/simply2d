"""The solvent classes shared by every store, trainer and predictor (SI S4.2, Table S4.2).

One int8 id per graph. 0 = unknown, a frozen zero embedding in the model, so an unknown solvent gives the solvent-blind
prediction. normalize() maps reported solvent strings (NMRexp spellings, nmrshiftdb2 labels, unicode subscripts) onto
the ids by looking for a known solvent token in the string; a string naming two solvents is mixed and shares the
"other" id.
"""
import re

NAMES = ["unknown", "CDCl3", "DMSO-d6", "CD3OD", "acetone-d6", "CD2Cl2", "C6D6",
         "CD3CN", "pyridine-d5", "D2O", "THF-d8", "DMF-d7", "other"]
ID = {n: i for i, n in enumerate(NAMES)}
N_SOLVENTS = len(NAMES)
UNKNOWN, OTHER = ID["unknown"], ID["other"]

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
# (regex on the lower-cased, subscript-folded, whitespace-stripped string) -> canonical name
_TOKENS = [
    (r"cdcl3|chloroform|cdcl-3", "CDCl3"),
    (r"dmso|dimethylsulph|dimethylsulf|c2d6so|\(cd3\)2so", "DMSO-d6"),
    (r"cd3od|methanol|meod|meoh-d", "CD3OD"),
    (r"cd3cocd3|acetone|\(cd3\)2co|c3d6o", "acetone-d6"),
    (r"cd2cl2|methylenchlorid|methylenechlorid|dichlorometh", "CD2Cl2"),
    (r"c6d6|benzene|benzol", "C6D6"),
    (r"cd3cn|acetonitril|cd3c≡n|cd3c=n", "CD3CN"),
    (r"c5d5n|pyridin", "pyridine-d5"),
    (r"d2o|deuteriumoxide|deuteriumoxid|water", "D2O"),
    (r"thf|tetrahydrofuran|c4d8o|c4d4o", "THF-d8"),
    (r"dmf|dimethylformamid|c3d7no", "DMF-d7"),
]
_UNKNOWN = {"", "nan", "<nan>", "none", "unknown", "unreported", "not_known", "notknown", "n/a", "na", "-"}
_MIXED_SEP = re.compile(r"\+|/|:|\band\b|\bor\b|,|;|\bin\b|mix")


def normalize(s):
    """Solvent string -> canonical name (one of NAMES)."""
    if s is None:
        return "unknown"
    t = str(s).translate(_SUB).strip().lower()
    if t in _UNKNOWN:
        return "unknown"
    u = re.sub(r"\s+", "", t)
    hits = []
    for rx, name in _TOKENS:
        if re.search(rx, u) and name not in hits:
            hits.append(name)
    if len(hits) == 1:
        # "CDCl3, TMS" is still CDCl3; a second solvent token is what makes it mixed
        return hits[0]
    if len(hits) > 1:
        return "other"          # mixed
    if u in ("mixed",):
        return "other"
    return "other"


def solvent_id(s):
    return ID[normalize(s)]


if __name__ == "__main__":
    tests = ["CDCl3", "CDCl₃", "Chloroform-D1 (CDCl3)", "CDCL3,TMS", "DMSO-d6", "Dimethylsulphoxide-D6 (DMSO-D6, C2D6SO)",
             "CD3COCD3", "acetone-d6", "Acetone-D6 ((CD3)2CO)", "Pyridin-D5 (C5D5N)", "C₅D₅N", "Deuteriumoxide (D2O)",
             "CDCl₃ + CD₃OD", "Chloroform-D1 (CDCl3) + Methanol-D4 (CD3OD)", "Unreported", "not_known", None, "CD3C≡N",
             "Tetrahydrofuran-D8 (THF-D8, C4D4O)", "TETRACHLORO-METHANE (CCl4)", "ethanol", "C+A", "Toluol-d8", "CD3CN or CDCL3"]
    for t in tests:
        print(f"  {str(t):55s} -> {normalize(t)}")
