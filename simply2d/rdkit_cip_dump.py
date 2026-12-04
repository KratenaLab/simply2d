"""Training features from RDKit (SI S4.1, Table S4.1): the SGNN 2022 featurisation (71 atom / 8 bond
one-hots, sgnn_reference.py) with CIP labels in the stereo columns instead of atom-numbering-relative parities:
    node 61 = R, 62 = S      rdCIPLabeler (rules 1-5); pseudo-asymmetric r/s get no bit
    edge 4  = Z,  5 = E
A molecule the labeler cannot finish (digraph cap, large cages) keeps all-zero stereo bits and is counted; a molecule
the featuriser cannot encode (element, charge or degree outside its lists) gets status 1 and the store drops it.
Writes the GPFD format read by build_store.py (gpfd.py). The paper stores use --aromaticity canonical
(rdkit_cip_dump_canonical.py).

usage: python rdkit_cip_dump.py <smiles.txt> <out.gpfd> [--threads N] [--aromaticity default|simple|canonical]
"""
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

FEATURIZER_ID_FMT = ("rdkit-cip-v1 (RDKit {ver}, sgnn_reference features, {arom} aromaticity"
                     "{rings}, "
                     "rdCIPLabeler stereo: node61=R node62=S edge4=Z edge5=E)")
AROMATICITY = "default"   # set by --aromaticity; read by the workers (fork-free: passed via initializer)


def _init(arom):
    global AROMATICITY
    AROMATICITY = arom


def featurize(smi):
    """-> (status, n_invalid, node u8, edge u8, src i32, dst i32, z u8, deg u8, cip_failed)"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdCIPLabeler
    from sgnn_reference import featurize_mol
    RDLogger.DisableLog("rdApp.*")
    if not smi:
        return (2,)
    try:
        if AROMATICITY == "simple":
            # RDKit's default aromaticity can depend on atom numbering in fused
            # macrocycles (a furan in a 13-ring was aromatic in 16 of 40 random
            # writings). The simple model (5- and 6-membered rings only) is
            # applied to a Kekule form with every input aromatic flag cleared.
            m = Chem.MolFromSmiles(smi, sanitize=False)
            if m is None:
                return (1,)
            # sanitize WITHOUT the default aromaticity pass: perceiving it
            # first and clearing it afterwards leaves a Kekule form that can
            # hide the very ring the simple model should find
            Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL
                             ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
            # Hs off BEFORE aromaticity and without re-sanitizing: RemoveHs'
            # own sanitize would try to kekulize a partly flagged fused system
            m = Chem.RemoveHs(m, sanitize=False)
            Chem.Kekulize(m, clearAromaticFlags=True)
            Chem.SetAromaticity(m, Chem.AromaticityModel.AROMATICITY_SIMPLE)
        elif AROMATICITY == "canonical":
            # featurize RDKit's CANONICAL SMILES and map back to the input's
            # atoms: every writing that canonicalizes to the same string gets
            # identical features by construction, whatever RDKit perception
            # does with atom order (aromaticity, SSSR ring sizes, CIP ties)
            m_in = Chem.MolFromSmiles(smi)
            if m_in is None:
                return (1,)
            m_in = Chem.RemoveHs(m_in)
            can = Chem.MolToSmiles(m_in)
            back = list(m_in.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
            m = Chem.MolFromSmiles(can)
            if m is None:
                return (1,)
            m = Chem.RemoveHs(m)
            if m.GetNumAtoms() != m_in.GetNumAtoms():
                return (1,)
        else:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                return (1,)
            Chem.SanitizeMol(m)
            m = Chem.RemoveHs(m)
        # no mark_stereo: the parity props stay absent, so featurize_mol
        # leaves columns 61/62 and edge 4/5 at zero for the CIP pass to fill
        node, src, dst, edge = featurize_mol(m)
        if AROMATICITY == "simple":
            # ring-size bits (63..68 = sizes 3..8) from the SYMMETRIZED SSSR:
            # RDKit's plain SSSR is not unique in cages, so IsInRingSize
            # depended on atom numbering (12 of 22k molecules)
            node[:, 63:69] = 0.0
            for ring in Chem.GetSymmSSSR(m):
                if 3 <= len(ring) <= 8:
                    node[list(ring), 63 + len(ring) - 3] = 1.0
    except Exception:
        return (1,)
    cip_failed = 0
    try:
        rdCIPLabeler.AssignCIPLabels(m)
        for a in m.GetAtoms():
            c = a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else ""
            if c == "R":
                node[a.GetIdx(), 61] = 1.0
            elif c == "S":
                node[a.GetIdx(), 62] = 1.0
        nb = m.GetNumBonds()
        for k, b in enumerate(m.GetBonds()):
            c = b.GetProp("_CIPCode") if b.HasProp("_CIPCode") else ""
            col = 4 if c == "Z" else 5 if c == "E" else None
            if col is not None:
                edge[k, col] = 1.0
                edge[nb + k, col] = 1.0
    except RuntimeError:
        cip_failed = 1
    if AROMATICITY == "canonical":
        # canonical atom k is input atom back[k]
        back = np.asarray(back)
        node_in = np.empty_like(node)
        node_in[back] = node
        node, src, dst = node_in, back[src], back[dst]
        m = m_in
    z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], np.uint8)
    deg = np.array([a.GetDegree() for a in m.GetAtoms()], np.uint8)
    return (0, 0, node.astype(np.uint8), edge.astype(np.uint8),
            src.astype(np.int32), dst.astype(np.int32), z, deg, cip_failed)


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit("usage: rdkit_cip_dump.py <smiles.txt> <out.gpfd> [--threads N] [--stereo cip]")
    threads = 16
    arom = args[args.index("--aromaticity") + 1] if "--aromaticity" in args else "default"
    assert arom in ("default", "simple", "canonical"), arom
    if "--threads" in args:
        threads = int(args[args.index("--threads") + 1])
    if "--stereo" in args and args[args.index("--stereo") + 1] != "cip":
        sys.exit("rdkit_cip_dump writes CIP stereo only")
    from rdkit import rdBase
    label = {"default": "default", "simple": "simple",
             "canonical": "default"}[arom]
    extra = {"default": "", "simple": " + symmetrized-SSSR ring sizes",
             "canonical": ", computed on the RDKit canonical SMILES and mapped back"}[arom]
    fid = FEATURIZER_ID_FMT.format(ver=rdBase.rdkitVersion, arom=label, rings=extra).encode()
    smiles = [s.rstrip("\r ") for s in Path(args[0]).read_text(encoding="ascii").split("\n")]
    if smiles and smiles[-1] == "":
        smiles.pop()
    n_bad = n_cipfail = 0
    with open(args[1], "wb") as out, Pool(threads, initializer=_init, initargs=(arom,)) as pool:
        out.write(b"GPFD" + struct.pack("<III", 1, len(smiles), len(fid)) + fid)
        for r in pool.imap(featurize, smiles, chunksize=256):
            if r[0] != 0:
                out.write(struct.pack("<iiii", r[0], 0, 0, 0))
                n_bad += 1
                continue
            _, n_inv, node, edge, src, dst, z, deg, cf = r
            out.write(struct.pack("<iiii", 0, n_inv, node.shape[0], src.shape[0]))
            for arr in (node, edge, src, dst, z, deg):
                out.write(np.ascontiguousarray(arr).tobytes())
            n_cipfail += cf
    print(f"featurized {len(smiles)} molecules: {n_bad} failed, {n_cipfail} with the CIP "
          f"labeler unable to finish (stereo bits left empty) -> {args[1]}")


if __name__ == "__main__":
    main()
