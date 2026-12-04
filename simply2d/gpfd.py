"""Reader for the binary feature dump (.gpfd) written by rdkit_cip_dump.py.

Layout (little-endian): b"GPFD", uint32 version (1), uint32 n_mol, uint32 id
length, the featurizer id string, then per molecule int32 status, n_invalid,
n, E followed (status 0 only) by node, edge, src, dst, z, deg. read_gpfd returns
the featurizer id and a list with one entry per input line: None when the
featurizer could not parse/featurize it, else a dict with node (n,71) uint8,
edge (E,8) uint8, src/dst (E,) int32, z/deg (n,) uint8, n_invalid int.
Nodes are in SMILES appearance order (= RDKit atom order after RemoveHs).
"""
import struct

import numpy as np

NODE_DIM, EDGE_DIM = 71, 8


def read_gpfd(path):
    buf = open(path, "rb").read()
    if buf[:4] != b"GPFD":
        raise ValueError(f"{path}: not a GPFD file")
    ver, n_mol, ln = struct.unpack_from("<III", buf, 4)
    if ver != 1:
        raise ValueError(f"{path}: GPFD version {ver}")
    off = 16
    fid = buf[off:off + ln].decode()
    off += ln
    out = []
    for _ in range(n_mol):
        status, n_inv, n, E = struct.unpack_from("<iiii", buf, off)
        off += 16
        if status != 0:
            out.append(None)
            continue
        node = np.frombuffer(buf, np.uint8, n * NODE_DIM, off).reshape(n, NODE_DIM)
        off += n * NODE_DIM
        edge = np.frombuffer(buf, np.uint8, E * EDGE_DIM, off).reshape(E, EDGE_DIM)
        off += E * EDGE_DIM
        src = np.frombuffer(buf, np.int32, E, off)
        off += 4 * E
        dst = np.frombuffer(buf, np.int32, E, off)
        off += 4 * E
        z = np.frombuffer(buf, np.uint8, n, off)
        off += n
        deg = np.frombuffer(buf, np.uint8, n, off)
        off += n
        out.append(dict(node=node, edge=edge, src=src, dst=dst, z=z, deg=deg,
                        n_invalid=n_inv))
    if off != len(buf):
        raise ValueError(f"{path}: {len(buf) - off} trailing bytes")
    return fid, out


def bond_table(rec, perm=None):
    """{(min(u,v), max(u,v)): edge bits} over forward edges; node ids mapped
    through perm (perm[i] = reference atom index of node i) when given."""
    E = len(rec["src"]) // 2
    tab = {}
    for e in range(E):
        u, v = int(rec["src"][e]), int(rec["dst"][e])
        if perm is not None:
            u, v = perm[u], perm[v]
        tab[(min(u, v), max(u, v))] = rec["edge"][e].tobytes()
    return tab
