"""Sphere codes (HOSE-type) of one atom, for the lookup baseline of the heteronucleus tables (SI S7.5).

For a target atom, each breadth-first shell out to radius r is described by the sorted multiset of (element, formal
charge, aromatic, in ring, bond order to the previous shell) of its atoms; the code at radius r joins the shells 0..r.
Two atoms with the same code have the same constitution out to r bonds. This is the flat shell code: a shell records
which atoms sit at distance r, not which neighbour they hang off.
"""


def sphere_code(mol, idx, max_r):
    """List of shell descriptions, index 0 = the atom itself."""
    def desc(a, border):
        return (a.GetSymbol(), a.GetFormalCharge(), int(a.GetIsAromatic()), int(a.IsInRing()), border)

    seen = {idx}
    shells = [[desc(mol.GetAtomWithIdx(idx), 0)]]
    frontier = [idx]
    for _ in range(max_r):
        nxt, items = [], []
        for i in frontier:
            for b in mol.GetAtomWithIdx(i).GetBonds():
                j = b.GetOtherAtomIdx(i)
                if j in seen:
                    continue
                seen.add(j)
                nxt.append(j)
                items.append(desc(mol.GetAtomWithIdx(j), round(b.GetBondTypeAsDouble() * 2)))
        shells.append(sorted(items))
        frontier = nxt
        if not frontier:
            break
    return shells


def codes_at_radii(mol, idx, max_r):
    """{radius: code string} for radius 1..max_r (a molecule smaller than max_r repeats its last code)."""
    shells = sphere_code(mol, idx, max_r)
    out, acc = {}, str(shells[0])
    for r in range(1, max_r + 1):
        if r < len(shells):
            acc = acc + "|" + str(shells[r])
        out[r] = acc
    return out
