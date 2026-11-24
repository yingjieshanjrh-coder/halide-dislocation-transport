"""Integer-lattice helpers used to build oriented supercells.

All index vectors are expressed in the basis of the input (bulk) cell, so that
``cart = idx @ cell`` with ``cell`` holding lattice vectors as rows.
"""

import numpy as np


def lattice_vectors(cell, nmax=4):
    """Return all non-zero integer vectors with |components| <= nmax and their Cartesian form."""
    r = np.arange(-nmax, nmax + 1)
    idx = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
    idx = idx[np.any(idx != 0, axis=1)]
    return idx, idx @ np.asarray(cell, dtype=float)


def reduce_hkl(hkl):
    hkl = np.asarray(hkl, dtype=int)
    g = np.gcd.reduce(np.abs(hkl[hkl != 0])) if np.any(hkl) else 1
    return hkl // g


def interplanar_spacing(cell, hkl):
    recip = np.linalg.inv(np.asarray(cell, dtype=float)).T  # rows b_i with a_i . b_j = delta_ij
    return 1.0 / np.linalg.norm(np.asarray(hkl, dtype=float) @ recip)


def plane_basis(cell, hkl, nmax=6):
    """Two short in-plane lattice vectors and a stacking vector for plane (hkl).

    Returns integer rows (v1, v2, v3) with v1, v2 in the plane and hkl . v3 = 1,
    ordered so that det([v1, v2, v3] @ cell) > 0.
    """
    hkl = reduce_hkl(hkl)
    idx, cart = lattice_vectors(cell, nmax)
    dots = idx @ hkl
    inplane = dots == 0
    if inplane.sum() < 2:
        raise ValueError(f"no in-plane lattice vectors found for {hkl}")
    ii, cc = idx[inplane], cart[inplane]
    order = np.argsort(np.linalg.norm(cc, axis=1))
    ii, cc = ii[order], cc[order]
    v1, c1 = ii[0], cc[0]
    v2 = None
    for v, c in zip(ii[1:], cc[1:]):
        if np.linalg.norm(np.cross(c1, c)) > 1e-6 * np.linalg.norm(c1) * np.linalg.norm(c):
            v2, c2 = v, c
            break
    if v2 is None:
        raise ValueError(f"could not find two independent in-plane vectors for {hkl}")
    normal = np.cross(c1, c2)
    normal /= np.linalg.norm(normal)

    stack = dots == 1
    if not np.any(stack):
        raise ValueError(f"no stacking vector with hkl.v = 1 found for {hkl}; increase nmax")
    si, sc = idx[stack], cart[stack]
    lateral = np.linalg.norm(sc - np.outer(sc @ normal, normal), axis=1)
    v3 = si[np.argmin(lateral)]

    if np.linalg.det(np.array([v1, v2, v3]) @ cell) < 0:
        v1, v2 = v2, v1
    return np.array([v1, v2, v3], dtype=int)


def screw_supercell_matrix(cell, b_idx, cross_section=40.0, min_line=10.0, nmax=5, max_cos=0.35,
                           min_width=15.0):
    """Integer matrix P (rows) for a supercell with its third vector along b.

    The first two rows are chosen so that their projections onto the plane
    normal to b are short and close to orthogonal, then repeated to reach
    roughly ``cross_section`` Angstrom. Returns (P, info).
    """
    cell = np.asarray(cell, dtype=float)
    b_idx = np.asarray(b_idx, dtype=int)
    b = b_idx @ cell
    bl = np.linalg.norm(b)
    bhat = b / bl
    idx, cart = lattice_vectors(cell, nmax)
    norms = np.linalg.norm(cart, axis=1)
    cosb = np.abs(cart @ bhat) / norms
    perp = cart - np.outer(cart @ bhat, bhat)
    plen = np.linalg.norm(perp, axis=1)

    ok = cosb < max_cos
    if ok.sum() < 2:
        raise ValueError("no lattice vectors nearly perpendicular to b; increase nmax or max_cos")
    cand = np.where(ok)[0]
    cand = cand[np.argsort(plen[cand])]
    i1 = cand[0]
    p1 = perp[i1] / plen[i1]
    i2 = None
    for j in cand[1:]:
        c = abs(perp[j] @ p1) / plen[j]
        if c < max_cos and abs(np.linalg.det(np.array([idx[i1], idx[j], b_idx]))) > 0:
            i2 = j
            break
    if i2 is None:
        raise ValueError("could not find a second transverse lattice vector")

    # repeat each transverse vector to roughly cross_section, but never below
    # min_width (twice a typical model cutoff); long vectors may stay single
    def repeats(length):
        return max(1, int(round(cross_section / length)), int(np.ceil(min_width / length)))

    n1, n2 = repeats(plen[i1]), repeats(plen[i2])
    nl = max(1, int(np.ceil(min_line / bl)))
    P = np.array([n1 * idx[i1], n2 * idx[i2], nl * b_idx], dtype=int)
    if np.linalg.det(P.astype(float)) < 0:
        P[1] *= -1
    info = {
        "a1_idx": idx[i1].tolist(), "a2_idx": idx[i2].tolist(), "b_idx": b_idx.tolist(),
        "repeats": [n1, n2, nl], "b_length": float(bl),
        "det": int(round(abs(np.linalg.det(P.astype(float))))),
    }
    return P, info


def rotation_to_line_frame(cell):
    """Rotation R (rows = new axes) putting cell[2] on z and cell[0] in the xz plane."""
    cell = np.asarray(cell, dtype=float)
    z = cell[2] / np.linalg.norm(cell[2])
    x = cell[0] - (cell[0] @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])
