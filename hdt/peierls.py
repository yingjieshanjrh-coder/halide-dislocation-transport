"""Glide geometry and endpoint construction for Peierls-barrier calculations.

The dislocation line (and b, for a screw) lies along z of the oriented cell.
For a glide plane (hkl) containing b, the glide direction g lies in the
cross-section, perpendicular to the plane normal. The Peierls period is the
shortest component along g of a lattice translation lying in the plane.
"""

import numpy as np

from . import lattice


def in_plane_shortest(cell, hkl, nmax=4):
    """Shortest lattice vector lying in plane (hkl), as integer indices."""
    idx, cart = lattice.lattice_vectors(cell, nmax)
    ok = idx @ np.asarray(hkl) == 0
    i = np.argmin(np.where(ok, np.linalg.norm(cart, axis=1), np.inf))
    v = idx[i]
    g = np.gcd.reduce(np.abs(v[v != 0]))
    return v // g


def glide_geometry(bulk_cell, P, hkl, b_idx, nmax=6, min_step=0.3):
    """Plane normal and glide direction in the rotated (line = z) frame, and the period.

    Returns dict with normal (3,), g (3,), period (A) and the lattice vector giving it.
    """
    bulk_cell = np.asarray(bulk_cell, float)
    hkl = np.asarray(hkl, int)
    b_idx = np.asarray(b_idx, int)
    if hkl @ b_idx != 0:
        raise ValueError(f"Burgers vector {b_idx.tolist()} does not lie in plane {hkl.tolist()}")
    R = lattice.rotation_to_line_frame(np.asarray(P) @ bulk_cell)
    recip = np.linalg.inv(bulk_cell).T
    n = (hkl @ recip) @ R.T
    n /= np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    g = np.cross(n, z)
    g /= np.linalg.norm(g)
    idx, cart = lattice.lattice_vectors(bulk_cell, nmax)
    inplane = idx @ hkl == 0
    comp = np.abs((cart @ R.T) @ g)
    comp = np.where(inplane & (comp > min_step), comp, np.inf)
    k = int(np.argmin(comp))
    return {"normal": n, "g": g, "period": float(comp[k]), "period_vector": idx[k].tolist(),
            "R": R}


def reduce_along_line(pos_final, pos_initial, b):
    """Shift each final z by multiples of b so that it is closest to the initial z.

    The screw displacement field is defined modulo b, and b is a lattice
    translation, so this only relabels equivalent atoms; it keeps the
    endpoint-to-endpoint displacements short for the elastic band.
    """
    out = np.array(pos_final, float)
    dz = out[:, 2] - pos_initial[:, 2]
    out[:, 2] -= b * np.round(dz / b)
    return out


def path_profile(energies, positions, cell, n_line, line_length, b, period):
    """Energy per dislocation per length along the band and the Peierls stress estimate.

    energies: (N,) eV; positions: list of (natoms, 3); the reaction coordinate
    is the cumulative minimum-image distance between images, scaled so that the
    full path corresponds to one Peierls period. The steepest-slope stress
    depends on that mapping; the sinusoidal estimate depends only on the barrier.
    """
    E = np.asarray(energies, float)
    cell = np.asarray(cell, float)
    inv = np.linalg.inv(cell)
    s = [0.0]
    for a, c in zip(positions[:-1], positions[1:]):
        d = (np.asarray(c) - np.asarray(a)) @ inv
        d -= np.round(d)
        s.append(s[-1] + np.linalg.norm(d @ cell))
    s = np.asarray(s)
    x = period * s / s[-1] if s[-1] > 0 else np.linspace(0, period, len(E))
    e = (E - E[0]) / (n_line * line_length)          # eV per A of one dislocation
    if len(e) > 3 and np.all(np.diff(x) > 0):
        # the profile is periodic over one Peierls period: periodic cubic spline,
        # finite differences between a few images underestimate the steepest slope
        from scipy.interpolate import CubicSpline
        ep = e.copy()
        ep[-1] = ep[0]
        xf = np.linspace(0, x[-1], 2001)
        slope = CubicSpline(x, ep, bc_type="periodic")(xf, 1)
    else:
        slope = np.gradient(e, x) if len(e) > 2 else np.diff(e) / np.diff(x)
    tau = np.max(np.abs(slope)) / b                   # eV/A^3
    # independent of the reaction coordinate: E(x) = dE/2 (1 - cos 2 pi x / period)
    tau_sine = np.pi * e.max() / (b * period)
    return {"x": x.tolist(), "e_eV_per_A": e.tolist(), "barrier_meV_per_A": float(1000 * e.max()),
            "end_difference_meV_per_A": float(1000 * e[-1]),
            "peierls_stress_GPa": float(tau * 160.21766),
            "peierls_stress_sine_GPa": float(tau_sine * 160.21766)}


def equivalent_endpoint(atoms, t_frac, b=None):
    """Copy of ``atoms`` rigidly translated by the crystal vector t (fractional in the
    cell), with atoms re-matched species by species to their nearest counterpart.

    A rigid translation leaves the energy unchanged. The matching is a one-to-one
    assignment under the full minimum-image convention, so the result is the
    same set of positions modulo the cell (no two atoms can coincide); atoms far
    from the cores barely move while the cores are displaced by t relative to
    the lattice. ``b`` is accepted for backward compatibility and not used.
    Returns (new_atoms, largest displacement).
    """
    from scipy.optimize import linear_sum_assignment

    cell = atoms.cell.array
    inv = np.linalg.inv(cell)
    p = atoms.positions
    q = p - np.asarray(t_frac) @ cell
    sym = np.array(atoms.get_chemical_symbols())
    new = p.copy()
    for s in np.unique(sym):
        idx = np.where(sym == s)[0]
        f = (q[idx][None, :, :] - p[idx][:, None, :]) @ inv
        f -= np.round(f)
        d = f @ cell
        cost = np.einsum("ijk,ijk->ij", d, d)
        rows, cols = linear_sum_assignment(cost)
        new[idx[rows]] = p[idx[rows]] + d[rows, cols]
    out = atoms.copy()
    out.positions = new
    check_same_structure(out, q, cell, sym)
    disp = np.linalg.norm(new - p, axis=1)
    return out, float(disp.max())


def check_same_structure(atoms, q, cell, sym, tol=1e-6):
    """Raise if ``atoms`` is not the position set ``q`` (same species) modulo the cell."""
    from scipy.spatial import cKDTree

    inv = np.linalg.inv(cell)
    fa = (atoms.positions @ inv) % 1.0
    fq = (q @ inv) % 1.0
    have = np.array(atoms.get_chemical_symbols())
    for s in np.unique(sym):
        a = fa[have == s]
        b = fq[sym == s]
        if len(a) != len(b):
            raise RuntimeError("endpoint construction changed the composition")
        tree = cKDTree(b, boxsize=1.0 + 1e-12)
        dist, j = tree.query(a % 1.0)
        if np.unique(j).size != len(a) or dist.max() > tol:
            raise RuntimeError("endpoint construction is not a translated copy of the valley "
                               f"structure ({s}: max mismatch {dist.max():.2e})")
