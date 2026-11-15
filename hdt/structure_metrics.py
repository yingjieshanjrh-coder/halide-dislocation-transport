"""Centro-symmetry parameter and dislocation-core tracking on the anion sublattice."""

import numpy as np

from .screw import min_image_2d


def min_image_3d(d, cell):
    cell = np.asarray(cell, dtype=float)
    f = d @ np.linalg.inv(cell)
    f -= np.round(f)
    return f @ cell


def centrosymmetry(pos, cell, n_neighbors=12, chunk=256):
    """Centro-symmetry parameter (sum of the N/2 smallest |R_i + R_j|^2, as in LAMMPS).

    Brute-force minimum image; intended for a few thousand atoms in cells whose
    shortest width exceeds twice the neighbour distance.
    """
    pos = np.asarray(pos, dtype=float)
    n = len(pos)
    out = np.empty(n)
    iu = np.triu_indices(n_neighbors, k=1)
    half = n_neighbors // 2
    for s in range(0, n, chunk):
        p = pos[s:s + chunk]
        d = min_image_3d(pos[None, :, :] - p[:, None, :], cell)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        rows = np.arange(len(p))
        r2[rows, np.arange(s, s + len(p))] = np.inf
        nn = np.argpartition(r2, n_neighbors, axis=1)[:, :n_neighbors]
        R = np.take_along_axis(d, nn[:, :, None], axis=1)  # (m, N, 3)
        S = R[:, iu[0], :] + R[:, iu[1], :]
        v = np.einsum("ijk,ijk->ij", S, S)
        v.sort(axis=1)
        out[s:s + chunk] = v[:, :half].sum(axis=1)
    return out


def locate_cores(xy, csp, threshold, guesses, A, r_track=8.0, n_iter=5):
    """Refine core positions from atoms whose CSP exceeds ``threshold``.

    Each flagged atom is attached to the nearest current core estimate (2D
    minimum image) if it lies within ``r_track``; the core moves to the mean
    position of its atoms. Cores with no flagged atoms keep their guess.
    Returns (cores, counts).
    """
    cores = np.array(guesses, dtype=float).copy()
    sel = np.where(csp > threshold)[0]
    counts = np.zeros(len(cores), dtype=int)
    if len(sel) == 0:
        return cores, counts
    pts = np.asarray(xy, dtype=float)[sel]
    for _ in range(n_iter):
        d = np.stack([min_image_2d(pts - c, A) for c in cores])  # (K, M, 2)
        r = np.linalg.norm(d, axis=2)
        owner = np.argmin(r, axis=0)
        new = cores.copy()
        for k in range(len(cores)):
            m = (owner == k) & (r[k] < r_track)
            counts[k] = int(m.sum())
            if counts[k]:
                new[k] = cores[k] + d[k, m].mean(axis=0)
        if np.allclose(new, cores, atol=1e-3):
            cores = new
            break
        cores = new
    return cores, counts
