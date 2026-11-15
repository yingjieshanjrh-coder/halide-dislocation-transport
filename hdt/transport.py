"""Trajectory analysis: MSD, region-resolved diffusion near dislocation cores, Arrhenius fits.

Positions are expected unwrapped, shape (n_frames, n_atoms, 3), in Angstrom,
with the line direction along z. Times are in ps.
"""

import numpy as np

from .screw import min_image_2d

KB_EV = 8.617333262e-5


def remove_drift(pos, ref_mask):
    """Subtract the displacement of the reference sublattice's centre of mass."""
    com = pos[:, ref_mask, :].mean(axis=1)
    return pos - (com - com[0])[:, None, :]


def msd_components(pos, lags):
    """Mean-squared displacement per Cartesian component for integer frame lags.

    Returns an array (len(lags), 3) averaged over atoms and all time origins.
    """
    out = np.zeros((len(lags), 3))
    for i, L in enumerate(lags):
        d = pos[L:] - pos[:-L]
        out[i] = (d ** 2).mean(axis=(0, 1))
    return out


def fit_diffusion(lag_ps, msd, dim=1):
    """Slope fit MSD = 2 * dim * D * t + c. Returns (D in A^2/ps, stderr)."""
    t = np.asarray(lag_ps, float)
    y = np.asarray(msd, float)
    if len(t) < 2:
        return np.nan, np.nan
    A = np.c_[t, np.ones_like(t)]
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope = coef[0]
    if len(t) > 2:
        resid = y - A @ coef
        s2 = resid @ resid / (len(t) - 2)
        cov = s2 * np.linalg.inv(A.T @ A)
        err = np.sqrt(cov[0, 0])
    else:
        err = np.nan
    return slope / (2 * dim), err / (2 * dim)


def distance_to_cores(xy, cores, A):
    """Minimum 2D distance of each atom to any core.

    xy: (F, N, 2); cores: (F, K, 2); A: 2x2 projected lattice.
    Returns r (F, N).
    """
    F, N, _ = xy.shape
    r = np.full((F, N), np.inf)
    for k in range(cores.shape[1]):
        d = min_image_2d((xy - cores[:, k][:, None, :]).reshape(-1, 2), A).reshape(F, N, 2)
        r = np.minimum(r, np.linalg.norm(d, axis=2))
    return r


def stays_inside(member, L):
    """True where an atom is inside a region for every frame in [t0, t0 + L].

    member: (F, N) bool. Returns (F - L, N) bool.
    """
    out = (~member).astype(np.int32)
    c = np.zeros((out.shape[0] + 1, out.shape[1]), dtype=np.int32)
    np.cumsum(out, axis=0, out=c[1:])
    return (c[L + 1:] - c[:-L - 1]) == 0


def shell_axial_msd(pos, r, edges, lags):
    """Axial (z) MSD of atoms that remain within each radial shell for the whole lag.

    Returns (msd, counts) with shapes (n_shells, n_lags).
    """
    ns = len(edges) - 1
    msd = np.full((ns, len(lags)), np.nan)
    cnt = np.zeros((ns, len(lags)), dtype=np.int64)
    z = pos[..., 2]
    for s in range(ns):
        member = (r >= edges[s]) & (r < edges[s + 1])
        for j, L in enumerate(lags):
            if L >= len(z):
                continue
            keep = stays_inside(member, L)
            n = int(keep.sum())
            cnt[s, j] = n
            if n:
                dz = z[L:] - z[:-L]
                msd[s, j] = float((dz[keep] ** 2).mean())
    return msd, cnt


def radial_density(r, n_cores, line_length, bins, mean_density):
    """Li number density vs distance to the nearest core, normalised by the cell average.

    Valid only for radii below half the smallest core-core separation, where
    the circles around different cores do not overlap.
    """
    F = r.shape[0]
    h, e = np.histogram(r.ravel(), bins=bins)
    area = n_cores * np.pi * (e[1:] ** 2 - e[:-1] ** 2)
    rho = h / (F * line_length * area)
    return 0.5 * (e[1:] + e[:-1]), rho / mean_density


def arrhenius(T, D):
    """Fit ln D = ln D0 - Ea / (kB T). Returns dict with Ea (eV), its stderr and D0."""
    T = np.asarray(T, float)
    D = np.asarray(D, float)
    ok = np.isfinite(D) & (D > 0)
    if ok.sum() < 2:
        return {"Ea": np.nan, "Ea_err": np.nan, "D0": np.nan, "n": int(ok.sum())}
    x = 1.0 / (KB_EV * T[ok])
    y = np.log(D[ok])
    A = np.c_[x, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    err = np.nan
    if ok.sum() > 2:
        resid = y - A @ coef
        s2 = resid @ resid / (ok.sum() - 2)
        err = float(np.sqrt((s2 * np.linalg.inv(A.T @ A))[0, 0]))
    return {"Ea": float(-coef[0]), "Ea_err": err, "D0": float(np.exp(coef[1])), "n": int(ok.sum())}
