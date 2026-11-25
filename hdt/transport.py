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


def framework_neighbors(p_mob, p_fw, cell, k=8):
    """Indices (F, n_mob, k) of the k nearest framework atoms of each mobile atom, per frame.

    Periodic boundaries are handled by building a KD-tree over the framework
    and its 26 neighbouring images, which is valid while the k-th neighbour
    distance is below the smallest cell width.
    """
    from scipy.spatial import cKDTree

    cell = np.asarray(cell, dtype=float)
    inv = np.linalg.inv(cell)
    shifts = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)]) @ cell
    n_fw = p_fw.shape[1]
    out = np.empty((len(p_mob), p_mob.shape[1], k), dtype=np.int32)
    for f in range(len(p_mob)):
        fw = p_fw[f] - np.floor(p_fw[f] @ inv) @ cell
        mob = p_mob[f] - np.floor(p_mob[f] @ inv) @ cell
        tree = cKDTree((fw[None, :, :] + shifts[:, None, :]).reshape(-1, 3))
        _, idx = tree.query(mob, k=k)
        out[f] = idx % n_fw
    return out


def local_frame_dz(z_mob, z_fw, nbr, origins, L):
    """Axial displacement over lag L relative to the framework around the starting site.

    For every time origin the mean displacement of the k framework neighbours
    (selected at the origin) is subtracted from the displacement of the mobile
    atom. Rigid shifts of the surrounding lattice, such as those produced when
    a screw dislocation glides past, therefore do not count as diffusion.
    Returns (dz, used) with dz of shape (n_used_origins, n_mob).
    """
    origins = np.asarray(origins)
    used = origins + L < len(z_mob)
    o = origins[used]
    dz = z_mob[o + L] - z_mob[o]
    dfw = z_fw[o + L] - z_fw[o]
    ref = dfw[np.arange(len(o))[:, None, None], nbr[used]].mean(axis=2)
    return dz - ref, used


def shell_block_sums(dz2, r0, origin_frames, edges, n_blocks, n_frames):
    """Sum of squared displacements and sample counts per (time block, radial shell).

    Atoms are assigned to shells by their distance to the nearest core at the
    time origin; edges[0] must be 0 and the last edge acts as infinity.
    """
    ns = len(edges) - 1
    block = np.minimum((np.asarray(origin_frames) * n_blocks) // n_frames, n_blocks - 1)
    shell = np.digitize(r0, np.asarray(edges, dtype=float)[1:-1])
    idx = (block[:, None] * ns + shell).ravel()
    sums = np.bincount(idx, weights=dz2.ravel(), minlength=n_blocks * ns).reshape(n_blocks, ns)
    cnts = np.bincount(idx, minlength=n_blocks * ns).reshape(n_blocks, ns)
    return sums, cnts


def block_diffusion(sums, cnts, lag_ps, min_samples=50):
    """1D diffusivity per shell from MSD slopes, with block-averaged standard errors.

    sums, cnts: (n_lags, n_blocks, n_shells). Returns (D, err, msd, counts).
    """
    t = np.asarray(lag_ps, float)
    nl, nb, ns = sums.shape
    tot_s, tot_c = sums.sum(axis=1), cnts.sum(axis=1)
    msd = np.where(tot_c > 0, tot_s / np.maximum(tot_c, 1), np.nan)
    D = np.full(ns, np.nan)
    err = np.full(ns, np.nan)
    for s in range(ns):
        ok = tot_c[:, s] >= min_samples
        if ok.sum() >= 2:
            D[s] = fit_diffusion(t[ok], msd[ok, s])[0]
        per_block = []
        for b in range(nb):
            okb = cnts[:, b, s] >= max(2, min_samples // nb)
            if okb.sum() >= 2:
                per_block.append(fit_diffusion(t[okb], sums[okb, b, s] / cnts[okb, b, s])[0])
        if len(per_block) >= 2:
            err[s] = np.std(per_block, ddof=1) / np.sqrt(len(per_block))
    return D, err, msd, tot_c


def ratio_with_error(a, ea, b, eb):
    if not (np.isfinite(a) and np.isfinite(b)) or b <= 0:
        return np.nan, np.nan
    r = a / b
    rel2 = (ea / a) ** 2 + (eb / b) ** 2 if a != 0 else np.nan
    return r, abs(r) * np.sqrt(rel2) if np.isfinite(rel2) else np.nan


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
