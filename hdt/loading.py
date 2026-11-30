"""Quasi-static shear loading of a screw-dislocation quadrupole.

The line (and b) is along z. A homogeneous simple shear u_z = gamma (r . n),
with n the glide-plane normal in the cross-section, produces the resolved
shear stress sigma_nz that drives both dislocations along the glide
direction g (in opposite senses, since their Burgers vectors are opposite).

Core positions are obtained by fitting the elastic screw field of the
quadrupole to the out-of-plane displacements of the framework atoms, so the
tracking does not depend on a structural fingerprint of the core.
"""

import numpy as np

from .screw import min_image_2d, screw_dipole_uz


def apply_shear(atoms, n, dgamma):
    """Add the simple shear u_z = dgamma (r . n) to positions and cell (in place)."""
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    C = atoms.cell.array.copy()
    C[:, 2] += dgamma * (C @ n)
    p = atoms.positions.copy()
    p[:, 2] += dgamma * (p @ n)
    atoms.set_cell(C, scale_atoms=False)
    atoms.positions = p


def resolved_shear_stress(atoms, n):
    """sigma_nz in GPa (ASE sign convention: positive for positive shear strain)."""
    s = atoms.get_stress(voigt=False)
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    return float(n @ s[:, 2]) * 160.21766208


def displacement_field(atoms, perfect, mask):
    """Reference in-plane positions and out-of-plane displacements of the masked atoms.

    The perfect crystal is mapped to the current cell through fractional
    coordinates, so homogeneous strains (cell relaxation, applied shear,
    boundary tilt) appear only as terms linear in x and y.
    """
    ref = perfect.get_scaled_positions(wrap=False)[mask] @ atoms.cell.array
    return ref[:, :2], atoms.positions[mask, 2] - ref[:, 2]


def fit_cores(xy, uz, A, b, guess, nimg=4):
    """Least-squares fit of the quadrupole screw field plus a linear term.

    Residuals are taken modulo b, and a soft-l1 loss limits the weight of
    atoms in the cores. Returns the fitted core positions (2, 2) and the rms
    residual (A).
    """
    from scipy.optimize import least_squares

    A = np.asarray(A, float)
    xy = np.asarray(xy, float)
    xm = xy - xy.mean(0)

    def resid(p):
        cores = p[:4].reshape(2, 2)
        u = screw_dipole_uz(xy, A, cores, b, nimg=nimg) + xm @ p[4:6] + p[6]
        r = uz - u
        return r - b * np.round(r / b)

    g = np.asarray(guess, float).ravel()
    # linear terms and offset: solve by circular regression at the guess
    r0 = uz - screw_dipole_uz(xy, A, g.reshape(2, 2), b, nimg=nimg)
    off = b * np.angle(np.mean(np.exp(2j * np.pi * r0 / b))) / (2 * np.pi)
    p0 = np.r_[g, 0.0, 0.0, off]
    sol = least_squares(resid, p0, loss="soft_l1", f_scale=0.1 * b, x_scale="jac")
    cores = sol.x[:4].reshape(2, 2)
    return cores, float(np.sqrt(np.mean(sol.fun ** 2)))


def core_shift(cores, cores0, A, g):
    """Displacement of each core along g (minimum image), A."""
    d = min_image_2d(np.asarray(cores) - np.asarray(cores0), A)
    return d @ np.asarray(g)[:2]
