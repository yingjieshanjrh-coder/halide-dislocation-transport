"""Displacement field for a periodic quadrupolar arrangement of screw dislocations.

The line direction is z. Two cores of opposite sign sit at ``cores[0]`` and
``cores[1]``; the branch cuts of the individual angle functions are aligned
with the dipole vector so that they cancel outside the segment joining the
cores. Periodic images are summed explicitly over a finite symmetric block,
and the remaining incompatibility across the cell boundary is absorbed by a
cell tilt computed with ``boundary_tilt``.
"""

import numpy as np


def min_image_2d(dxy, A):
    """Minimum-image 2D vectors for a lattice with rows A (2x2)."""
    A = np.asarray(A, dtype=float)
    f = dxy @ np.linalg.inv(A)
    f -= np.round(f)
    return f @ A


def screw_dipole_uz(xy, A, cores, b, nimg=4, signs=(1.0, -1.0)):
    xy = np.atleast_2d(np.asarray(xy, dtype=float))
    A = np.asarray(A, dtype=float)
    cores = np.asarray(cores, dtype=float)
    d = cores[1] - cores[0]
    e1 = d / np.linalg.norm(d)
    e2 = np.array([-e1[1], e1[0]])
    uz = np.zeros(len(xy))
    rng = range(-nimg, nimg + 1)
    for i in rng:
        for j in rng:
            T = i * A[0] + j * A[1]
            for c, s in zip(cores, signs):
                r = xy - c - T
                uz += s * np.arctan2(r @ e2, r @ e1)
    return b * uz / (2.0 * np.pi)


def boundary_tilt(field, A, b, nsample=4000, seed=0):
    """Out-of-plane mismatch across each periodic boundary, modulo b.

    For a field u(x, y) the periodic image of a point at r + A[k] must sit at
    height u(r) + t_k (mod b). The tilt t_k is taken as the circular mean of
    u(r + A[k]) - u(r) over random sample points. Returns (tilts, spreads),
    where spread is the circular standard deviation in Angstrom.
    """
    A = np.asarray(A, dtype=float)
    rng = np.random.default_rng(seed)
    f = rng.random((nsample, 2))
    r = f @ A
    u0 = field(r)
    tilts, spreads = [], []
    for k in range(2):
        du = field(r + A[k]) - u0
        z = np.exp(2j * np.pi * du / b)
        m = z.mean()
        tilts.append(b * np.angle(m) / (2 * np.pi))
        R = min(abs(m), 1.0)
        spreads.append(b * np.sqrt(max(-2.0 * np.log(max(R, 1e-12)), 0.0)) / (2 * np.pi))
    return np.array(tilts), np.array(spreads)


def burgers_circuit(field, center, radius, b, npts=720):
    """Net displacement accumulated around a closed circle (unwrapped modulo b steps)."""
    t = np.linspace(0, 2 * np.pi, npts + 1)
    pts = np.asarray(center) + radius * np.c_[np.cos(t), np.sin(t)]
    u = field(pts)
    du = np.diff(u)
    du -= b * np.round(du / b)  # remove jumps from crossing the cut
    return du.sum()
