import numpy as np
import pytest

ase = pytest.importorskip("ase")
from ase import Atoms

from hdt.atomistic import insert_screw_quadrupole
from hdt.loading import apply_shear, core_shift, displacement_field, fit_cores


def _perfect(n=12, a=3.2, nz=2):
    g = np.arange(n) * a
    x, y, z = np.meshgrid(g, g, np.arange(nz) * a, indexing="ij")
    pos = np.c_[x.ravel(), y.ravel(), z.ravel()] + 0.1
    return Atoms("Cl" * len(pos), positions=pos, cell=[n * a, n * a, nz * a], pbc=True)


def test_fit_recovers_core_positions_under_shear():
    perf = _perfect()
    b = 3.2
    shift = np.array([0.031, 0.0])           # fractional move of both insertion points
    q, cores, _ = insert_screw_quadrupole(perf, b, np.array([0.013, 0.021]) + shift, 6)
    apply_shear(q, [0.0, 1.0, 0.0], 0.01)
    rng = np.random.default_rng(1)
    q.positions += 0.03 * rng.standard_normal(q.positions.shape)
    xy, uz = displacement_field(q, perf, np.ones(len(q), bool))
    A = q.cell.array[:2, :2]
    guess = cores - shift @ perf.cell.array[:2, :2]          # start at the unshifted cores
    fit, rms = fit_cores(xy, uz, A, b, guess)
    assert np.abs(fit - cores).max() < 0.15
    s = core_shift(fit, guess, A, np.array([1.0, 0.0, 0.0]))
    assert s == pytest.approx([shift[0] * perf.cell[0, 0]] * 2, abs=0.15)


def test_apply_shear_is_homogeneous():
    perf = _perfect(4, nz=1)
    q = perf.copy()
    apply_shear(q, [1.0, 0.0, 0.0], 0.02)
    f0 = perf.get_scaled_positions(wrap=False)
    assert np.allclose(q.get_scaled_positions(wrap=False), f0)
    assert q.cell[0, 2] == pytest.approx(0.02 * perf.cell[0, 0])
