import numpy as np
import pytest

from hdt import lattice, screw, structure_metrics as sm, transport as tr


def test_screw_circuits():
    A = np.array([[40.0, 0.0], [3.0, 38.0]])
    cores = np.array([0.26, 0.24]) @ A, np.array([0.76, 0.74]) @ A
    b = 6.4
    f = lambda xy: screw.screw_dipole_uz(xy, A, cores, b, nimg=3)
    assert screw.burgers_circuit(f, cores[0], 2.0, b) == pytest.approx(b, abs=1e-6)
    assert screw.burgers_circuit(f, cores[1], 2.0, b) == pytest.approx(-b, abs=1e-6)
    mid = 0.5 * (cores[0] + cores[1])
    assert screw.burgers_circuit(f, mid, 17.0, b) == pytest.approx(0.0, abs=1e-6)


def test_boundary_tilt_recovers_linear_field():
    A = np.array([[30.0, 0.0], [5.0, 28.0]])
    b = 6.0
    alpha, beta = 0.02, -0.035
    f = lambda xy: alpha * xy[:, 0] + beta * xy[:, 1]
    t, s = screw.boundary_tilt(f, A, b)
    expect = A @ np.array([alpha, beta])
    expect = expect - b * np.round(expect / b)
    assert np.allclose(t, expect, atol=1e-9)
    assert np.all(s < 1e-6)


def test_boundary_tilt_screw_is_consistent():
    A = np.array([[40.0, 0.0], [0.0, 40.0]])
    cores = np.array([10.3, 10.1]), np.array([30.3, 30.1])
    b = 6.4
    f = lambda xy: screw.screw_dipole_uz(xy, A, cores, b, nimg=6)
    t, s = screw.boundary_tilt(f, A, b, nsample=1500)
    assert np.all(s < 0.1 * b)


def test_plane_basis_cubic():
    cell = np.eye(3) * 4.0
    v = lattice.plane_basis(cell, (1, 1, 1))
    assert v[0] @ np.array([1, 1, 1]) == 0
    assert v[1] @ np.array([1, 1, 1]) == 0
    assert v[2] @ np.array([1, 1, 1]) == 1
    assert np.linalg.det(v @ cell) > 0
    assert lattice.interplanar_spacing(cell, (1, 1, 1)) == pytest.approx(4 / np.sqrt(3))


def test_screw_supercell_matrix_monoclinic():
    beta = np.deg2rad(110)
    cell = np.array([[6.4, 0, 0], [0, 11.0, 0], [6.4 * np.cos(beta), 0, 6.4 * np.sin(beta)]])
    P, info = lattice.screw_supercell_matrix(cell, [1, 0, 0], cross_section=40)
    assert np.all(P[2] == np.array([2, 0, 0]))
    assert info["det"] > 0
    R = lattice.rotation_to_line_frame(P @ cell)
    new = (P @ cell) @ R.T
    assert np.allclose(new[2, :2], 0, atol=1e-9)
    assert abs(new[0, 1]) < 1e-9


def fcc(a=4.0, n=4):
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    g = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    pos = (g[:, None, :] + base[None]).reshape(-1, 3) * a
    return pos, np.eye(3) * a * n


def test_csp_fcc_and_perturbed():
    pos, cell = fcc()
    c = sm.centrosymmetry(pos, cell)
    assert np.max(c) < 1e-8
    rng = np.random.default_rng(1)
    c2 = sm.centrosymmetry(pos + rng.normal(0, 0.1, pos.shape), cell)
    assert np.mean(c2) > 0.01


def test_locate_cores_periodic():
    A = np.array([[20.0, 0], [0, 20.0]])
    true = np.array([[1.0, 1.0], [12.0, 11.0]])
    rng = np.random.default_rng(0)
    pts = np.vstack([true[0] + rng.normal(0, 0.7, (40, 2)), true[1] + rng.normal(0, 0.7, (40, 2))])
    pts = (pts / 20.0 % 1.0) * 20.0
    csp = np.ones(len(pts))
    cores, cnt = sm.locate_cores(pts, csp, 0.5, [[19.0, 19.5], [11.0, 12.0]], A)
    d0 = screw.min_image_2d(cores[0] - true[0], A)
    assert np.linalg.norm(d0) < 0.4
    assert np.linalg.norm(cores[1] - true[1]) < 0.4
    assert np.all(cnt == 40)


def test_stays_inside():
    m = np.array([[1, 1], [1, 0], [1, 1], [1, 1]], dtype=bool)
    s = tr.stays_inside(m, 1)
    assert s.tolist() == [[True, False], [True, False], [True, True]]


def test_shell_msd_recovers_two_diffusivities():
    rng = np.random.default_rng(3)
    F, n_fast, n_slow, dt = 3000, 300, 300, 0.1
    D_fast, D_slow = 0.5, 0.05
    steps = np.concatenate([rng.normal(0, np.sqrt(2 * D_fast * dt), (F, n_fast)),
                            rng.normal(0, np.sqrt(2 * D_slow * dt), (F, n_slow))], axis=1)
    z = np.cumsum(steps, axis=0)
    pos = np.zeros((F, n_fast + n_slow, 3))
    pos[..., 2] = z
    r = np.concatenate([np.full((F, n_fast), 2.0), np.full((F, n_slow), 15.0)], axis=1)
    lags = [10, 20, 50]
    msd, cnt = tr.shell_axial_msd(pos, r, [0, 5, np.inf], lags)
    D0, _ = tr.fit_diffusion(np.array(lags) * dt, msd[0])
    D1, _ = tr.fit_diffusion(np.array(lags) * dt, msd[1])
    assert D0 == pytest.approx(D_fast, rel=0.1)
    assert D1 == pytest.approx(D_slow, rel=0.1)


def test_arrhenius():
    T = np.array([400, 450, 500, 550, 600.0])
    D = 10.0 * np.exp(-0.35 / (tr.KB_EV * T))
    fit = tr.arrhenius(T, D)
    assert fit["Ea"] == pytest.approx(0.35, abs=1e-9)
    assert fit["D0"] == pytest.approx(10.0, rel=1e-9)


def test_radial_density_uniform():
    rng = np.random.default_rng(0)
    L, Lz, N, F = 40.0, 10.0, 4000, 5
    xy = rng.random((F, N, 2)) * L
    cores = np.tile(np.array([[10.0, 10.0], [30.0, 30.0]]), (F, 1, 1))
    r = tr.distance_to_cores(xy, cores, np.eye(2) * L)
    _, rho = tr.radial_density(r, 2, Lz, np.linspace(0, 12, 7), N / (L * L * Lz))
    assert np.allclose(rho, 1.0, atol=0.15)
