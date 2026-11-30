import numpy as np
import pytest

from hdt import peierls


def test_glide_geometry_cubic():
    cell = np.eye(3) * 4.0
    P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) * 4
    P[2] = [0, 0, 3]                       # line along z = [001]
    geo = peierls.glide_geometry(cell, P, (1, 0, 0), (0, 0, 1))
    assert abs(geo["normal"][2]) < 1e-12   # plane contains the line
    assert geo["period"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        peierls.glide_geometry(cell, P, (0, 0, 1), (0, 0, 1))


def test_in_plane_shortest():
    cell = np.diag([3.0, 4.0, 5.0])
    v = peierls.in_plane_shortest(cell, (0, 0, 1))
    assert abs(v[2]) == 0 and np.linalg.norm(v @ cell) == pytest.approx(3.0)


def test_reduce_along_line():
    b = 6.0
    a = np.array([[0, 0, 1.0], [0, 0, 2.0]])
    f = np.array([[0, 0, 1.0 + 6.2], [0, 0, 2.0 - 5.5]])
    r = peierls.reduce_along_line(f, a, b)
    assert np.allclose(r[:, 2], [1.2, 2.5])


def test_path_profile_sine():
    x = np.linspace(0, 1, 9)
    E = 0.27 * np.sin(np.pi * x) ** 2          # eV for two lines of 13.5 A
    pos = [np.array([[xi * 5.0, 0, 0]]) for xi in x]
    cell = np.diag([50.0, 50.0, 13.5])
    p = peierls.path_profile(E, pos, cell, 2, 13.5, 6.6, 5.0)
    assert p["barrier_meV_per_A"] == pytest.approx(10.0, rel=1e-6)
    assert p["x"][-1] == pytest.approx(5.0)
    assert p["peierls_stress_GPa"] > 0
    # a sinusoidal profile: steepest slope and the sinusoidal estimate agree
    assert p["peierls_stress_sine_GPa"] == pytest.approx(p["peierls_stress_GPa"], rel=0.05)
