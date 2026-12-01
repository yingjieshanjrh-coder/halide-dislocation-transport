import numpy as np
from ase import Atoms

from hdt.core_fit import mobility, reference_fractions, start_cores, line_displacements, track_cores
from hdt.screw import screw_dipole_uz


def _crystal():
    a = 3.0
    g = np.mgrid[0:14, 0:12, 0:2].reshape(3, -1).T.astype(float)
    pos = g * a + 0.2 * np.sin(g[:, [1, 2, 0]])          # a little non-uniform
    return Atoms("Cl" * len(pos), positions=pos, cell=np.diag([14 * a, 12 * a, 2 * a]), pbc=True)


def test_fit_and_track_moving_cores():
    p = _crystal()
    A = p.cell.array[:2, :2]
    b = 3.0
    f_ref = reference_fractions(p, [0.0, 0.0])
    rng = np.random.default_rng(0)
    c0 = np.array([[10.0, 9.0], [31.0, 27.0]])
    frames = []
    for t in range(40):                                   # cores glide +0.25 A per frame along x
        c = c0 + np.array([0.25 * t, 0.0])
        q = p.positions.copy()
        q[:, 2] += screw_dipole_uz(q[:, :2], A, c, b, nimg=3) + 0.4    # plus a rigid shift
        frames.append(q + rng.normal(0, 0.05, q.shape))
    frames = np.array(frames)
    xy, u = line_displacements(frames[0], p.cell.array, f_ref)
    start, _, rms = start_cores(xy, u, A, b, c0 + 2.5)
    assert np.allclose(start, c0, atol=0.3) and rms < 0.2
    track, rms = track_cores(frames, p.cell.array, f_ref, b, start, window=1)
    assert np.allclose(track[-1] - track[0], [[9.75, 0], [9.75, 0]], atol=0.3)
    m = mobility(track, 1.0, [1.0, 0.0], A, fit_ps=(2.0, 12.0))
    # ballistic motion along g only
    assert m["g"]["D_A2_per_ps"] > 10 * abs(m["n"]["D_A2_per_ps"])
    assert np.allclose(m["g"]["net_A"], 9.75, atol=0.3)


def test_circuit_tracker_finds_moving_cores_and_ignores_local_disorder():
    from hdt.core_fit import CircuitTracker
    p = _crystal()
    A = p.cell.array[:2, :2]
    b = 3.0
    f_ref = reference_fractions(p, [0.0, 0.0])
    tracker = CircuitTracker(f_ref, p.cell.array, b)
    rng = np.random.default_rng(0)
    c0 = np.array([[10.0, 9.0], [31.0, 27.0]])
    frames = []
    for t in range(20):
        c = c0 + np.array([0.5 * t, 0.0])
        q = p.positions.copy()
        q[:, 2] += screw_dipole_uz(q[:, :2], A, c, b, nimg=3) + 0.4
        # a small +/- dipole of framework disorder far from the cores
        q[:, 2] += screw_dipole_uz(q[:, :2], A, [[22.0, 4.5], [25.0, 4.5]], b, nimg=0)
        frames.append(q + rng.normal(0, 0.05, q.shape))
    frames = np.array(frames)
    track, removed, found = tracker.track(frames, p.cell.array, f_ref, c0 + 1.0, window=1)
    assert found.all()
    assert removed.max() >= 1                         # the disorder dipole was seen and removed
    assert np.allclose(track[0], c0, atol=2.0)        # within one column spacing (3 A)
    assert np.allclose((track[-1] - track[0])[:, 0], 9.5, atol=3.0)
    assert np.allclose((track[-1] - track[0])[:, 1], 0.0, atol=2.5)   # resolution ~ one column
