"""Locate screw-dislocation cores from the displacement field along the line.

Works for any crystal and needs no structural descriptor (such as the
centro-symmetry parameter, which fails where every site is non-centrosymmetric).
Each anion column is given its displacement along the line relative to the
perfect reference, modulo b.

* ``CircuitTracker`` (used by the scripts): the columns are triangulated and
  the closure failure of each small triangle is computed; it is quantised to
  0 or +/- b, and a core sits in a triangle with +/- b. This is a local
  Burgers-circuit analysis and is insensitive to the elastic far field.
* ``fit_cores``: least-squares fit of the isotropic quadrupole field; kept as
  a cross-check (it can be biased by anisotropy and homogeneous strains).
"""

import numpy as np

from .screw import min_image_2d, screw_dipole_uz


def wrap(v, b):
    return v - b * np.round(v / b)


def reference_fractions(perfect, tilt):
    """Fractional coordinates of the perfect crystal in the tilted cell of the dislocation build."""
    C = perfect.cell.array.copy()
    C[0, 2] += tilt[0]
    C[1, 2] += tilt[1]
    return perfect.positions @ np.linalg.inv(C)


def line_displacements(pos, cell, f_ref):
    """Reference in-plane positions (in the current cell) and displacements along the line."""
    cell = np.asarray(cell, float)
    d = np.asarray(pos, float) @ np.linalg.inv(cell) - f_ref
    d[:, :2] -= np.round(d[:, :2])
    u = d[:, 2] * np.linalg.norm(cell[2])
    xy = f_ref[:, :2] @ cell[:2, :2]
    return xy, u


def fit_cores(xy, u, A, b, guess, nimg=3):
    """Least-squares core positions (2, 2), the rigid offset along the line and the rms misfit."""
    from scipy.optimize import least_squares

    guess = np.asarray(guess, float)

    def model(p):
        return screw_dipole_uz(xy, A, p[:4].reshape(2, 2), b, nimg=nimg)

    r0 = wrap(u - model(guess.ravel()), b)
    z0 = b / (2 * np.pi) * np.angle(np.mean(np.exp(2j * np.pi * r0 / b)))   # circular mean

    def resid(p):
        return wrap(u - model(p) - p[4], b)

    sol = least_squares(resid, np.r_[guess.ravel(), z0], loss="soft_l1", f_scale=0.1 * b,
                        x_scale=np.r_[1.0, 1.0, 1.0, 1.0, 0.1 * b])
    rms = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
    return sol.x[:4].reshape(2, 2), float(sol.x[4]), rms


def track_cores(frames, cell, f_ref, b, start, window=5, nimg=3):
    """Core positions for consecutive windows of ``window`` frames (unwrapped in-plane).

    frames: (F, N, 3) positions of the anions; f_ref: their reference fractions.
    Returns (track (W, 2, 2), rms (W,)).
    """
    cell = np.asarray(cell, float)
    A = cell[:2, :2]
    cores = np.asarray(start, float).copy()
    track, rms = [], []
    for w in range(len(frames) // window):
        p = frames[w * window:(w + 1) * window].mean(axis=0)
        xy, u = line_displacements(p, cell, f_ref)
        new, _, r = fit_cores(xy, u, A, b, cores, nimg)
        # keep the trajectory continuous: shortest periodic step from the previous window
        new = cores + np.array([min_image_2d(new[k] - cores[k], A) for k in range(2)])
        cores = new
        track.append(cores.copy())
        rms.append(r)
    return np.array(track), np.array(rms)


def start_cores(xy, u, A, b, guess, n_starts=8, spread=3.0, seed=0, nimg=3):
    """Best fit over several starting points around ``guess`` (the first one is ``guess``)."""
    rng = np.random.default_rng(seed)
    guess = np.asarray(guess, float)
    best = None
    for i in range(n_starts):
        g = guess + (rng.normal(0.0, spread, guess.shape) if i else 0.0)
        res = fit_cores(xy, u, A, b, g, nimg)
        if best is None or res[2] < best[2]:
            best = res
    return best


def mobility(track, dt_ps, g, A, fit_ps=(5.0, 40.0)):
    """Core motion along the glide direction g and the in-plane normal n.

    track: (W, 2, 2) unwrapped core positions every dt_ps. Mean-squared
    displacements are fitted as c + 2 D tau over fit_ps (the constant absorbs
    the positional noise of the fit). D is estimated per core and per half of
    the run; the spread of these four values gives the error.
    """
    g = np.asarray(g, float) / np.linalg.norm(g)
    n = np.array([-g[1], g[0]])
    d = track - track[0]
    out = {"dt_ps": dt_ps, "duration_ps": len(track) * dt_ps}
    for name, e in (("g", g), ("n", n)):
        x = d @ e                                   # (W, 2)
        lags = np.unique(np.round(np.geomspace(1, max(2, len(x) // 3), 15)).astype(int))
        msd = np.array([np.mean((x[L:] - x[:-L]) ** 2) for L in lags])
        tau = lags * dt_ps

        def slope(xx):
            ll = [L for L in lags if fit_ps[0] <= L * dt_ps <= fit_ps[1] and L < len(xx) // 2]
            if len(ll) < 2:
                return float("nan")
            m = [np.mean((xx[L:] - xx[:-L]) ** 2) for L in ll]
            return float(np.polyfit(np.array(ll) * dt_ps, m, 1)[0] / 2)

        half = len(x) // 2
        parts = [slope(x[:, k]) for k in range(x.shape[1])]
        sub = [slope(x[s, k]) for k in range(x.shape[1]) for s in (slice(0, half), slice(half, None))]
        sub = [v for v in sub if np.isfinite(v)]
        out[name] = {
            "D_A2_per_ps": float(np.nanmean(parts)),
            "D_err": float(np.std(sub, ddof=1) / np.sqrt(len(sub))) if len(sub) > 1 else float("nan"),
            "D_per_core": parts,
            "net_A": x[-1].tolist(),
            "msd_tau_ps": tau.tolist(), "msd_A2": msd.tolist(),
        }
    sep = np.linalg.norm(min_image_2d(track[:, 1] - track[:, 0], A), axis=1)
    out["separation_min_A"] = float(sep.min())
    return out


# --------------------------------------------------------------- Burgers circuits

def _wrap_pbc(d, A):
    f = np.asarray(d, float) @ np.linalg.inv(A)
    f -= np.round(f)
    return f @ A


class CircuitTracker:
    """Cores from closure failures of triangles of anion columns (see module docstring)."""

    def __init__(self, f_ref, cell, b, tol=0.02):
        from scipy.spatial import Delaunay

        cell = np.asarray(cell, float)
        self.A = cell[:2, :2]
        self.b = float(b)
        f = np.mod(f_ref[:, :2], 1.0)
        m = int(round(1 / tol))
        key = np.round(f / tol).astype(int) % m
        _, self.col = np.unique(key[:, 0] * m + key[:, 1], return_inverse=True)
        n = self.col.max() + 1
        self.ncol = n
        # column centre: circular mean of the fractions
        ang = np.exp(2j * np.pi * f)
        fxy = np.stack([np.mod(np.angle(np.bincount(self.col, ang[:, k].real, n)
                                        + 1j * np.bincount(self.col, ang[:, k].imag, n))
                               / (2 * np.pi), 1.0) for k in range(2)], axis=1)
        sh = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        pts = np.concatenate([fxy + s for s in sh])
        tri = Delaunay(pts @ self.A).simplices
        cen = pts[tri].mean(axis=1)
        tri = tri[np.all((cen >= 0) & (cen < 1), axis=1)]
        P = pts[tri] @ self.A
        u1, u2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        neg = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0] < 0
        tri[neg] = tri[neg][:, [0, 2, 1]]                 # counter-clockwise
        self.tri = tri % n
        self.centres = pts[tri].mean(axis=1) @ self.A
        self.spacing = float(np.sqrt(abs(np.linalg.det(self.A)) / n))

    def circulation(self, u):
        b = self.b
        z = np.exp(2j * np.pi * np.asarray(u) / b)
        uc = b / (2 * np.pi) * np.angle(np.bincount(self.col, z.real, self.ncol)
                                        + 1j * np.bincount(self.col, z.imag, self.ncol))
        a, c, d = self.tri.T
        return wrap(uc[c] - uc[a], b) + wrap(uc[d] - uc[c], b) + wrap(uc[a] - uc[d], b)

    def defects(self, u):
        """Centres of triangles with closure +b and -b."""
        C = self.circulation(u)
        return self.centres[C > self.b / 2], self.centres[C < -self.b / 2]

    def locate(self, u, prev, cancel=2.5):
        """+b and -b core positions near ``prev`` (2, 2).

        Adjacent +/- pairs (closer than ``cancel`` column spacings) are local
        disorder of the framework, not dislocations, and are removed first,
        closest pairs first. Returns (cores, n_pairs_removed, found (2,) bool).
        """
        P, N = (list(x) for x in self.defects(u))
        dmax = cancel * self.spacing
        removed = 0
        while P and N:
            D = np.linalg.norm(_wrap_pbc(np.array(P)[:, None, :] - np.array(N)[None, :, :], self.A),
                               axis=2)
            i, j = np.unravel_index(np.argmin(D), D.shape)
            if D[i, j] > dmax:
                break
            P.pop(i)
            N.pop(j)
            removed += 1
        out, found = [], []
        for lst, k in ((P, 0), (N, 1)):
            if not lst:
                out.append(np.asarray(prev[k], float))
                found.append(False)
                continue
            d = np.linalg.norm(_wrap_pbc(np.array(lst) - prev[k], self.A), axis=1)
            out.append(np.asarray(prev[k], float) + _wrap_pbc(lst[int(np.argmin(d))] - prev[k], self.A))
            found.append(True)
        return np.array(out), removed, np.array(found)

    def track(self, frames, cell, f_ref, start, window=5):
        """Unwrapped core track for windows of ``window`` frames.

        Returns (track (W, 2, 2), removed pairs (W,), found (W, 2))."""
        cores = np.asarray(start, float)
        tr, rem, fnd = [], [], []
        for w in range(len(frames) // window):
            _, u = line_displacements(frames[w * window:(w + 1) * window].mean(axis=0), cell, f_ref)
            cores, r, f = self.locate(u, cores)
            tr.append(cores.copy())
            rem.append(r)
            fnd.append(f)
        return np.array(tr), np.array(rem), np.array(fnd)
