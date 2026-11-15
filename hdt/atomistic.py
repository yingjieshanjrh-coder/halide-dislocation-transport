"""ASE-dependent helpers: relaxation, elastic constants, GSFE cells, screw supercells, MD."""

import json
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.build import make_supercell
from ase.io import read, write

from . import lattice, screw


# ---------------------------------------------------------------- relaxation

def _cell_filter(atoms, **kw):
    try:
        from ase.filters import FrechetCellFilter
        return FrechetCellFilter(atoms, **kw)
    except ImportError:  # older ASE
        from ase.constraints import ExpCellFilter
        return ExpCellFilter(atoms, **kw)


def relax(atoms, fmax=0.01, steps=2000, cell=False, logfile=None):
    from ase.optimize import FIRE
    obj = _cell_filter(atoms) if cell else atoms
    opt = FIRE(obj, logfile=logfile)
    ok = opt.run(fmax=fmax, steps=steps)
    return bool(ok) if ok is not None else opt.nsteps < steps


def elastic_tensor(atoms, calc, delta=0.005, fmax=0.005):
    """Relaxed-ion elastic constants (GPa, Voigt) from +/- strain central differences."""
    cell0 = atoms.cell.array.copy()
    pairs = [(1, 2), (0, 2), (0, 1)]
    C = np.zeros((6, 6))
    for j in range(6):
        sig = []
        for sgn in (1, -1):
            e = np.zeros((3, 3))
            if j < 3:
                e[j, j] = sgn * delta
            else:
                a, b = pairs[j - 3]
                e[a, b] = e[b, a] = sgn * delta / 2
            at = atoms.copy()
            at.calc = calc
            at.set_cell(cell0 @ (np.eye(3) + e), scale_atoms=True)
            relax(at, fmax=fmax, steps=500)
            sig.append(at.get_stress(voigt=True))
        C[:, j] = (sig[0] - sig[1]) / (2 * delta)
    C = 0.5 * (C + C.T) / units.GPa
    return C


def vrh(C):
    S = np.linalg.inv(C)
    KV = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9
    GV = (C[0, 0] + C[1, 1] + C[2, 2] - (C[0, 1] + C[0, 2] + C[1, 2])
          + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    KR = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[0, 2] + S[1, 2]))
    GR = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[0, 2] + S[1, 2])
               + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    return {"K_V": KV, "K_R": KR, "K_H": (KV + KR) / 2, "G_V": GV, "G_R": GR, "G_H": (GV + GR) / 2}


# ---------------------------------------------------------------- GSFE

def gsfe_cell(bulk, hkl, min_thickness):
    """Periodic supercell with (hkl) planes parallel to a1, a2.

    The widest interlayer gap is moved to the cell boundary s3 = 0, which is
    where the fault is introduced by tilting a3.
    """
    v = lattice.plane_basis(bulk.cell.array, hkl)
    d = lattice.interplanar_spacing(bulk.cell.array, lattice.reduce_hkl(hkl))
    nl = max(2, int(np.ceil(min_thickness / d)))
    P = np.array([v[0], v[1], nl * v[2]])
    sc = make_supercell(bulk, P)
    s = sc.get_scaled_positions(wrap=True)
    z = np.sort(s[:, 2])
    gaps = np.diff(np.append(z, z[0] + 1.0))
    k = int(np.argmax(gaps))
    cut = z[k] + 0.5 * gaps[k]
    s[:, 2] = (s[:, 2] - cut) % 1.0
    sc.set_scaled_positions(s)
    info = {"hkl": list(map(int, hkl)), "v1": v[0].tolist(), "v2": v[1].tolist(),
            "v3": v[2].tolist(), "layers": nl, "d_hkl": d, "gap": float(gaps[k] * sc.cell.lengths()[2])}
    return sc, info


def gsfe_point(cell_atoms, calc, f1, f2, fmax, steps):
    from ase.constraints import FixedLine
    at = cell_atoms.copy()
    c = at.cell.array.copy()
    n = np.cross(c[0], c[1])
    n /= np.linalg.norm(n)
    c[2] = c[2] + f1 * c[0] + f2 * c[1]
    at.set_cell(c, scale_atoms=False)
    at.set_constraint(FixedLine(list(range(len(at))), n))
    at.calc = calc
    relax(at, fmax=fmax, steps=steps)
    return at.get_potential_energy()


def periodic_bilinear(grid, f):
    """Bilinear interpolation of a periodic n x n grid at fractional points f (M, 2)."""
    n = grid.shape[0]
    x = (np.asarray(f) % 1.0) * n
    i0 = np.floor(x).astype(int)
    t = x - i0
    i1 = (i0 + 1) % n
    i0 %= n
    g00 = grid[i0[:, 0], i0[:, 1]]
    g10 = grid[i1[:, 0], i0[:, 1]]
    g01 = grid[i0[:, 0], i1[:, 1]]
    g11 = grid[i1[:, 0], i1[:, 1]]
    return (g00 * (1 - t[:, 0]) * (1 - t[:, 1]) + g10 * t[:, 0] * (1 - t[:, 1])
            + g01 * (1 - t[:, 0]) * t[:, 1] + g11 * t[:, 0] * t[:, 1])


# ---------------------------------------------------------------- screw dislocation

def oriented_supercell(bulk, b_idx, cross_section, min_line):
    P, info = lattice.screw_supercell_matrix(bulk.cell.array, b_idx, cross_section, min_line)
    sc = make_supercell(bulk, P)
    R = lattice.rotation_to_line_frame(sc.cell.array)
    sc.set_cell(sc.cell.array @ R.T, scale_atoms=False)
    sc.positions = sc.positions @ R.T
    sc.wrap()
    info["P"] = P.tolist()
    return sc, info


def insert_screw_quadrupole(perfect, b_len, offset=(0.013, 0.021), nimg=6):
    """Insert a +b/-b screw pair at fractional (1/4, 1/4) and (3/4, 3/4) of the cross-section."""
    at = perfect.copy()
    C = at.cell.array.copy()
    A = C[:2, :2].copy()
    off = np.asarray(offset)
    cores = np.array([(np.array([0.25, 0.25]) + off) @ A, (np.array([0.75, 0.75]) + off) @ A])
    field = lambda xy: screw.screw_dipole_uz(xy, A, cores, b_len, nimg=nimg)
    at.positions[:, 2] += field(at.positions[:, :2])
    tilt, spread = screw.boundary_tilt(field, A, b_len)
    C[0, 2] += tilt[0]
    C[1, 2] += tilt[1]
    at.set_cell(C, scale_atoms=False)
    at.wrap()
    return at, cores, {"tilt": tilt.tolist(), "tilt_spread": spread.tolist()}


# ---------------------------------------------------------------- MD

def make_thermostat(atoms, T, dt_fs, taut_fs, seed=None):
    try:
        from ase.md.bussi import Bussi
        rng = np.random.default_rng(seed)
        return Bussi(atoms, dt_fs * units.fs, temperature_K=T, taut=taut_fs * units.fs, rng=rng)
    except ImportError:
        from ase.md.langevin import Langevin
        return Langevin(atoms, dt_fs * units.fs, temperature_K=T, friction=0.002 / units.fs)


def init_velocities(atoms, T, seed=None):
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
    Stationary(atoms)


class FrameWriter:
    """Buffers unwrapped positions and writes them in numbered npz chunks."""

    def __init__(self, atoms, outdir, chunk, start_index=0):
        self.atoms = atoms
        self.outdir = Path(outdir)
        self.chunk = chunk
        self.buf, self.steps = [], []
        self.index = start_index
        self.step = 0

    def __call__(self):
        self.buf.append(self.atoms.get_positions().astype(np.float32))
        self.steps.append(self.step)
        if len(self.buf) >= self.chunk:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        np.savez_compressed(self.outdir / f"frames_{self.index:05d}.npz",
                            pos=np.array(self.buf), step=np.array(self.steps))
        self.index += 1
        self.buf, self.steps = [], []


def save_checkpoint(atoms, path, step, extra=None):
    np.savez(path, positions=atoms.get_positions(), momenta=atoms.get_momenta(),
             cell=atoms.cell.array, step=step)
    if extra is not None:
        Path(str(path) + ".json").write_text(json.dumps(extra))


def load_checkpoint(atoms, path):
    d = np.load(path)
    atoms.set_cell(d["cell"], scale_atoms=False)
    atoms.set_positions(d["positions"])
    atoms.set_momenta(d["momenta"])
    return int(d["step"])


def benchmark_md(atoms, calc, T=500.0, dt_fs=1.0, warmup=20, nsteps=100):
    at = atoms.copy()
    at.calc = calc
    init_velocities(at, T, seed=1)
    dyn = make_thermostat(at, T, dt_fs, 100.0, seed=1)
    dyn.run(warmup)
    t0 = time.perf_counter()
    dyn.run(nsteps)
    dt = time.perf_counter() - t0
    return len(at) * nsteps / dt


def mean_pressure_gpa(atoms, calc, T, dt_fs, equil_steps, sample_steps, every=10, seed=0):
    at = atoms.copy()
    at.calc = calc
    init_velocities(at, T, seed=seed)
    dyn = make_thermostat(at, T, dt_fs, 100.0, seed=seed)
    dyn.run(equil_steps)
    ps = []
    for _ in range(max(1, sample_steps // every)):
        dyn.run(every)
        s = at.get_stress(voigt=True, include_ideal_gas=True)
        ps.append(-s[:3].mean() / units.GPa)
    return float(np.mean(ps)), float(np.std(ps) / np.sqrt(len(ps)))


__all__ = ["read", "write"]
