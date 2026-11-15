"""End-to-end check of 07_analyze / 08_plot on a synthetic trajectory.

A rigid anion lattice carries two columns of distorted anions that mark the
cores; Li atoms near the cores diffuse faster along z than those far away.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def fcc_block(a, nx, ny, nz):
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    g = np.array([[i, j, k] for i in range(nx) for j in range(ny) for k in range(nz)])
    return ((g[:, None, :] + base[None]).reshape(-1, 3)) * a


def write_run(d, system, T, cores, D_core, D_far, rng, F=1500, dtp=0.2):
    d.mkdir(parents=True)
    a, nx, ny, nz = 3.6, 11, 11, 3
    cell = np.diag([a * nx, a * ny, a * nz])
    an = fcc_block(a, nx, ny, nz)
    A = cell[:2, :2]
    if system == "dislocation":
        for c in cores:
            dd = an[:, :2] - c
            dd -= np.round(dd @ np.linalg.inv(A)) @ A
            near = np.linalg.norm(dd, axis=1) < 2.6
            an[near, 2] += 0.9  # break centrosymmetry along the core
    n_li = 600
    li0 = rng.random((n_li, 3)) @ cell
    dd = np.stack([li0[:, :2] - c for c in cores])
    dd -= np.round(dd @ np.linalg.inv(A)) @ A
    rmin = np.linalg.norm(dd, axis=2).min(axis=0)
    D = np.where((rmin < 4.0) & (system == "dislocation"), D_core, D_far)
    li = np.repeat(li0[None], F, axis=0)
    li[:, :, 2] += np.cumsum(rng.normal(0, 1, (F, n_li)) * np.sqrt(2 * D * dtp), axis=0)
    an_t = np.repeat(an[None], F, axis=0) + rng.normal(0, 0.05, (F, len(an), 3))
    pos = np.concatenate([li, an_t], axis=1).astype(np.float32)
    symbols = ["Li"] * n_li + ["Cl"] * len(an)
    for i, s in enumerate(range(0, F, 500)):
        np.savez_compressed(d / f"frames_{i:05d}.npz", pos=pos[s:s + 500], step=np.arange(s, min(F, s + 500)))
    meta = {"system": system, "T": T, "frame_dt_ps": dtp, "symbols": symbols,
            "cell": cell.tolist(), "cores_xy": np.array(cores).tolist()}
    (d / "meta.json").write_text(json.dumps(meta))


def test_pipeline(tmp_path):
    rng = np.random.default_rng(7)
    runs = tmp_path / "runs"
    cores = [np.array([10.8, 10.8]), np.array([28.8, 28.8])]
    temps = [400, 500, 600]
    for T in temps:
        D_far = 0.02 * np.exp(-0.3 / 8.617e-5 * (1 / T - 1 / 500))
        D_core = 5 * D_far
        write_run(runs / "md" / f"bulk_T{T}", "bulk", T, cores, D_core, D_far, rng)
        write_run(runs / "md" / f"dislocation_T{T}", "dislocation", T, cores, D_core, D_far, rng)
    cfg = {"paths": {"runs": str(runs)}, "md": {"temperatures": temps},
           "analysis": {"lags_ps": [2.0, 5.0, 10.0, 20.0], "window_ps": 20.0, "min_samples": 50}}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    for s in ("07_analyze.py", "08_plot.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / s), "--config", str(cfg_path)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    summary = json.loads((runs / "results" / "summary.json").read_text())
    ratios = [row["ratio_core_bulk"] for row in summary["rows"]]
    assert all(3.5 < x < 6.5 for x in ratios), ratios
    Ea = summary["arrhenius"]["D_bulk_axial"]["Ea"]
    assert abs(Ea - 0.3) < 0.05
    assert (runs / "figures" / "arrhenius.png").exists()
    assert (runs / "figures" / "li_density_profile.png").exists()
