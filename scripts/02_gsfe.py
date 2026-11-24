"""Generalized stacking-fault energy surfaces and selection of the Burgers vector.

For every plane a periodic n x n grid of in-plane shifts is relaxed with atoms
free to move only along the plane normal. Along the four shortest in-plane
translations (a1, a2, a1+a2, a1-a2) the maximum of the interpolated surface
gives the unstable stacking-fault energy. The translation with the lowest
value over all planes is proposed as the Burgers vector.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read

from hdt.atomistic import gsfe_cell, gsfe_point, periodic_bilinear
from hdt.calculators import get_calculator
from hdt.config import load_config, runs_dir, save_json

EV_A2_TO_J_M2 = 16.021766


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    g = cfg["gsfe"]
    out = runs_dir(cfg, "gsfe")
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    calc = get_calculator(cfg, dtype=cfg["relax"]["dtype"])
    n = int(g["grid"])

    summary = []
    for hkl in g["planes"]:
        tag = "".join(f"{h:d}" if h >= 0 else f"m{-h:d}" for h in hkl)
        f_npz = out / f"gamma_{tag}.npz"
        cell, info = gsfe_cell(bulk, hkl, g["min_thickness"])
        area = np.linalg.norm(np.cross(cell.cell[0], cell.cell[1]))
        if f_npz.exists():
            grid = np.load(f_npz)["gamma"]
        else:
            E = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    E[i, j] = gsfe_point(cell, calc, i / n, j / n, g["fmax"], g["steps"])
                print(f"  ({tag}) row {i + 1}/{n}", flush=True)
            grid = (E - E[0, 0]) / area * EV_A2_TO_J_M2
            np.savez(f_npz, gamma=grid, cell=cell.cell.array, natoms=len(cell))

        a1, a2 = cell.cell[0], cell.cell[1]
        v1, v2 = np.array(info["v1"]), np.array(info["v2"])
        paths = []
        for m in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            s = np.linspace(0, 1, 201)
            gam = periodic_bilinear(grid, np.outer(s, m))
            t = m[0] * a1 + m[1] * a2
            inner = gam[20:-20]
            paths.append({
                "m": list(m),
                "b_idx": (m[0] * v1 + m[1] * v2).tolist(),
                "b_length": float(np.linalg.norm(t)),
                "gamma_us": float(gam.max()),
                "gamma_min_interior": float(inner.min()),
            })
        rec = {**info, "plane_tag": tag, "natoms": len(cell), "area": area,
               "gamma_min": float(grid.min()), "gamma_max": float(grid.max()), "paths": paths}
        summary.append(rec)
        best = min(paths, key=lambda p: p["gamma_us"])
        print(f"({tag}) d = {info['d_hkl']:.2f} A, best path b = {best['b_length']:.2f} A, "
              f"gamma_us = {best['gamma_us']:.3f} J/m^2")

    # long translations (e.g. the stacking period of a layered cell) are not
    # realistic Burgers vectors: keep only those close to the shortest one
    bmin = min(p["b_length"] for r in summary for p in r["paths"])
    bmax = g["max_b_ratio"] * bmin
    cands = [(p["gamma_us"], p["b_length"], r["plane_tag"], p) for r in summary for p in r["paths"]
             if p["b_length"] <= bmax]
    cands.sort(key=lambda x: (x[0], x[1]))
    print(f"Burgers vector candidates limited to |b| <= {bmax:.2f} A")
    chosen = cands[0]
    res = {"planes": summary,
           "proposed": {"plane": chosen[2], "b_idx": chosen[3]["b_idx"],
                        "b_length": chosen[1], "gamma_us": chosen[0]},
           "ranking": [{"plane": c[2], "b_idx": c[3]["b_idx"], "b_length": c[1], "gamma_us": c[0]}
                       for c in cands[:10]]}
    save_json(res, out / "gsfe_summary.json")
    print(f"proposed Burgers vector {chosen[3]['b_idx']} on ({chosen[2]}), |b| = {chosen[1]:.2f} A")


if __name__ == "__main__":
    main()
