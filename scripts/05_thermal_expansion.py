"""Zero-pressure lattice scale factor at each MD temperature.

Short NVT runs of a small bulk cell at a few isotropic scale factors; the mean
pressure is interpolated linearly to zero.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read

from hdt.atomistic import mean_pressure_gpa
from hdt.calculators import get_calculator
from hdt.config import load_config, runs_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    te = cfg["thermal_expansion"]
    md = cfg["md"]
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    widths = bulk.cell.volume / np.linalg.norm(np.cross(bulk.cell[[1, 2, 0]], bulk.cell[[2, 0, 1]]), axis=1)
    rep = np.maximum(1, np.ceil(te["min_width"] / widths)).astype(int)
    small = bulk.repeat(tuple(int(x) for x in rep))
    calc = get_calculator(cfg)
    dt = md["timestep_fs"]
    eq = int(te["equil_ps"] * 1000 / dt)
    ns = int(te["sample_ps"] * 1000 / dt)
    print(f"bulk cell repeated {rep.tolist()} -> {len(small)} atoms")

    res = {}
    for T in md["temperatures"]:
        P = []
        for s in te["scales"]:
            at = small.copy()
            at.set_cell(at.cell.array * s, scale_atoms=True)
            p, e = mean_pressure_gpa(at, calc, T, dt, eq, ns)
            P.append((s, p, e))
        s_arr, p_arr = np.array([x[0] for x in P]), np.array([x[1] for x in P])
        k, c = np.polyfit(s_arr, p_arr, 1)
        s0 = float(np.clip(-c / k, 0.98, 1.08)) if k < 0 else 1.0
        res[str(T)] = {"scale": s0, "points": P}
        print(f"T = {T} K: scale {s0:.4f}  (P at s=1: {p_arr[0]:+.2f} GPa)")
    save_json(res, runs_dir(cfg) / "thermal_expansion.json")


if __name__ == "__main__":
    main()
