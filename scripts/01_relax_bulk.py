"""Relax the bulk cell and compute relaxed-ion elastic constants."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read, write

from hdt.atomistic import elastic_tensor, relax, vrh
from hdt.calculators import describe, get_calculator
from hdt.config import load_config, runs_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sdir = runs_dir(cfg, "structures")
    out = runs_dir(cfg, "bulk")

    atoms = read(sdir / "bulk_input.vasp")
    calc = get_calculator(cfg, dtype=cfg["relax"]["dtype"])
    atoms.calc = calc
    v0 = atoms.get_volume()
    ok = relax(atoms, fmax=cfg["relax"]["fmax"], steps=cfg["relax"]["steps"], cell=True,
               logfile=str(out / "relax.log"))
    # second pass with positions only, after the cell has settled
    relax(atoms, fmax=cfg["relax"]["fmax"] / 2, steps=cfg["relax"]["steps"])
    write(sdir / "bulk_relaxed.vasp", atoms, format="vasp", direct=True)

    C = elastic_tensor(atoms, calc, delta=cfg["elastic"]["strain"])
    moduli = vrh(C)
    res = {
        "calculator": describe(cfg),
        "converged": ok,
        "energy_per_atom": atoms.get_potential_energy() / len(atoms),
        "volume_change_pct": 100 * (atoms.get_volume() / v0 - 1),
        "cell_lengths": atoms.cell.lengths().tolist(),
        "cell_angles": atoms.cell.angles().tolist(),
        "C_GPa": C.round(2).tolist(),
        "moduli_GPa": {k: round(float(v), 2) for k, v in moduli.items()},
        "C_eigenvalues_GPa": np.linalg.eigvalsh(C).round(2).tolist(),
    }
    save_json(res, out / "bulk.json")
    print(f"a,b,c = {np.round(res['cell_lengths'], 3)}  angles = {np.round(res['cell_angles'], 2)}")
    print(f"volume change vs input: {res['volume_change_pct']:.2f} %")
    print(f"K_H = {moduli['K_H']:.1f} GPa, G_H = {moduli['G_H']:.1f} GPa")
    if min(res["C_eigenvalues_GPa"]) <= 0:
        print("warning: elastic tensor is not positive definite")


if __name__ == "__main__":
    main()
