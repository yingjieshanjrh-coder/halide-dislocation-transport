"""Build and relax a periodic quadrupole of screw dislocations, plus a matching perfect cell.

    python scripts/03_build_dislocation.py                       # main structure
    python scripts/03_build_dislocation.py --tag r1 --offset 0.138 0.021 --dtype float32

With --tag the structure goes to runs/dislocation_<tag>/ (a replica with the
cores placed elsewhere in the crystal); the perfect cells are not rebuilt.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read, write

from hdt.atomistic import insert_screw_quadrupole, oriented_supercell, relax
from hdt.calculators import get_calculator
from hdt.config import load_config, load_json, runs_dir, save_json
from hdt.structure_metrics import centrosymmetry, locate_cores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tag", help="replica name; output in runs/dislocation_<tag>")
    ap.add_argument("--offset", type=float, nargs=2, help="fractional core offset (overrides config)")
    ap.add_argument("--dtype", help="relaxation precision (default dislocation.dtype, else relax.dtype)")
    ap.add_argument("--steps", type=int, help="maximum relaxation steps (default dislocation.steps)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dc = cfg["dislocation"]
    out = runs_dir(cfg, f"dislocation_{args.tag}" if args.tag else "dislocation")
    offset = args.offset if args.offset else dc["core_offset"]
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")

    if dc["burgers"] == "auto":
        b_idx = load_json(runs_dir(cfg, "gsfe") / "gsfe_summary.json")["proposed"]["b_idx"]
    else:
        b_idx = dc["burgers"]
    b_idx = np.asarray(b_idx, dtype=int)
    b_len = float(np.linalg.norm(b_idx @ bulk.cell.array))

    perfect, info = oriented_supercell(bulk, b_idx, dc["cross_section"], dc["min_line_length"])
    print(f"b = {b_idx.tolist()} ({b_len:.3f} A); supercell {info['repeats']} -> {len(perfect)} atoms")

    calc = get_calculator(cfg, dtype=args.dtype or dc.get("dtype") or cfg["relax"]["dtype"])
    perfect.calc = calc
    e_perfect = perfect.get_potential_energy()
    write(out / "perfect.extxyz", perfect)

    if args.tag:
        small, sinfo = None, {"P": None}
    else:
        # smaller defect-free cell with the same orientation, used as the MD reference
        small, sinfo = oriented_supercell(bulk, b_idx, dc["bulk_cross_section"], dc["min_line_length"])
        small.info["b_length"] = b_len
        write(out / "perfect_small.extxyz", small)
        print(f"reference cell for bulk MD: {sinfo['repeats']} -> {len(small)} atoms")

    disl, cores0, tinfo = insert_screw_quadrupole(perfect, b_len, offset, dc["image_sum"])
    print(f"boundary tilt {np.round(tinfo['tilt'], 3)} A (spread {np.round(tinfo['tilt_spread'], 3)})")
    write(out / "unrelaxed.extxyz", disl)
    disl.calc = calc
    ok = relax(disl, fmax=dc["fmax"], steps=args.steps or dc["steps"], cell=True,
               logfile=str(out / "relax.log"))
    e_disl = disl.get_potential_energy()

    anion = cfg["system"]["anion"]
    sym = np.array(perfect.get_chemical_symbols())
    an = sym == anion
    A = disl.cell.array[:2, :2]
    csp_ref = centrosymmetry(perfect.positions[an], perfect.cell.array)
    csp = centrosymmetry(disl.positions[an], disl.cell.array)
    thr = max(2.0 * np.percentile(csp_ref, 99.0), np.percentile(csp_ref, 99.0) + 0.5)
    cores, counts = locate_cores(disl.positions[an][:, :2], csp, thr, cores0, A)
    sep = np.linalg.norm(cores[1] - cores[0])

    disl.info["cores_xy"] = cores.ravel().tolist()
    disl.info["b_length"] = b_len
    write(out / "relaxed.extxyz", disl)
    res = {**info, "b_length": b_len, "core_offset": list(offset), "tag": args.tag,
           "natoms_reference": len(small) if small is not None else None,
           "reference_P": sinfo["P"], "natoms": len(disl), "relax_converged": ok,
           "line_length": float(disl.cell.lengths()[2]),
           "core_guess_xy": cores0.tolist(), "cores_xy": cores.tolist(),
           "core_atoms_flagged": counts.tolist(), "csp_threshold": float(thr),
           "core_separation": float(sep), "energy_excess_eV": float(e_disl - e_perfect),
           "energy_excess_eV_per_A": float((e_disl - e_perfect) / (2 * disl.cell.lengths()[2])),
           **tinfo}
    save_json(res, out / "dislocation.json")
    print(f"relaxed (converged={ok}); excess energy {res['energy_excess_eV_per_A']:.3f} eV/A per line")
    print(f"core positions {np.round(cores, 2).tolist()}, flagged anions {counts.tolist()}")
    if counts.min() == 0:
        print("warning: no distorted anions found near one of the cores; inspect relaxed.extxyz")


if __name__ == "__main__":
    main()
