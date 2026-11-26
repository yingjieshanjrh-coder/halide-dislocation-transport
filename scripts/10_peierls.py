"""Peierls barrier of a screw-dislocation quadrupole by the nudged elastic band method.

Both dislocations of the quadrupole are moved by one Peierls period along the
glide direction, so their mutual interaction is unchanged and the energy
profile is the lattice (Peierls) barrier. Endpoints are relaxed at fixed cell;
the band uses a climbing image.

    python scripts/10_peierls.py --config config.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read, write

from hdt.atomistic import insert_screw_quadrupole, oriented_supercell, relax
from hdt.calculators import describe, get_calculator
from hdt.config import load_config, runs_dir, save_json
from hdt.peierls import glide_geometry, in_plane_shortest, path_profile, reduce_along_line
from hdt.screw import min_image_2d
from hdt.structure_metrics import centrosymmetry, locate_cores


def find_cores(atoms, perfect, anion, guess):
    sym = np.array(atoms.get_chemical_symbols())
    an = sym == anion
    ref = centrosymmetry(perfect.positions[an], perfect.cell.array)
    thr = max(2.0 * np.percentile(ref, 99.0), np.percentile(ref, 99.0) + 0.5)
    csp = centrosymmetry(atoms.positions[an], atoms.cell.array)
    return locate_cores(atoms.positions[an][:, :2], csp, thr, guess, atoms.cell.array[:2, :2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["peierls"]
    dc = cfg["dislocation"]
    out = runs_dir(cfg, "peierls")
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    cell0 = bulk.cell.array
    hkl = np.asarray(pc["plane"], int)
    b_idx = np.asarray(in_plane_shortest(cell0, hkl) if pc["burgers"] == "shortest"
                       else pc["burgers"], int)
    b_len = float(np.linalg.norm(b_idx @ cell0))

    perfect, info = oriented_supercell(bulk, b_idx, dc["cross_section"], dc["min_line_length"])
    geo = glide_geometry(cell0, info["P"], hkl, b_idx)
    A = perfect.cell.array[:2, :2]
    shift = geo["period"] * geo["g"][:2]
    dfrac = shift @ np.linalg.inv(A)
    print(f"{cfg['system']['formula']}: b = {b_idx.tolist()} ({b_len:.3f} A), plane {hkl.tolist()}, "
          f"glide period {geo['period']:.3f} A, {len(perfect)} atoms", flush=True)

    dtype = pc.get("dtype", "float64")
    calc = get_calculator(cfg, dtype=dtype)
    perfect.calc = calc
    e_perfect = perfect.get_potential_energy()

    off0 = np.asarray(dc["core_offset"], float)
    init, cores_i, tinfo = insert_screw_quadrupole(perfect, b_len, off0, dc["image_sum"])
    fin, cores_f, _ = insert_screw_quadrupole(perfect, b_len, off0 + dfrac, dc["image_sum"])
    fin.set_cell(init.cell, scale_atoms=False)
    fin.positions = reduce_along_line(fin.positions, init.positions, b_len)

    for tag, at in (("initial", init), ("final", fin)):
        at.calc = calc
        ok = relax(at, fmax=pc["fmax_endpoints"], steps=pc["steps_endpoints"],
                   logfile=str(out / f"relax_{tag}.log"))
        print(f"{tag} relaxed (converged={ok}), E = {at.get_potential_energy():.4f} eV", flush=True)
    fin.positions = reduce_along_line(fin.positions, init.positions, b_len)
    write(out / "initial.extxyz", init)
    write(out / "final.extxyz", fin)

    anion = cfg["system"]["anion"]
    ci, ni = find_cores(init, perfect, anion, cores_i)
    cf, nf = find_cores(fin, perfect, anion, cores_f)
    moved = [float(min_image_2d(cf[k] - ci[k], A) @ geo["g"][:2]) for k in range(2)]
    print(f"core displacement along g between endpoints: {np.round(moved, 2).tolist()} A "
          f"(target {geo['period']:.2f})", flush=True)

    try:
        from ase.mep import NEB
    except ImportError:  # older ASE
        from ase.neb import NEB
    from ase.optimize import FIRE

    n_img = int(pc["images"])
    images = [init] + [init.copy() for _ in range(n_img)] + [fin]
    for im in images:
        im.calc = calc
    neb = NEB(images, climb=True, allow_shared_calculator=True, method="improvedtangent")
    neb.interpolate(mic=True)
    opt = FIRE(neb, logfile=str(out / "neb.log"))
    neb_ok = opt.run(fmax=pc["fmax_neb"], steps=pc["steps_neb"])
    energies = [im.get_potential_energy() for im in images]
    write(out / "band.extxyz", images)

    Lz = float(init.cell.lengths()[2])
    prof = path_profile(energies, [im.positions for im in images], init.cell.array, 2, Lz,
                        b_len, geo["period"])
    res = {
        "formula": cfg["system"]["formula"], "calculator": describe(cfg), "dtype": dtype,
        "b_idx": b_idx.tolist(), "b_length": b_len, "plane": hkl.tolist(),
        "glide_period": geo["period"], "period_vector": geo["period_vector"],
        "natoms": len(init), "line_length": Lz, "neb_converged": bool(neb_ok),
        "core_shift_along_g": moved, "cores_flagged": [ni.tolist(), nf.tolist()],
        "energy_excess_eV_per_A": float((energies[0] - e_perfect) / (2 * Lz)),
        "energies_eV": energies, **prof,
    }
    save_json(res, out / "peierls.json")
    print(f"Peierls barrier {prof['barrier_meV_per_A']:.2f} meV/A, "
          f"Peierls stress ~ {prof['peierls_stress_GPa'] * 1000:.0f} MPa "
          f"(NEB converged={neb_ok})")
    if min(abs(m) for m in moved) < 0.5 * geo["period"]:
        print("warning: the cores did not stay one period apart after relaxation; the barrier "
              "is probably below the force tolerance (very mobile dislocation)")


if __name__ == "__main__":
    main()
