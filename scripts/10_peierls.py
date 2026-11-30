"""Peierls barrier of a screw-dislocation quadrupole by the nudged elastic band method.

1. The quadrupole is relaxed together with the cell (removes the residual stress).
2. Scan: both cores are inserted at several positions across one Peierls
   period and relaxed; the lowest-energy structure marks a Peierls valley.
3. The valley structure is refined. The other endpoint is the same structure
   translated by the lattice vector that defines the period, with atoms
   re-matched to their nearest counterparts, so the two endpoints are exactly
   equivalent and the band moves the cores by one period through the crystal.
4. Elastic band between the two, first without and then with a climbing
   image. If an image of the plain band lies clearly below the endpoints (a
   deeper valley, e.g. a local Li rearrangement at the core), the band is
   restarted from that image, up to ``peierls.reseed`` times.

Optimisation runs in single precision (consumer GPUs run double precision
tens of times slower); every reported energy is a double-precision single
point on the optimised structures.

    python scripts/10_peierls.py --config config.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read, write

from hdt.atomistic import insert_screw_quadrupole, oriented_supercell, relax
from hdt.calculators import describe, get_calculator, release_gpu_cache, set_gpu_fraction
from hdt.config import load_config, load_json, runs_dir, save_json
from hdt.peierls import equivalent_endpoint, glide_geometry, in_plane_shortest, path_profile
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
    anion = cfg["system"]["anion"]
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    cell0 = bulk.cell.array
    hkl = np.asarray(pc["plane"], int)
    b_idx = np.asarray(in_plane_shortest(cell0, hkl) if pc["burgers"] == "shortest"
                       else pc["burgers"], int)
    b_len = float(np.linalg.norm(b_idx @ cell0))

    perfect, info = oriented_supercell(bulk, b_idx, dc["cross_section"], dc["min_line_length"])
    geo = glide_geometry(cell0, info["P"], hkl, b_idx)
    lam = geo["period"]
    print(f"{cfg['system']['formula']}: b = {b_idx.tolist()} ({b_len:.3f} A), plane {hkl.tolist()}, "
          f"glide period {lam:.3f} A, {len(perfect)} atoms", flush=True)

    # Single-precision work runs under the usual cap: with a high cap the cached
    # blocks of the differently sized band images make Windows spill GPU memory
    # into system memory and the band runs several times slower. The cap is
    # raised only around the double-precision single points.
    base_frac = float(cfg["calculator"].get("gpu_memory_fraction", 0.6))
    calc_cell = get_calculator(cfg, dtype=pc["dtype"])               # with stress
    calc32 = get_calculator(cfg, dtype=pc["dtype"], stress=False)
    calc64 = get_calculator(cfg, dtype=pc["energy_dtype"], stress=False)
    used = {"energy_dtype": pc["energy_dtype"]}

    def energy(atoms):
        """Double-precision single point; falls back to single precision if the GPU runs out."""
        a = atoms.copy()
        if used["energy_dtype"] == pc["energy_dtype"]:
            set_gpu_fraction(pc["gpu_memory_fraction"])
            try:
                a.calc = calc64
                return a.get_potential_energy()
            except RuntimeError as err:          # torch.cuda.OutOfMemoryError is a RuntimeError
                if "out of memory" not in str(err).lower():
                    raise
                used["energy_dtype"] = pc["dtype"]
                print(f"warning: GPU memory too small for {pc['energy_dtype']} energies, "
                      f"all energies use {pc['dtype']}", flush=True)
            finally:
                set_gpu_fraction(base_frac)
        a.calc = calc32
        return a.get_potential_energy()

    try:
        from ase.mep import NEB
    except ImportError:
        from ase.neb import NEB
    from ase.optimize import FIRE

    def run_band(neb, climb, fmax, steps, guard=None):
        """FIRE on the band; returns True when converged. ``guard(neb)`` may stop it (False)."""
        neb.climb = climb
        opt = FIRE(neb, logfile=str(out / "neb.log"))
        opt.attach(release_gpu_cache, interval=1)
        for converged in opt.irun(fmax=fmax, steps=steps):
            if converged:
                return True
            if guard is not None and not guard(neb):
                return False
        return False

    ckpt = out / "stage1.json"
    if ckpt.exists() and (out / "band_stage1.extxyz").exists():
        # resume: endpoints and the band after the valley search are kept
        meta = load_json(ckpt)
        images = read(out / "band_stage1.extxyz", ":")
        for im in images:
            im.calc = calc32
        cellR = images[0].cell.array.copy()
        Lz = float(np.linalg.norm(cellR[2]))
        X = images[0]
        print(f"resuming from the saved band ({len(images) - 2} images)", flush=True)
    else:
        # 1. quadrupole relaxed together with the cell
        off0 = np.asarray(dc["core_offset"], float)
        q0, cores0, tinfo = insert_screw_quadrupole(perfect, b_len, off0, dc["image_sum"])
        q0.calc = calc_cell
        relax(q0, fmax=pc["fmax_endpoints"], steps=pc["steps_cell"], cell=True,
              logfile=str(out / "relax_cell.log"))
        cellR = q0.cell.array.copy()
        perfR = perfect.copy()
        perfR.set_cell(cellR, scale_atoms=True)
        perfR.calc = calc32                      # same treatment as the dislocated cell
        relax(perfR, fmax=pc["fmax_scan"], steps=pc["steps_scan"])
        e_perfect = energy(perfR)
        Lz = float(np.linalg.norm(cellR[2]))
        print(f"cell relaxed; excess energy {(energy(q0) - e_perfect) / (2 * Lz):.3f} "
              "eV/A per line", flush=True)

        # 2. scan across one period
        A0 = perfect.cell.array[:2, :2]
        to_relaxed = np.linalg.inv(A0) @ cellR[:2, :2]
        dfrac = (lam * geo["g"][:2]) @ np.linalg.inv(A0)
        scan, scan_cores = [], []
        for k, s in enumerate(np.linspace(0, 1, int(pc["scan_points"]), endpoint=False)):
            q, cg, _ = insert_screw_quadrupole(perfect, b_len, off0 + s * dfrac, dc["image_sum"])
            q.set_cell(cellR, scale_atoms=True)
            q.calc = calc32
            relax(q, fmax=pc["fmax_scan"], steps=pc["steps_scan"])
            e = energy(q)
            c, _ = find_cores(q, perfR, anion, cg @ to_relaxed)
            gpos = float(np.mean(c @ geo["g"][:2]))
            scan.append((float(s), e, gpos, q))
            scan_cores.append(c)
            print(f"  scan {k}: start {s * lam:5.2f} A, E = {e:.4f} eV, core g-position {gpos:7.2f} A",
                  flush=True)
        e_scan = np.array([x[1] for x in scan])
        best = int(np.argmin(e_scan))
        X = scan[best][3]
        write(out / "scan_best.extxyz", X)

        # 3. refine the valley; its copy one period further is the other endpoint
        X.calc = calc32
        relax(X, fmax=pc["fmax_endpoints"], steps=pc["steps_endpoints"],
              logfile=str(out / "relax_valley.log"))
        t_frac = (np.asarray(geo["period_vector"]) @ cell0 @ geo["R"].T) @ np.linalg.inv(perfect.cell.array)

        # 4. elastic band
        n_img = pc["images"]
        n_img = max(5, int(np.ceil(lam / 1.1))) if n_img == "auto" else int(n_img)
        n1 = int(pc["steps_neb"]) // 3
        tol = 1e-3 * 2 * Lz                      # 1 meV/A per dislocation, in eV
        reseeds = []
        for rnd in range(int(pc["reseed"]) + 1):
            F, max_disp = equivalent_endpoint(X, t_frac)
            dE = energy(F) - energy(X)
            if abs(dE) > 0.5 * tol:
                raise RuntimeError(f"endpoints differ by {1000 * dE / (2 * Lz):.3f} meV/A; "
                                   "the endpoint construction failed")
            print(f"endpoints built (round {rnd + 1}); largest atomic displacement {max_disp:.2f} A, "
                  f"energy difference {1000 * dE / (2 * Lz):.4f} meV/A", flush=True)
            images = [X] + [X.copy() for _ in range(n_img)] + [F]
            for im in images:
                im.calc = calc32
            neb = NEB(images, climb=False, allow_shared_calculator=True, method="improvedtangent")
            neb.interpolate(mic=True)
            # plain band first, then the climbing image
            run_band(neb, False, 2 * pc["fmax_neb"], n1)
            e1 = np.array([im.get_potential_energy() for im in images])
            k = int(np.argmin(e1[1:-1])) + 1
            if e1[k] < e1[0] - tol and rnd < int(pc["reseed"]):
                # the band found a deeper valley (e.g. a local Li rearrangement at the core):
                # restart from it so that both endpoints sit in the lowest valley found
                drop = float(1000 * (e1[k] - e1[0]) / (2 * Lz))
                reseeds.append(drop)
                print(f"  image {k} lies {-drop:.2f} meV/A below the endpoints; restarting from it",
                      flush=True)
                X = images[k].copy()
                X.calc = calc32
                relax(X, fmax=pc["fmax_endpoints"], steps=pc["steps_endpoints"])
                continue
            break
        write(out / "initial.extxyz", X)
        write(out / "final.extxyz", F)
        write(out / "band_stage1.extxyz", images)

        ci, ni = find_cores(X, perfR, anion, scan_cores[best])
        cf, nf = find_cores(F, perfR, anion, ci - lam * geo["g"][:2])   # F = X shifted by -t
        moved = [float(min_image_2d(cf[k] - ci[k], cellR[:2, :2]) @ geo["g"][:2]) for k in range(2)]
        if min(ni.min(), nf.min()) > 0:
            print(f"core displacement along g between endpoints: {np.round(np.abs(moved), 2).tolist()} A "
                  f"(target {lam:.2f})", flush=True)
        else:
            moved = None
            print("cores not resolved by the centro-symmetry parameter; the endpoints are exact "
                  "translated copies of each other by construction", flush=True)

        meta = {
            "formula": cfg["system"]["formula"], "calculator": describe(cfg),
            "b_idx": b_idx.tolist(), "b_length": b_len, "plane": hkl.tolist(),
            "glide_period": lam, "period_vector": geo["period_vector"], "natoms": len(X),
            "images": n_img, "line_length": Lz, "core_shift_along_g": moved,
            "cores_flagged": [ni.tolist(), nf.tolist()], "max_endpoint_displacement": max_disp,
            "reseeds_meV_per_A": reseeds,
            "energy_perfect_eV": e_perfect, "energy_valley_eV": energy(X),
            "scan": [{"start_A": s * lam, "E_eV": e, "core_g_A": g} for s, e, g, _ in scan],
            "scan_spread_meV_per_A": float(1000 * (e_scan.max() - e_scan.min()) / (2 * Lz)),
        }
        save_json(meta, ckpt)

    # 5. converge the plain band; accept the climbing image only if it converges
    #    without running away (a runaway climbing image signals a broken path)
    tol = 1e-3 * 2 * Lz
    neb = NEB(images, climb=False, allow_shared_calculator=True, method="improvedtangent")
    plain_ok = run_band(neb, False, 2 * pc["fmax_neb"], int(pc["steps_neb"]))
    status = "plain band not converged"
    neb_ok = False
    if plain_ok:
        status = "plain band"
        saved = [im.positions.copy() for im in images]
        e_ref = np.array(neb.energies, float)
        cap = e_ref.max() + max(0.5 * (e_ref.max() - e_ref[0]), 5 * tol)
        ran_away = []

        def guard(n):
            if np.max(n.energies) > cap:
                ran_away.append(True)
                return False
            return True

        climb_ok = run_band(neb, True, pc["fmax_neb"], int(pc["steps_neb"]) // 2, guard)
        if climb_ok:
            status, neb_ok = "climbing image", True
        else:
            for im, p0 in zip(images, saved):
                im.positions = p0
            status += " (climbing image ran away)" if ran_away else " (climbing image not converged)"
    print(f"band: {status}", flush=True)
    energies = [energy(im) for im in images]
    write(out / "band.extxyz", images)
    lam = meta["glide_period"]
    b_len = meta["b_length"]

    prof = path_profile(energies, [im.positions for im in images], cellR, 2, Lz, b_len, lam)
    res = {**meta, "neb_converged": neb_ok, "band_status": status,
           "energy_excess_eV_per_A": float((energies[0] - meta["energy_perfect_eV"]) / (2 * Lz)),
           "energies_eV": energies, "energy_dtype_used": used["energy_dtype"], **prof}
    save_json(res, out / "peierls.json")
    print(f"Peierls barrier {prof['barrier_meV_per_A']:.2f} meV/A, Peierls stress "
          f"~ {prof['peierls_stress_GPa'] * 1000:.0f} MPa from the steepest slope, "
          f"{prof['peierls_stress_sine_GPa'] * 1000:.0f} MPa for a sinusoidal profile "
          f"({status}); "
          f"scan spread {res['scan_spread_meV_per_A']:.2f} meV/A")
    e = np.array(prof["e_eV_per_A"])
    if abs(e[-1]) > 0.05 * max(e.max(), 1e-6):
        print("warning: the two endpoints differ in energy by more than 5% of the barrier")
    if e.min() < -0.1 * max(e.max(), 1e-6):
        print("warning: an image lies below the endpoints; the valley found by the scan is not the "
              "lowest one, increase peierls.scan_points")


if __name__ == "__main__":
    main()
