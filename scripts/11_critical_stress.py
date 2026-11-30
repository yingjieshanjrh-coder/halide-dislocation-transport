"""Peierls stress of a screw dislocation by quasi-static shear loading at 0 K.

1. The screw quadrupole is relaxed together with the cell.
2. A simple shear on the glide plane is applied in small increments; after
   each increment the atoms are relaxed at fixed cell, the resolved shear
   stress is read from the virial, and the cores are located by fitting the
   elastic screw field to the framework displacements.
3. The Peierls stress is the largest resolved shear stress reached before a
   core moves by more than half a Peierls period. The increment is then
   refined from the last configuration before the jump.

Both shear senses are loaded, since the two are not equivalent in a
low-symmetry crystal. The glide plane can be given or chosen as the plane
with the lowest unstable stacking-fault energy along b (``plane: auto``).

    python scripts/11_critical_stress.py --config config.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read, write

from hdt.atomistic import insert_screw_quadrupole, oriented_supercell, relax
from hdt.calculators import describe, get_calculator, release_gpu_cache
from hdt.config import load_config, load_json, runs_dir, save_json
from hdt.loading import apply_shear, core_shift, displacement_field, fit_cores, resolved_shear_stress
from hdt.peierls import glide_geometry, in_plane_shortest

DEFAULTS = {"dgamma": 0.004, "dgamma_fine": 0.001, "max_gamma": 0.08, "fmax": 0.02,
            "steps": 600, "steps_cell": 1500, "jump_fraction": 0.5, "senses": [1, -1],
            "dtype": "float32", "gpu_memory_fraction": 0.85}


def choose_plane(gsfe, b_idx):
    """Plane (hkl) containing b with the lowest unstable stacking-fault energy along b."""
    best = None
    for p in gsfe.get("planes", []):
        if np.dot(p["hkl"], b_idx) != 0:
            continue
        for path in p["paths"]:
            if path["b_idx"] in (list(b_idx), [-x for x in b_idx]):
                if best is None or path["gamma_us"] < best[1]:
                    best = (p["hkl"], path["gamma_us"])
    return best


def load_one_sense(X0, sense, ctx, lc, log):
    """Shear X0 in the given sense until a core jumps; returns the history and the result."""
    n, g, lam, b, perf, mask, calc = (ctx[k] for k in ("n", "g", "lam", "b", "perf", "mask", "calc"))
    X = X0.copy()
    X.calc = calc
    A0 = X.cell.array[:2, :2]
    xy, uz = displacement_field(X, perf, mask)
    start, _ = fit_cores(xy, uz, A0, b, ctx["cores"])
    cores = start.copy()
    gamma, hist = 0.0, []
    last_ok = (X.copy(), gamma, cores.copy())
    jumped = False
    for stage, dg in enumerate((lc["dgamma"], lc["dgamma_fine"])):
        X, gamma, cores = last_ok[0].copy(), last_ok[1], last_ok[2].copy()
        X.calc = calc
        # the refinement only needs to cover the last coarse increment
        limit = lc["max_gamma"] if stage == 0 else gamma + lc["dgamma"]
        while gamma < limit - 1e-9:
            apply_shear(X, n, sense * dg)
            gamma += dg
            relax(X, fmax=lc["fmax"], steps=lc["steps"])
            tau = resolved_shear_stress(X, n)
            xy, uz = displacement_field(X, perf, mask)
            A = X.cell.array[:2, :2]
            cores, rms = fit_cores(xy, uz, A, b, cores)
            sh = core_shift(cores, start, A, g)
            release_gpu_cache()
            hist.append({"dgamma": dg, "gamma": gamma, "tau_MPa": 1000 * tau,
                         "shift_A": sh.tolist(), "fit_rms_A": rms})
            log(f"  sense {sense:+d}  gamma {gamma:.4f}  tau {1000 * tau:8.1f} MPa  "
                f"core shifts {sh[0]:6.2f} {sh[1]:6.2f} A  (fit rms {rms:.2f} A)")
            if np.max(np.abs(sh)) > lc["jump_fraction"] * lam:
                if stage == 0:
                    jumped = True
                    ctx["jump_structures"].append((sense, dg, X.copy()))
                break
            last_ok = (X.copy(), gamma, cores.copy())
        if not jumped:
            break
    pre = [h for h in hist if np.max(np.abs(h["shift_A"])) <= lc["jump_fraction"] * lam]
    tau_c = max((sense * h["tau_MPa"] for h in pre), default=float("nan"))
    return {"sense": sense, "jumped": jumped, "tau_c_MPa": tau_c if jumped else None,
            "tau_lower_bound_MPa": None if jumped else tau_c, "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lc = {**DEFAULTS, **cfg.get("loading", {})}
    cfg["calculator"]["gpu_memory_fraction"] = lc["gpu_memory_fraction"]
    pc = cfg["peierls"]
    dc = cfg["dislocation"]
    out = runs_dir(cfg, "loading")
    logf = open(out / "loading.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    cell0 = bulk.cell.array
    gsfe_file = runs_dir(cfg, "gsfe") / "gsfe_summary.json"
    gsfe = load_json(gsfe_file) if gsfe_file.exists() else {}
    if pc["burgers"] == "shortest":
        b_idx = in_plane_shortest(cell0, pc["plane"])
    else:
        b_idx = np.asarray(pc["burgers"], int)
    gamma_us = None
    if pc["plane"] == "auto":
        best = choose_plane(gsfe, b_idx.tolist())
        if best is None:
            raise SystemExit("plane: auto needs a GSFE plane containing b (gsfe.planes)")
        hkl, gamma_us = np.asarray(best[0], int), best[1]
    else:
        hkl = np.asarray(pc["plane"], int)
        best = choose_plane({"planes": [p for p in gsfe.get("planes", []) if p["hkl"] == hkl.tolist()]},
                            b_idx.tolist())
        gamma_us = best[1] if best else None
    b_len = float(np.linalg.norm(b_idx @ cell0))

    perfect, info = oriented_supercell(bulk, b_idx, dc["cross_section"], dc["min_line_length"])
    geo = glide_geometry(cell0, info["P"], hkl, b_idx)
    lam = geo["period"]
    log(f"{cfg['system']['formula']}: b = {b_idx.tolist()} ({b_len:.3f} A), plane {hkl.tolist()}"
        f"{' (lowest gamma_us along b)' if pc['plane'] == 'auto' else ''}, glide period {lam:.3f} A, "
        f"{len(perfect)} atoms")

    calc = get_calculator(cfg, dtype=lc["dtype"])
    f_q = out / "quadrupole_relaxed.extxyz"
    off0 = np.asarray(dc["core_offset"], float)
    q0, cores_ins, _ = insert_screw_quadrupole(perfect, b_len, off0, dc["image_sum"])
    if f_q.exists():
        q0 = read(f_q)
    else:
        q0.calc = calc
        relax(q0, fmax=lc["fmax"], steps=lc["steps_cell"], cell=True,
              logfile=str(out / "relax_cell.log"))
        write(f_q, q0)
    q0.calc = calc
    release_gpu_cache()
    tau0 = resolved_shear_stress(q0, geo["normal"])
    log(f"quadrupole relaxed with the cell; residual resolved shear stress {1000 * tau0:.1f} MPa")

    mask = np.array(q0.get_chemical_symbols()) != cfg["system"]["mobile"]
    A = q0.cell.array[:2, :2]
    to_relaxed = np.linalg.inv(perfect.cell.array[:2, :2]) @ A
    ctx = {"n": geo["normal"], "g": geo["g"], "lam": lam, "b": b_len, "perf": perfect,
           "mask": mask, "calc": calc, "cores": np.asarray(cores_ins) @ to_relaxed,
           "jump_structures": []}

    res = []
    for s in lc["senses"]:
        f_s = out / f"sense_{'p' if s > 0 else 'm'}.json"
        if f_s.exists():
            r = load_json(f_s)
        else:
            r = load_one_sense(q0, int(s), ctx, lc, log)
            save_json(r, f_s)
        res.append(r)
        if r["jumped"]:
            log(f"sense {s:+d}: Peierls stress {r['tau_c_MPa']:.0f} MPa")
        else:
            log(f"sense {s:+d}: no core jump up to gamma = {lc['max_gamma']}, "
                f"tau > {r['tau_lower_bound_MPa']:.0f} MPa")
    for s, dg, X in ctx["jump_structures"]:
        write(out / f"jump_{'p' if s > 0 else 'm'}.extxyz", X)

    vals = [r["tau_c_MPa"] for r in res if r["jumped"]]
    summary = {
        "formula": cfg["system"]["formula"], "calculator": describe(cfg), "dtype": lc["dtype"],
        "b_idx": b_idx.tolist(), "b_length": b_len, "plane": hkl.tolist(),
        "plane_choice": "auto" if pc["plane"] == "auto" else "given",
        "gamma_us_J_m2": gamma_us, "glide_period": lam, "natoms": len(q0),
        "residual_tau_MPa": 1000 * tau0,
        "senses": [{k: r[k] for k in ("sense", "jumped", "tau_c_MPa", "tau_lower_bound_MPa")} for r in res],
        "tau_P_min_MPa": min(vals) if vals else None,
        "tau_P_mean_MPa": float(np.mean(vals)) if vals else None,
        "settings": lc,
    }
    save_json(summary, out / "critical_stress.json")
    if vals:
        log(f"Peierls stress {min(vals):.0f} MPa (easier sense), mean of senses "
            f"{np.mean(vals):.0f} MPa")


if __name__ == "__main__":
    main()
