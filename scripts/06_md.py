"""NVT molecular dynamics of the dislocated cell or the perfect reference at one temperature.

* Restartable: a checkpoint is written after every block; rerunning the same
  command continues from it.
* Adaptive length: after ``md.min_ps`` the run is analysed every
  ``md.check_every_ps`` and stops once the relative standard error of the
  axial Li diffusivity (core shell for the dislocated cell, whole cell for the
  reference) drops below ``md.target_rel_err``. ``--steps`` or plan.json
  give the upper limit.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.md import MDLogger

from hdt.analysis import analyze, bulk_csp_threshold, load_run, relative_error
from hdt.atomistic import (FrameWriter, init_velocities, load_checkpoint, make_thermostat,
                           save_checkpoint)
from hdt.calculators import describe, get_calculator, gpu_reserved_gb, release_gpu_cache
from hdt.cells import dislocation_cell, reference_cell
from hdt.config import timestep, load_config, load_json, runs_dir, save_json


def tkey(T):
    return str(int(T)) if float(T).is_integer() else str(T)


def scale_for(cfg, T):
    if not cfg["thermal_expansion"].get("enabled", True):
        return 1.0
    f = runs_dir(cfg) / "thermal_expansion.json"
    if not f.exists():
        return 1.0
    te = load_json(f)
    return te.get(tkey(T), te.get(str(T), {"scale": 1.0}))["scale"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--system", choices=["dislocation", "bulk"], required=True)
    ap.add_argument("--T", type=float, required=True)
    ap.add_argument("--steps", type=int, help="maximum production steps (default: plan.json)")
    ap.add_argument("--no-adaptive", action="store_true", help="always run the full length")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", help="replica name (dislocation runs only)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    md = cfg["md"]
    T = args.T
    name = f"{args.system}-{args.tag}" if args.tag else args.system
    out = runs_dir(cfg, "md", f"{name}_T{tkey(T)}")
    rep = cfg.get("replicas") or {}
    if args.system == "bulk":
        min_ps = md["bulk_min_ps"]
    elif args.tag:
        min_ps = rep.get("min_ps", md["min_ps"])
    else:
        min_ps = md["min_ps"]
    if (out / "DONE").exists():
        info = json.loads((out / "DONE").read_text() or "{}")
        if info.get("ps", float("inf")) >= min_ps - 1e-6:
            print("already finished")
            return
        # md.min_ps was raised after this run finished: extend it from its checkpoint
        print(f"extending finished run ({info.get('ps')} ps) to at least {min_ps:g} ps")
        (out / "DONE").unlink()

    atoms = dislocation_cell(cfg, args.tag) if args.system == "dislocation" else reference_cell(cfg)

    plan_f = runs_dir(cfg) / "plan.json"
    plan = load_json(plan_f) if plan_f.exists() else {}
    dt = timestep(cfg)
    steps = args.steps or plan.get("production_steps", {}).get(args.system) \
        or int(md["max_ps"] * 1000 / dt)
    if args.tag and rep.get("max_ps"):
        steps = int(rep["max_ps"] * 1000 / dt)
    eq_steps = plan.get("equil_steps", int(md["equil_ps"] * 1000 / dt))
    every = max(1, int(round(md["sample_every_fs"] / dt)))
    block = every * max(1, int(round(md["check_every_ps"] * 1000 / (every * dt))))
    steps = int(np.ceil(steps / block) * block)
    min_steps = int(min_ps * 1000 / dt)
    adaptive = md.get("adaptive", True) and not args.no_adaptive

    scale = scale_for(cfg, T)
    cores = np.array(atoms.info.get("cores_xy", [])).reshape(-1, 2) * scale
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)

    calc = get_calculator(cfg)
    atoms.calc = calc
    ckpt = out / "checkpoint.npz"
    seed = args.seed if args.seed is not None else int(T * 7 + (args.system == "bulk"))
    if args.tag and args.seed is None:
        seed += 1000 + 13 * sum(map(ord, args.tag))  # independent velocities for each replica

    if ckpt.exists():
        done = load_checkpoint(atoms, ckpt)
        state = json.loads(Path(str(ckpt) + ".json").read_text())
        print(f"resuming at production step {done}")
    else:
        init_velocities(atoms, T, seed=seed)
        dyn = make_thermostat(atoms, T, dt, md["taut_fs"], seed=seed)
        dyn.attach(MDLogger(dyn, atoms, str(out / "equil.log"), header=True, peratom=True, mode="w"),
                   interval=500)
        dyn.attach(release_gpu_cache, interval=100)
        t0 = time.time()
        dyn.run(eq_steps)
        print(f"equilibration {eq_steps} steps in {time.time() - t0:.0f} s", flush=True)
        done = 0
        state = {"chunk_index": 0}
        save_json({
            "system": args.system, "T": T, "scale": scale, "timestep_fs": dt,
            "sample_every_steps": every, "frame_dt_ps": every * dt / 1000,
            "symbols": atoms.get_chemical_symbols(), "cell": atoms.cell.array,
            "cores_xy": cores, "b_length": atoms.info.get("b_length"),
            "calculator": describe(cfg), "seed": seed, "equil_steps": eq_steps,
        }, out / "meta.json")
        save_checkpoint(atoms, ckpt, 0, state)

    thr = None
    if adaptive and args.system == "dislocation":
        thr = bulk_csp_threshold(runs_dir(cfg, "md", f"bulk_T{tkey(T)}"), cfg)
        if thr is None:
            print("note: no reference run yet; core detection uses this run's own CSP distribution")

    dyn = make_thermostat(atoms, T, dt, md["taut_fs"], seed=seed + done)
    writer = FrameWriter(atoms, out, block // every, start_index=state["chunk_index"])
    dyn.attach(release_gpu_cache, interval=every)
    dyn.attach(MDLogger(dyn, atoms, str(out / "md.log"), header=(done == 0), peratom=True, mode="a"),
               interval=1000)
    def converged_now():
        meta, pos = load_run(out)
        res = analyze(meta, pos, cfg, csp_threshold=thr, light=True)
        return relative_error(res)

    rel = float("inf")
    if adaptive and done >= min_steps:
        # resumed run: it may already have converged before it was interrupted
        rel = converged_now()
        print(f"resumed at {done * dt / 1000:.0f} ps, rel. error {rel:.2f}", flush=True)
        if rel <= md["target_rel_err"]:
            (out / "DONE").write_text(json.dumps({"steps": done, "ps": done * dt / 1000, "rel_err": rel}))
            return

    t0 = time.time()
    start = done
    while done < steps:
        for _ in range(block // every):
            dyn.run(every)
            writer.step = start + dyn.nsteps
            writer()
        writer.flush()
        done = start + dyn.nsteps
        save_checkpoint(atoms, ckpt, done, {"chunk_index": writer.index})
        rate = len(atoms) * (done - start) / max(time.time() - t0, 1e-9)
        msg = (f"{args.system} T={T:g} K: {done * dt / 1000:.0f}/{steps * dt / 1000:.0f} ps, "
               f"{rate:.2e} atom-steps/s, GPU reserve {gpu_reserved_gb():.1f} GB")
        if adaptive and done >= min_steps:
            rel = converged_now()
            msg += f", rel. error {rel:.2f}"
            if rel <= md["target_rel_err"]:
                print(msg + " -> converged", flush=True)
                break
        print(msg, flush=True)

    (out / "DONE").write_text(json.dumps({"steps": done, "ps": done * dt / 1000, "rel_err": rel}))


if __name__ == "__main__":
    main()
