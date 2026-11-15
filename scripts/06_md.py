"""NVT molecular dynamics of the dislocated or perfect cell at one temperature.

Restartable: a checkpoint is written with every frame chunk; rerunning the
same command continues from the last checkpoint.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read
from ase.md import MDLogger

from hdt.atomistic import (FrameWriter, init_velocities, load_checkpoint, make_thermostat,
                           save_checkpoint)
from hdt.calculators import describe, get_calculator
from hdt.config import load_config, load_json, runs_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--system", choices=["dislocation", "bulk"], required=True)
    ap.add_argument("--T", type=float, required=True)
    ap.add_argument("--steps", type=int, help="production steps (default: from plan.json)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    md = cfg["md"]
    T = args.T
    tkey = str(int(T)) if float(T).is_integer() else str(T)
    out = runs_dir(cfg, "md", f"{args.system}_T{tkey}")

    src = runs_dir(cfg, "dislocation") / ("relaxed.extxyz" if args.system == "dislocation" else "perfect.extxyz")
    atoms = read(src)
    plan = load_json(runs_dir(cfg) / "plan.json")
    steps = args.steps or plan["production_steps"][args.system]
    eq_steps = plan["equil_steps"]
    dt = md["timestep_fs"]
    every = max(1, int(round(md["sample_every_fs"] / dt)))

    te = load_json(runs_dir(cfg) / "thermal_expansion.json")
    scale = te.get(tkey, te.get(str(T), {"scale": 1.0}))["scale"]
    cores = np.array(atoms.info.get("cores_xy", [])).reshape(-1, 2)
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
    cores = cores * scale

    calc = get_calculator(cfg)
    atoms.calc = calc
    ckpt = out / "checkpoint.npz"
    meta_path = out / "meta.json"
    seed = args.seed if args.seed is not None else int(T * 7 + (args.system == "bulk"))

    if ckpt.exists():
        done = load_checkpoint(atoms, ckpt)
        state = json.loads((Path(str(ckpt) + ".json")).read_text())
        print(f"resuming at production step {done} / {steps}")
    else:
        init_velocities(atoms, T, seed=seed)
        dyn = make_thermostat(atoms, T, dt, md["taut_fs"], seed=seed)
        dyn.attach(MDLogger(dyn, atoms, str(out / "equil.log"), header=True, peratom=True, mode="w"),
                   interval=500)
        t0 = time.time()
        dyn.run(eq_steps)
        print(f"equilibration {eq_steps} steps in {time.time() - t0:.0f} s")
        done = 0
        state = {"chunk_index": 0}
        save_json({
            "system": args.system, "T": T, "scale": scale, "timestep_fs": dt,
            "sample_every_steps": every, "frame_dt_ps": every * dt / 1000,
            "symbols": atoms.get_chemical_symbols(), "cell": atoms.cell.array,
            "cores_xy": cores, "b_length": atoms.info.get("b_length"),
            "calculator": describe(cfg), "seed": seed, "equil_steps": eq_steps,
        }, meta_path)
        save_checkpoint(atoms, ckpt, 0, state)

    remaining = steps - done
    if remaining <= 0:
        print("already finished")
        return
    # keep chunks aligned with the sampling interval
    chunk_frames = int(md["chunk_frames"])
    remaining -= remaining % every
    dyn = make_thermostat(atoms, T, dt, md["taut_fs"], seed=seed + done)
    writer = FrameWriter(atoms, out, chunk_frames, start_index=state["chunk_index"])
    dyn.attach(MDLogger(dyn, atoms, str(out / "md.log"), header=(done == 0), peratom=True, mode="a"),
               interval=1000)

    t0 = time.time()
    start = done
    block = every * chunk_frames
    while remaining > 0:
        n = min(block, remaining)
        for _ in range(n // every):
            dyn.run(every)
            writer.step = start + dyn.nsteps
            writer()
        writer.flush()
        done = start + dyn.nsteps
        remaining -= n
        save_checkpoint(atoms, ckpt, done, {"chunk_index": writer.index})
        rate = len(atoms) * (done - start) / max(time.time() - t0, 1e-9)
        print(f"{args.system} T={T:g} K: {done}/{steps} steps, {rate:.2e} atom-steps/s", flush=True)

    (out / "DONE").write_text(f"{done}\n")


if __name__ == "__main__":
    main()
