"""Measure MD throughput and split the time budget across runs.

    python scripts/04_benchmark_plan.py                 # current model, one process
    python scripts/04_benchmark_plan.py --jobs 3        # aggregate speed of 3 concurrent runs
    python scripts/04_benchmark_plan.py --models        # compare benchmark.models from the config
    python scripts/04_benchmark_plan.py --check-dt 2.0  # NVE energy drift at a 2 fs timestep

Small cells leave most of a GPU idle, so several MD processes in parallel
usually give a higher total throughput than one; --jobs measures this.
"""

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from ase import units

from hdt.atomistic import benchmark_md, init_velocities
from hdt.calculators import describe, get_calculator
from hdt.cells import dislocation_cell, reference_cell
from hdt.config import load_config, runs_dir, save_json


def cells(cfg):
    return dislocation_cell(cfg), reference_cell(cfg)


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def worker(cfg_path, out, nsteps):
    cfg = load_config(cfg_path)
    disl, _ = cells(cfg)
    calc = get_calculator(cfg)
    rate = benchmark_md(disl, calc, dt_fs=1.0, nsteps=nsteps)
    Path(out).write_text(json.dumps({"rate": rate, "t_end": time.time()}))


def parallel_rate(cfg_path, jobs, nsteps, tmp):
    procs, files = [], []
    for j in range(jobs):
        f = Path(tmp) / f"bench_{j}.json"
        f.unlink(missing_ok=True)
        files.append(f)
        procs.append(subprocess.Popen([sys.executable, __file__, "--config", cfg_path,
                                       "--worker", str(f), "--nsteps", str(nsteps)]))
    for p in procs:
        p.wait()
    rates = [json.loads(f.read_text())["rate"] for f in files if f.exists()]
    if len(rates) != jobs:
        raise SystemExit("a benchmark worker failed (out of GPU memory?)")
    return float(np.sum(rates)), rates


def nve_drift(atoms, calc, dt_fs, T=550.0, ps=2.0):
    from ase.md.verlet import VelocityVerlet
    at = atoms.copy()
    at.calc = calc
    init_velocities(at, T, seed=3)
    dyn = VelocityVerlet(at, dt_fs * units.fs)
    n = int(ps * 1000 / dt_fs)
    E = []
    for _ in range(20):
        dyn.run(max(1, n // 20))
        E.append(at.get_total_energy() / len(at))
    t = np.linspace(0, ps, len(E))
    return float(np.polyfit(t, E, 1)[0] * 1000), float((max(E) - min(E)) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--budget-hours", type=float)
    ap.add_argument("--jobs", type=int, help="concurrent MD processes (default md.jobs)")
    ap.add_argument("--models", action="store_true", help="benchmark every entry of benchmark.models")
    ap.add_argument("--check-dt", type=float, help="report NVE energy drift at this timestep (fs)")
    ap.add_argument("--nsteps", type=int, default=100)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        worker(args.config, args.worker, args.nsteps)
        return

    cfg = load_config(args.config)
    md = cfg["md"]
    disl, ref = cells(cfg)

    if args.models:
        print(f"{'model':40s} atom-steps/s  ({len(disl)} atoms)")
        for m in [cfg["calculator"]] + list(cfg["benchmark"]["models"]):
            c2 = copy.deepcopy(cfg)
            c2["calculator"] = {**cfg["calculator"], **m}
            calc = None
            try:
                calc = get_calculator(c2)
                r = benchmark_md(disl, calc, dt_fs=1.0, nsteps=args.nsteps)
                print(f"{describe(c2):40s} {r:.3e}", flush=True)
            except Exception as e:  # missing package, unsupported option, ...
                print(f"{describe(c2):40s} failed: {type(e).__name__}: {e}", flush=True)
            finally:
                del calc
                free_gpu()
        return

    if args.check_dt:
        calc = get_calculator(cfg)
        for dt in sorted({1.0, args.check_dt}):
            slope, span = nve_drift(ref, calc, dt)
            print(f"dt = {dt:g} fs: NVE drift {slope:+.3f} meV/atom/ps (span {span:.2f} meV/atom)")
        print("a drift below ~0.5 meV/atom/ps is usually acceptable for diffusion runs")
        return

    # timestep: a number in the config is used as is; "auto" tries the candidate
    # value on the reference cell and keeps it if the NVE energy drift is small
    if isinstance(md["timestep_fs"], (int, float)):
        dt = float(md["timestep_fs"])
        drift = None
    else:
        ad = cfg["auto_dt"]
        calc = get_calculator(cfg)
        s1, _ = nve_drift(ref, calc, 1.0, ps=ad["ps"])
        s2, span = nve_drift(ref, calc, ad["candidate"], ps=ad["ps"])
        del calc
        free_gpu()
        # float32 forces drift a little even at 1 fs, so compare against that baseline
        ok = abs(s2) <= max(ad["max_drift"], 2.0 * abs(s1))
        dt = float(ad["candidate"]) if ok else 1.0
        drift = {"candidate_fs": ad["candidate"], "drift_1fs": s1, "drift_candidate": s2,
                 "span_meV_atom": span}
        print(f"timestep check: drift {s1:+.3f} (1 fs) vs {s2:+.3f} ({ad['candidate']:g} fs) "
              f"meV/atom/ps -> using {dt:g} fs", flush=True)

    jobs = args.jobs or md.get("jobs", 1)
    budget_h = args.budget_hours or md["budget_hours"]
    # all timing runs happen in child processes, so this process never holds
    # a copy of the model on the GPU while the workers run
    rate1, _ = parallel_rate(args.config, 1, args.nsteps, runs_dir(cfg))
    print(f"{describe(cfg)}: {rate1:.3e} atom-steps/s, one process, {len(disl)} atoms", flush=True)
    rate = rate1
    if jobs > 1:
        rate, _ = parallel_rate(args.config, jobs, args.nsteps, runs_dir(cfg))
        gain = rate / rate1
        print(f"{jobs} processes: {rate:.3e} atom-steps/s in total ({gain:.2f}x one process)")
        if gain < 1.15:
            print("concurrent runs give little here; use md.jobs: 1")
            rate, jobs = rate1, 1

    temps = md["temperatures"]
    eq = int(md["equil_ps"] * 1000 / dt)
    nd, nb = len(disl), len(ref)
    r = md["bulk_time_ratio"]
    # reserve ~3 % for the thermal-expansion runs
    total = 0.97 * budget_h * 3600 * rate
    per_T = total / len(temps)
    disl_steps = (per_T - eq * (nd + nb)) / (nd + r * nb)
    cap = int(md["max_ps"] * 1000 / dt)
    rnd = int(md["round_ps"] * 1000 / dt)
    # round to the nearest multiple of round_ps, at least one multiple
    disl_steps = int(min(max(round(disl_steps / rnd), 1) * rnd, cap))
    bulk_steps = int(min(max(round(r * disl_steps / rnd), 1) * rnd, cap))

    plan = {"version": 2, "timestep_fs": dt, "timestep_check": drift,
            "rate_atom_steps_per_s": rate, "rate_single_process": rate1, "jobs": jobs,
            "natoms": {"dislocation": nd, "bulk": nb}, "budget_hours": budget_h,
            "temperatures": temps, "equil_steps": eq,
            "production_steps": {"dislocation": disl_steps, "bulk": bulk_steps},
            "production_ps": {"dislocation": disl_steps * dt / 1000, "bulk": bulk_steps * dt / 1000}}
    save_json(plan, runs_dir(cfg) / "plan.json")
    print(f"reference cell {nb} atoms; per temperature (upper limit, runs stop early when "
          f"converged): dislocation {plan['production_ps']['dislocation']:.0f} ps, "
          f"bulk {plan['production_ps']['bulk']:.0f} ps")
    need = len(temps) * (md["min_ps"] * 1000 / dt) * (nd + r * nb) / (0.97 * 3600 * rate)
    print(f"time needed for md.min_ps at every temperature: {need:.1f} h (budget {budget_h:g} h)")
    if plan["production_ps"]["dislocation"] < md["min_ps"]:
        print("warning: upper limit below md.min_ps; use --jobs, a faster model (--models), "
              "a 2 fs timestep (--check-dt 2), fewer temperatures or a smaller cross-section")


if __name__ == "__main__":
    main()
