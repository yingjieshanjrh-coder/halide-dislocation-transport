"""Measure MD throughput on the dislocation cell and split the time budget across runs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase.io import read

from hdt.atomistic import benchmark_md
from hdt.calculators import describe, get_calculator
from hdt.config import load_config, runs_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--budget-hours", type=float, help="override md.budget_hours")
    args = ap.parse_args()
    cfg = load_config(args.config)
    md = cfg["md"]
    budget_h = args.budget_hours or md["budget_hours"]

    disl = read(runs_dir(cfg, "dislocation") / "relaxed.extxyz")
    calc = get_calculator(cfg)
    rate = benchmark_md(disl, calc, dt_fs=md["timestep_fs"])
    print(f"{describe(cfg)}: {rate:.3e} atom-steps/s on {len(disl)} atoms")

    temps = md["temperatures"]
    n = len(disl)
    dt = md["timestep_fs"]
    eq_steps = int(md["equil_ps"] * 1000 / dt)
    # reserve ~3 % for the thermal-expansion runs
    total = 0.97 * budget_h * 3600 * rate
    per_T = total / len(temps)
    f_bulk = md["bulk_fraction"]
    disl_steps = per_T * (1 - f_bulk) / n - eq_steps
    bulk_steps = per_T * f_bulk / n - eq_steps
    cap = int(md["max_ps"] * 1000 / dt)
    disl_steps = int(min(max(disl_steps, 0), cap))
    bulk_steps = int(min(max(bulk_steps, 0), cap))

    plan = {"rate_atom_steps_per_s": rate, "natoms": n, "budget_hours": budget_h,
            "temperatures": temps, "equil_steps": eq_steps,
            "production_steps": {"dislocation": disl_steps, "bulk": bulk_steps},
            "production_ps": {"dislocation": disl_steps * dt / 1000, "bulk": bulk_steps * dt / 1000}}
    save_json(plan, runs_dir(cfg) / "plan.json")
    print(f"per temperature: dislocation {plan['production_ps']['dislocation']:.0f} ps, "
          f"bulk {plan['production_ps']['bulk']:.0f} ps")
    if plan["production_ps"]["dislocation"] < md["min_ps"]:
        print("warning: production run shorter than md.min_ps; reduce the cell, the number of "
              "temperatures, or use a faster model (enable_cueq, smaller model)")


if __name__ == "__main__":
    main()
