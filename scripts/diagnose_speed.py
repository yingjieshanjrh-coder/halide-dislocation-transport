"""Find out what limits MD speed: GPU compute, GPU power limit or CPU overhead.

Times force calls on the dislocation cell for a few models while sampling
GPU utilisation and power with nvidia-smi. Writes runs/diagnose_speed.txt.
"""

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


class GpuSampler:
    FIELDS = "utilization.gpu,power.draw,power.limit,clocks.sm,pstate"

    def __init__(self, interval=0.5):
        self.interval = interval
        self.rows = []
        self._stop = threading.Event()
        self._t = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={self.FIELDS}",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                f = [x.strip() for x in out.splitlines()[0].split(",")]

                def num(x):  # laptop GPUs report some fields as [N/A]
                    try:
                        return float(x)
                    except ValueError:
                        return float("nan")

                self.rows.append((num(f[0]), num(f[1]), num(f[2]), num(f[3]), f[4]))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.rows = []
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def summary(self):
        if not self.rows:
            return None
        a = np.array([r[:4] for r in self.rows])
        with np.errstate(all="ignore"):
            m = [np.nanmean(a[:, k]) if np.isfinite(a[:, k]).any() else float("nan") for k in range(4)]
        return {"util": m[0], "power": m[1], "power_limit": m[2], "sm_clock": m[3],
                "pstate": self.rows[-1][4]}


def time_calls(atoms, calc, n=10, warm=3):
    import torch
    atoms = atoms.copy()
    atoms.calc = calc
    for _ in range(warm):
        atoms.positions += 1e-3
        atoms.get_forces()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        atoms.positions += 1e-3
        atoms.get_forces()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="*", default=["medium-mpa-0", "small"])
    args = ap.parse_args()

    import torch
    from mace.calculators import mace_mp

    from hdt.cells import dislocation_cell, reference_cell
    from hdt.config import load_config, runs_dir

    cfg = load_config(args.config)
    if not (runs_dir(cfg, "dislocation") / "dislocation.json").exists():
        print("building the dislocation cell first (scripts/03_build_dislocation.py)...", flush=True)
        subprocess.run([sys.executable, "-u", str(Path(__file__).parent / "03_build_dislocation.py"),
                        "--config", args.config], check=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
        f"GPU {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
    try:
        import cuequivariance_torch  # noqa: F401
        say("cuequivariance: installed")
    except ImportError:
        say("cuequivariance: not installed")

    disl, ref = dislocation_cell(cfg), reference_cell(cfg)
    gpu = GpuSampler()
    with gpu:
        time.sleep(2)
    idle = gpu.summary()
    if idle:
        say(f"idle: util {idle['util']:.0f} %, power {idle['power']:.0f} / {idle['power_limit']:.0f} W, "
            f"SM clock {idle['sm_clock']:.0f} MHz, {idle['pstate']}")

    results = {}
    for model in args.models:
        calc = mace_mp(model=model, device="cuda", default_dtype="float32")
        for name, at in (("dislocation", disl), ("reference", ref)):
            torch.cuda.reset_peak_memory_stats()
            with gpu:
                t = time_calls(at, calc)
            g = gpu.summary() or {}
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            free, total = (x / 2 ** 30 for x in torch.cuda.mem_get_info())
            g.update(peak_gb=peak, free_gb=free, total_gb=total)
            results[(model, name)] = (t, g)
            say(f"{model:14s} {name:11s} {len(at):5d} atoms: {t * 1000:7.1f} ms/call, "
                f"{len(at) / t:.2e} atom-steps/s | GPU util {g.get('util', float('nan')):.0f} %, "
                f"power {g.get('power', float('nan')):.0f} W, SM {g.get('sm_clock', float('nan')):.0f} MHz, "
                f"peak memory {g['peak_gb']:.1f} GB (free {g['free_gb']:.1f} of {g['total_gb']:.1f} GB)")
        del calc
        torch.cuda.empty_cache()

    say()
    t_d, g_d = results[(args.models[0], "dislocation")]
    t_r, _ = results[(args.models[0], "reference")]
    scaling = (t_d / t_r) / (len(disl) / len(ref))
    util = g_d.get("util", np.nan)
    power, limit = g_d.get("power", np.nan), g_d.get("power_limit", np.nan)
    say(f"time per atom, large vs small cell: {scaling:.2f} (1 = compute bound, << 1 = fixed overhead)")
    if g_d["free_gb"] < 1.0 or g_d["peak_gb"] > 0.8 * g_d["total_gb"]:
        say("diagnosis: GPU memory nearly full; on Windows the driver then moves data to system "
            "RAM and everything slows down. Use md.jobs 1, a smaller cell, or set 'CUDA - Sysmem "
            "Fallback Policy' to 'Prefer No Sysmem Fallback' in the NVIDIA Control Panel.")
    elif np.isfinite(util) and util < 40:
        say("diagnosis: CPU / Python overhead dominates (GPU mostly idle). Concurrent runs "
            "(md.jobs 2-3) should help.")
    elif np.isfinite(power) and np.isfinite(limit) and power < 0.5 * limit:
        say("diagnosis: GPU busy but drawing well below its power limit. Plug in the charger and "
            "select the performance/turbo mode (Armoury Crate), then rerun this script.")
    else:
        say("diagnosis: GPU compute bound. Speed-ups now come from the model (smaller model, "
            "cuequivariance) or a 2 fs timestep, not from concurrency.")
    if len(args.models) > 1:
        t_s, _ = results[(args.models[1], "dislocation")]
        say(f"{args.models[1]} is {t_d / t_s:.1f}x faster than {args.models[0]} on the dislocation cell")

    out = runs_dir(cfg) / "diagnose_speed.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
