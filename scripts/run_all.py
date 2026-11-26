"""Run the full workflow, skipping steps whose outputs already exist.

    python scripts/run_all.py --config config.yaml
    python scripts/run_all.py --jobs 3          # three MD runs at a time on one GPU

Safe to interrupt and restart: finished steps are skipped and MD resumes from
its last checkpoint. Reference (perfect-crystal) runs are scheduled first so
that the dislocation runs can use their core-detection threshold.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hdt.config import load_config, runs_dir


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def cmd(script, cfg_path, *extra):
    return [sys.executable, "-u", str(ROOT / "scripts" / script), "--config", cfg_path, *map(str, extra)]


def run(script, cfg_path, *extra, log):
    t0 = time.time()
    log(" ".join(cmd(script, cfg_path, *extra)[2:]))
    subprocess.run(cmd(script, cfg_path, *extra), check=True)
    log(f"    finished in {(time.time() - t0) / 60:.1f} min")


def run_md_pool(tasks, cfg_path, jobs, logdir, log, ready=lambda task, busy: True):
    """Run MD tasks (system, T[, tag]) with at most ``jobs`` processes alive.

    ``ready(task, busy)`` decides whether a pending task may start now; ``busy``
    holds the tasks that are running or still waiting. If nothing is running
    and nothing is ready, the first waiting task starts anyway.
    """
    pending = list(tasks)
    active = []
    failed = []
    while pending or active:
        while len(active) < jobs:
            busy = {a[1] for a in active} | set(pending)
            nxt = next((x for x in pending if ready(x, busy)), None)
            if nxt is None and not active and pending:
                nxt = pending[0]
            if nxt is None:
                break
            pending.remove(nxt)
            system, T = nxt[0], nxt[1]
            tag = nxt[2] if len(nxt) > 2 else None
            label = f"{system}-{tag}" if tag else system
            extra = ["--system", system, "--T", T] + (["--tag", tag] if tag else [])
            lf = open(logdir / f"md_{label}_T{T}.log", "a", encoding="utf-8")
            p = subprocess.Popen(cmd("06_md.py", cfg_path, *extra), stdout=lf, stderr=subprocess.STDOUT)
            active.append((p, nxt, lf, time.time(), label))
            log(f"start MD {label} T={T} (pid {p.pid})")
        time.sleep(5)
        still = []
        for p, task, lf, t0, label in active:
            rc = p.poll()
            if rc is None:
                still.append((p, task, lf, t0, label))
                continue
            lf.close()
            dt = (time.time() - t0) / 60
            if rc == 0:
                log(f"done  MD {label} T={task[1]} in {dt:.0f} min")
            else:
                log(f"FAILED MD {label} T={task[1]} (exit {rc}); see {lf.name}")
                failed.append(task)
        active = still
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cif", help="starting structure instead of the Materials Project query")
    ap.add_argument("--jobs", type=int, help="concurrent MD processes (default md.jobs)")
    ap.add_argument("--skip-md", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jobs = args.jobs or cfg["md"].get("jobs", 1)
    R = runs_dir(cfg)
    logdir = runs_dir(cfg, "logs")
    log = Log(R / "pipeline.log")

    if not (R / "structures" / "bulk_input.vasp").exists():
        run("00_fetch_structure.py", args.config, *(["--cif", args.cif] if args.cif else []), log=log)
    if not (R / "bulk" / "bulk.json").exists():
        run("01_relax_bulk.py", args.config, log=log)
    if not (R / "gsfe" / "gsfe_summary.json").exists() and cfg["dislocation"]["burgers"] == "auto":
        run("02_gsfe.py", args.config, log=log)
    if not (R / "dislocation" / "dislocation.json").exists():
        run("03_build_dislocation.py", args.config, log=log)
    plan_f = R / "plan.json"
    if not plan_f.exists() or json.loads(plan_f.read_text()).get("version", 1) < 2:
        run("04_benchmark_plan.py", args.config, "--jobs", jobs, log=log)
    # the benchmark falls back to one process when concurrency does not pay off
    jobs = min(jobs, json.loads(plan_f.read_text()).get("jobs", jobs))
    te_f = R / "thermal_expansion.json"
    te = json.loads(te_f.read_text()) if te_f.exists() else {}
    if any(str(T) not in te for T in cfg["md"]["temperatures"]):
        run("05_thermal_expansion.py", args.config, log=log)

    failed = []
    if not args.skip_md:
        temps = cfg["md"]["temperatures"]
        tk = [str(int(T)) if float(T).is_integer() else str(T) for T in temps]
        # references first; within each group, lowest temperature first (slowest to converge)
        def finished(s, t):
            f = R / "md" / f"{s}_T{t}" / "DONE"
            if not f.exists():
                return False
            ps = json.loads(f.read_text() or "{}").get("ps", float("inf"))
            # a raised md.min_ps reopens dislocation runs that stopped earlier
            return s == "bulk" or ps >= cfg["md"]["min_ps"] - 1e-6

        tasks = [(s, t) for s in ("bulk", "dislocation") for t in sorted(tk, key=float)
                 if not finished(s, t)]

        def ready(task, busy):
            # a dislocation run waits until the reference run at the same T is no longer busy
            s, t = task[0], task[1]
            return s == "bulk" or ("bulk", t) not in busy

        # replicas: same temperature, cores started elsewhere in the crystal
        rep = cfg.get("replicas") or {}
        if rep.get("runs"):
            rT = rep["temperature"]
            rt = str(int(rT)) if float(rT).is_integer() else str(rT)
            for r in rep["runs"]:
                if not (R / f"dislocation_{r['tag']}" / "dislocation.json").exists():
                    run("03_build_dislocation.py", args.config, "--tag", r["tag"], "--offset",
                        *r["offset"], "--dtype", rep.get("relax_dtype", "float32"),
                        "--steps", rep.get("relax_steps", 1000), log=log)
                f = R / "md" / f"dislocation-{r['tag']}_T{rt}" / "DONE"
                rmin = rep.get("min_ps", cfg["md"]["min_ps"])
                if not f.exists() or json.loads(f.read_text() or "{}").get("ps", 0) < rmin - 1e-6:
                    tasks.append(("dislocation", rt, r["tag"]))

        failed = run_md_pool(tasks, args.config, jobs, logdir, log, ready=ready)
        if failed:
            # one retry: runs resume from their last checkpoint
            log(f"retrying {len(failed)} failed MD run(s) once")
            failed = run_md_pool(failed, args.config, jobs, logdir, log, ready=ready)
        if failed:
            log(f"{len(failed)} MD run(s) failed: {failed}")

    run("07_analyze.py", args.config, log=log)
    run("08_plot.py", args.config, log=log)
    if not args.skip_md and failed:
        sys.exit(2)  # lets windows/run.ps1 try again; finished runs are skipped


if __name__ == "__main__":
    main()
