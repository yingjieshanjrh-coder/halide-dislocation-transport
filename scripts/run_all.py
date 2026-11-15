"""Run the full workflow, skipping steps whose outputs already exist.

    python scripts/run_all.py --config config.yaml

Safe to interrupt and restart: finished steps are skipped and MD resumes
from its last checkpoint.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hdt.config import load_config, runs_dir


def run(script, cfg_path, *extra, log):
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--config", cfg_path, *map(str, extra)]
    t0 = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {' '.join(cmd[1:])}", flush=True)
    log.write(f"[{stamp}] {' '.join(cmd[1:])}\n")
    log.flush()
    subprocess.run(cmd, check=True)
    msg = f"    finished in {(time.time() - t0) / 60:.1f} min"
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cif", help="starting structure instead of the Materials Project query")
    ap.add_argument("--skip-md", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    R = runs_dir(cfg)
    log = open(R / "pipeline.log", "a")

    if not (R / "structures" / "bulk_input.vasp").exists():
        run("00_fetch_structure.py", args.config, *(["--cif", args.cif] if args.cif else []), log=log)
    if not (R / "bulk" / "bulk.json").exists():
        run("01_relax_bulk.py", args.config, log=log)
    if not (R / "gsfe" / "gsfe_summary.json").exists() and cfg["dislocation"]["burgers"] == "auto":
        run("02_gsfe.py", args.config, log=log)
    if not (R / "dislocation" / "dislocation.json").exists():
        run("03_build_dislocation.py", args.config, log=log)
    if not (R / "plan.json").exists():
        run("04_benchmark_plan.py", args.config, log=log)
    if not (R / "thermal_expansion.json").exists():
        run("05_thermal_expansion.py", args.config, log=log)

    if not args.skip_md:
        for T in cfg["md"]["temperatures"]:
            tk = str(int(T)) if float(T).is_integer() else str(T)
            for system in ("dislocation", "bulk"):
                if not (R / "md" / f"{system}_T{tk}" / "DONE").exists():
                    run("06_md.py", args.config, "--system", system, "--T", T, log=log)
            # analyse as we go so partial results are available if the run is stopped
            run("07_analyze.py", args.config, log=log)

    run("07_analyze.py", args.config, log=log)
    run("08_plot.py", args.config, log=log)
    log.close()


if __name__ == "__main__":
    main()
