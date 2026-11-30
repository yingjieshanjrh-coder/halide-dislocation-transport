"""Peierls barriers of the screw dislocation for several halides, then a comparison table.

    python scripts/run_peierls.py                     # config.yaml, config_Li3ScCl6.yaml, config_Li3ErCl6.yaml
    python scripts/run_peierls.py --configs config_Li3ScCl6.yaml

Finished steps are skipped. Writes runs/peierls_comparison.{json,txt}.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from hdt.config import load_config, load_json, runs_dir, save_json

DEFAULT = ["config.yaml", "config_Li3ScCl6.yaml", "config_Li3ErCl6.yaml"]


def step(script, cfg_path, log):
    """Run one script, echo its output and keep it in runs_peierls_logs/."""
    logdir = ROOT / "runs_peierls_logs"
    logdir.mkdir(exist_ok=True)
    lf = logdir / f"{Path(cfg_path).stem}_{Path(script).stem}.log"
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / script), "--config", cfg_path]
    t0 = time.time()
    log(" ".join(cmd[2:]))
    tail = []
    with open(lf, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
            tail = (tail + [line.rstrip()])[-15:]
        rc = p.wait()
    log(f"    {'finished' if rc == 0 else 'FAILED'} in {(time.time() - t0) / 60:.1f} min ({lf.name})")
    if rc != 0:
        for line in tail:
            log("    | " + line)
    return rc == 0


def gamma_us_along(gsfe, b_idx, plane):
    """Unstable stacking-fault energy on the glide plane along +/- b, if it was computed."""
    for p in gsfe.get("planes", []):
        if list(p["hkl"]) != list(plane):
            continue
        for path in p["paths"]:
            if path["b_idx"] in (list(b_idx), [-x for x in b_idx]):
                return path["gamma_us"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=DEFAULT)
    args = ap.parse_args()
    logf = open(ROOT / "runs_peierls.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rows = []
    for c in args.configs:
        if not (ROOT / c).exists():
            log(f"skipping {c}: not found")
            continue
        cfg = load_config(ROOT / c)
        R = runs_dir(cfg)
        ok = True
        if not (R / "structures" / "bulk_input.vasp").exists():
            ok = step("00_fetch_structure.py", c, log)
        if ok and not (R / "bulk" / "bulk.json").exists():
            ok = step("01_relax_bulk.py", c, log)
        gs = R / "gsfe" / "gsfe_summary.json"
        have = [list(p["hkl"]) for p in load_json(gs).get("planes", [])] if gs.exists() else []
        if ok and any(list(h) not in have for h in cfg["gsfe"]["planes"]):
            ok = step("02_gsfe.py", c, log)   # basal descriptor; failure does not stop the barrier
            ok = True
        if ok and not (R / "peierls" / "peierls.json").exists():
            ok = step("10_peierls.py", c, log)
        if not ok:
            log(f"{cfg['system']['formula']}: stopped, see the messages above")
            continue

        p = load_json(R / "peierls" / "peierls.json")
        b = load_json(R / "bulk" / "bulk.json")
        g = load_json(R / "gsfe" / "gsfe_summary.json") if (R / "gsfe" / "gsfe_summary.json").exists() else {}
        m = b["moduli_GPa"]
        rows.append({
            "formula": p["formula"], "b_idx": p["b_idx"], "b_length": p["b_length"],
            "glide_period": p["glide_period"], "barrier_meV_per_A": p["barrier_meV_per_A"],
            "peierls_stress_GPa": p["peierls_stress_GPa"],
            "peierls_stress_sine_GPa": p.get("peierls_stress_sine_GPa"),
            "neb_converged": p["neb_converged"], "energy_dtype_used": p.get("energy_dtype_used"),
            "core_shift_along_g": p["core_shift_along_g"],
            "plane": p["plane"],
            "gamma_us_glide_plane_J_m2": gamma_us_along(g, p["b_idx"], p["plane"]),
            "K_H_GPa": m["K_H"], "G_H_GPa": m["G_H"], "pugh_K_over_G": m["K_H"] / m["G_H"],
        })

    if not rows:
        return
    save_json(rows, ROOT / "runs" / "peierls_comparison.json")
    lines = [f"{'material':10s} {'plane':>6s} {'|b| A':>6s} {'period':>7s} {'barrier':>9s} "
             f"{'tau_P':>8s} {'tau_sin':>8s} {'g_us':>7s} {'K/G':>5s}",
             f"{'':10s} {'':>6s} {'':>6s} {'A':>7s} {'meV/A':>9s} {'MPa':>8s} {'MPa':>8s} "
             f"{'J/m2':>7s} {'':>5s}"]
    for r in rows:
        g = r["gamma_us_glide_plane_J_m2"]
        gus = f"{g:.3f}" if g is not None else "-"
        pl = "(" + "".join(str(h) for h in r["plane"]) + ")"
        lines.append(f"{r['formula']:10s} {pl:>6s} {r['b_length']:6.2f} {r['glide_period']:7.2f} "
                     f"{r['barrier_meV_per_A']:9.2f} {1000 * r['peierls_stress_GPa']:8.0f} "
                     f"{1000 * (r['peierls_stress_sine_GPa'] or float('nan')):8.0f} "
                     f"{gus:>7s} {r['pugh_K_over_G']:5.2f}"
                     + ("" if r["neb_converged"] else "  (band not fully converged)"))
    text = "\n".join(lines)
    (ROOT / "runs" / "peierls_comparison.txt").write_text(text + "\n", encoding="utf-8")
    log("\n" + text)


if __name__ == "__main__":
    main()
