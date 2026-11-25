"""Zero-pressure lattice scale factor at each MD temperature.

Short NVT runs of a small bulk cell at a few isotropic scale factors; the mean
pressure is interpolated linearly to zero.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read

from hdt.atomistic import mean_pressure_gpa
from hdt.calculators import get_calculator
from hdt.config import timestep, load_config, load_json, runs_dir, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    te = cfg["thermal_expansion"]
    if not te.get("enabled", True):
        save_json({str(T): {"scale": 1.0, "disabled": True} for T in cfg["md"]["temperatures"]},
                  runs_dir(cfg) / "thermal_expansion.json")
        print("thermal expansion disabled: MD at the relaxed 0 K lattice")
        return
    md = cfg["md"]
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    widths = bulk.cell.volume / np.linalg.norm(np.cross(bulk.cell[[1, 2, 0]], bulk.cell[[2, 0, 1]]), axis=1)
    rep = np.maximum(1, np.ceil(te["min_width"] / widths)).astype(int)
    small = bulk.repeat(tuple(int(x) for x in rep))
    calc = get_calculator(cfg)
    dt = timestep(cfg)
    eq = int(te["equil_ps"] * 1000 / dt)
    ns = int(te["sample_ps"] * 1000 / dt)
    print(f"bulk cell repeated {rep.tolist()} -> {len(small)} atoms")

    out_f = runs_dir(cfg) / "thermal_expansion.json"
    res = load_json(out_f) if out_f.exists() else {}
    for T in md["temperatures"]:
        if str(T) in res and not res[str(T)].get("disabled"):
            continue  # already computed in an earlier run
        pts = []

        def measure(sc):
            at = small.copy()
            at.set_cell(at.cell.array * sc, scale_atoms=True)
            p, e = mean_pressure_gpa(at, calc, T, dt, eq, ns)
            pts.append((float(sc), p, e))
            return p

        for sc in te["scales"]:
            measure(sc)
        # extend the scan until the pressure changes sign, so the root is interpolated
        sc = max(x[0] for x in pts)
        while min(x[1] for x in pts) > 0 and sc + te["step"] <= te["max_scale"] + 1e-9:
            sc += te["step"]
            measure(sc)
        pts.sort()
        s_arr = np.array([x[0] for x in pts])
        p_arr = np.array([x[1] for x in pts])
        bracketed = bool(p_arr.min() <= 0 <= p_arr.max())
        k, c = np.polyfit(s_arr, p_arr, 1)
        s0 = float(np.clip(-c / k, s_arr.min() - te["step"], te["max_scale"])) if k < 0 else 1.0
        res[str(T)] = {"scale": s0, "bracketed": bracketed, "points": pts}
        vol = 100 * (s0 ** 3 - 1)
        print(f"T = {T} K: scale {s0:.4f} (volume {vol:+.1f} %), P at s=1: {p_arr[0]:+.2f} GPa"
              + ("" if bracketed else "  [extrapolated]"))
        if s0 > te["warn_scale"]:
            print(f"  warning: linear expansion above {100 * (te['warn_scale'] - 1):.1f} %; the "
                  "potential is likely too soft. Compare with a second model or set "
                  "thermal_expansion.enabled: false to run at the 0 K lattice.")
        save_json(res, out_f)  # after every temperature, so an interruption loses little
    save_json(res, out_f)


if __name__ == "__main__":
    main()
