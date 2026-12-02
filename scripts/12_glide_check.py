"""Control for the local-frame estimator: apparent axial motion of the anions near the cores.

    python scripts/12_glide_check.py --runs config_Li3ScCl6.yaml:field config.yaml:csp

The anions do not diffuse, so their local-frame axial mean-squared
displacement near a core measures what core motion (glide sweeping atoms by
part of b) adds to the estimator. It is compared with the Li value in the same
shell and with the anions far from the cores. Writes runs/glide_check.json.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

import numpy as np

from hdt.analysis import load_run
from hdt.config import load_config, runs_dir, save_json
from hdt.core_fit import _wrap_pbc
from hdt.transport import framework_neighbors

_spec = importlib.util.spec_from_file_location("env", ROOT / "scripts" / "11_core_environment.py")
env = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(env)


def local_msd(z_x, z_fw, nbr, origins, L):
    """Mean of (dz_x - mean dz of its neighbours)^2 over lag L for each origin; (n_o, n_x)."""
    o = origins[origins + L < len(z_x)]
    dz = z_x[o + L] - z_x[o]
    dfw = z_fw[o + L] - z_fw[o]                       # (n_o, n_fw)
    ref = dfw[np.arange(len(o))[:, None, None], nbr[o]].mean(axis=2)   # (n_o, n_x)
    return o, (dz - ref) ** 2


def check(d, cfg, method, lag_ps, r_core, r_far):
    meta, pos = load_run(d)
    sym = np.array(meta["symbols"])
    li = sym == cfg["system"]["mobile"]
    an = sym == cfg["system"]["anion"]
    fw = ~li
    pos = pos.astype(np.float64)
    cell = np.array(meta["cell"], float)
    A = cell[:2, :2]
    dt = meta["frame_dt_ps"]
    tracks = env.run_tracks(d, method, cfg, 1)
    F = min(len(pos), len(tracks))
    pos = pos[:F]
    L = int(round(lag_ps / dt))
    stride = max(1, int(round(2.0 / dt)))
    origins = np.arange(0, F - L, stride)
    zfw = pos[:, fw, 2]
    out = {}
    for name, mask, k_extra in (("Li", li, 0), ("anion", an, 1)):
        nb = framework_neighbors(pos[:, mask], pos[:, fw], cell, k=8 + k_extra)
        if k_extra:
            nb = nb[:, :, 1:]                          # drop the atom itself
        o, m = local_msd(pos[:, mask, 2], zfw, nb, origins, L)
        r0 = np.stack([env.nearest_core_distance(pos[i, mask, :2], tracks[i], A) for i in o])
        sep = np.array([np.linalg.norm(_wrap_pbc(tracks[i][1] - tracks[i][0], A)) for i in o])
        good = sep >= cfg["analysis"]["min_core_separation"]
        if not good.any():
            return None
        mm, rr = m[good], r0[good]
        out[name] = {"core": float(mm[rr < r_core].mean()), "far": float(mm[rr > r_far].mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--lag-ps", type=float, default=10.0)
    ap.add_argument("--temperature", type=float, default=450.0)
    args = ap.parse_args()
    res = []
    for item in args.runs:
        c, method = item.split(":")
        cfg = load_config(ROOT / c)
        for d in sorted(runs_dir(cfg, "md").glob("dislocation*_T*")):
            if abs(float(d.name.split("_T")[1]) - args.temperature) > 1e-6:
                continue
            r = check(d, cfg, method, args.lag_ps, 4.0, 10.0)
            if r is None:
                continue
            r.update({"formula": cfg["system"]["formula"], "run": d.name,
                      "calculator": cfg["calculator"]["type"], "lag_ps": args.lag_ps})
            res.append(r)
            print(f"{r['formula']:9s} {r['run']:22s} local-frame axial MSD at {args.lag_ps:g} ps (A^2): "
                  f"Li core {r['Li']['core']:.2f} far {r['Li']['far']:.2f} | "
                  f"anion core {r['anion']['core']:.3f} far {r['anion']['far']:.3f}", flush=True)
    save_json(res, ROOT / "runs" / "glide_check.json")


if __name__ == "__main__":
    main()
