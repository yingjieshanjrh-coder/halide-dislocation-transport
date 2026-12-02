"""Motion of the dislocation cores in the MD runs, located from the displacement field.

    python scripts/09_core_mobility.py --configs config.yaml config_Li3ScCl6.yaml config_Li3ErCl6.yaml

For every dislocation run the cores are located every ``--window-ps`` by
Burgers circuits on the anion columns (hdt/core_fit.py); the track is written to the run folder (core_track.json, used
by 07_analyze.py with analysis.core_method: field). Core mean-squared
displacements along the glide direction and normal to it give a core
diffusivity. Writes runs/core_mobility.{json,txt}.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from ase.io import read

from hdt.analysis import load_run
from hdt.config import load_config, load_json, runs_dir, save_json
from hdt.core_fit import CircuitTracker, mobility, reference_fractions
from hdt.peierls import glide_geometry


def analyse_run(d, cfg, window_ps):
    meta, pos = load_run(d)
    if pos is None:
        return None
    R = Path(cfg["paths"]["runs"])
    tag = d.name.split("_T")[0].replace("dislocation-", "")
    ddir = R / ("dislocation" if tag == "dislocation" else f"dislocation_{tag}")
    perfect = read(ddir / "perfect.extxyz")
    dj = load_json(ddir / "dislocation.json")
    sym = np.array(meta["symbols"])
    li = sym == cfg["system"]["mobile"]
    an = sym == cfg["system"]["anion"]
    pos = pos.astype(np.float64)
    com = pos[:, ~li].mean(axis=1)
    pa = pos[:, an] - (com - com[0])[:, None, :]          # framework drift removed
    cell = np.array(meta["cell"], float)
    A = cell[:2, :2]
    b = float(np.linalg.norm(cell[2])) / dj["repeats"][2]
    f_ref = reference_fractions(perfect, dj["tilt"])[an]
    wf = max(1, int(round(window_ps / meta["frame_dt_ps"])))

    tracker = CircuitTracker(f_ref, cell, b)
    track, removed, found = tracker.track(pa, cell, f_ref, meta["cores_xy"], window=wf)
    save_json({"window_frames": wf, "dt_ps": wf * meta["frame_dt_ps"], "track_xy": track.tolist(),
               "disorder_pairs": removed.tolist(), "found": found.tolist(),
               "column_spacing_A": tracker.spacing}, d / "core_track.json")

    bulk = read(R / "structures" / "bulk_relaxed.vasp")
    hkl = np.asarray(cfg["peierls"]["plane"], int)
    geo = glide_geometry(bulk.cell.array, np.array(dj["P"]), hkl, np.array(dj["b_idx"]))
    g = (geo["g"][:2] @ np.linalg.inv(perfect.cell.array[:2, :2])) @ A   # into the MD cell
    res = mobility(track, wf * meta["frame_dt_ps"], g, A)
    res.update({"run": d.name, "T": meta["T"], "b_length": b, "glide_plane": hkl.tolist(),
                "glide_direction": (g / np.linalg.norm(g)).tolist(),
                "glide_period": geo["period"], "column_spacing_A": tracker.spacing,
                "disorder_pairs_mean": float(np.mean(removed)),
                "cores_found_fraction": float(found.mean())})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["config.yaml"])
    ap.add_argument("--window-ps", type=float, default=1.0)
    args = ap.parse_args()
    rows = []
    for c in args.configs:
        cfg = load_config(ROOT / c)
        for d in sorted(runs_dir(cfg, "md").glob("dislocation*_T*")):
            r = analyse_run(d, cfg, args.window_ps)
            if r is None:
                continue
            r["formula"] = cfg["system"]["formula"]
            r["calculator"] = cfg["calculator"].get("type")
            rows.append(r)
            print(f"{r['formula']:9s} {r['run']:22s} D_g = {r['g']['D_A2_per_ps']:.3f} +/- "
                  f"{r['g']['D_err']:.3f}, D_n = {r['n']['D_A2_per_ps']:.3f} +/- {r['n']['D_err']:.3f} "
                  f"A^2/ps; cores found {100 * r['cores_found_fraction']:.0f}%, "
                  f"disorder pairs {r['disorder_pairs_mean']:.1f}", flush=True)
    if not rows:
        return
    save_json(rows, ROOT / "runs" / "core_mobility.json")
    lines = [f"{'material':9s} {'run':22s} {'T':>5s} {'ps':>5s} {'D_glide':>8s} {'err':>7s} "
             f"{'D_normal':>8s} {'err':>7s} {'net glide (A)':>16s} {'min sep':>7s} {'found':>6s} {'pairs':>6s}",
             f"{'':9s} {'':22s} {'K':>5s} {'':>5s} {'A2/ps':>8s} {'':>7s} {'A2/ps':>8s}"]
    for r in rows:
        lines.append(f"{r['formula']:9s} {r['run']:22s} {r['T']:5.0f} {r['duration_ps']:5.0f} "
                     f"{r['g']['D_A2_per_ps']:8.3f} {r['g']['D_err']:7.3f} "
                     f"{r['n']['D_A2_per_ps']:8.3f} {r['n']['D_err']:7.3f} "
                     f"{np.round(r['g']['net_A'], 1).tolist()!s:>16s} {r['separation_min_A']:7.1f} "
                     f"{100 * r['cores_found_fraction']:5.0f}% {r['disorder_pairs_mean']:6.1f}")
    text = "\n".join(lines)
    (ROOT / "runs" / "core_mobility.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
