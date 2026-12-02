"""Structure and dynamics around the dislocation cores in the MD runs.

    python scripts/11_core_environment.py --runs config.yaml:csp config_Li3ScCl6.yaml:field ...

For every dislocation run (cores from the centro-symmetry tracking in
results/<run>.json, ':csp', or from the Burgers-circuit tracks in
core_track.json, ':field') and every 1 ps window:

* radial number densities of Li and of the anions around the nearest core,
  normalised by the density far from the cores (> --far A);
* the radial distribution of local closure defects (+/- b triangles that are
  not the two dislocations) around the nearest core;
* the anion mean-squared displacement over --lag-ps, by distance from the core.

Writes runs/core_environment.json.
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
from hdt.core_fit import CircuitTracker, _wrap_pbc, line_displacements, reference_fractions

EDGES = np.arange(0.0, 20.01, 1.0)


def nearest_core_distance(xy, cores, A):
    d = np.stack([np.linalg.norm(_wrap_pbc(xy - c, A), axis=1) for c in cores])
    return d.min(axis=0)


def annulus_area(cores, A, edges, n=200000, seed=0):
    """Area of each distance bin around the nearest core, by uniform sampling of the cell."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2)) @ A
    h, _ = np.histogram(nearest_core_distance(pts, cores, A), edges)
    return h / n * abs(np.linalg.det(A))


def run_tracks(d, method, cfg, wf):
    """Core positions (frames, 2, 2) for each frame."""
    if method == "field":
        t = load_json(d / "core_track.json")
        tr = np.repeat(np.array(t["track_xy"]), int(t["window_frames"]), axis=0)
    else:
        res = runs_dir(cfg, "results")
        name = d.name
        tk = name.split("_T")[1]
        f = res / (f"T{tk}.json" if name.startswith("dislocation_T") else f"{name}.json")
        r = load_json(f)
        r = r.get("dislocation", r)
        meta = load_json(d / "meta.json")
        per = int(round(r["core_track_dt_ps"] / meta["frame_dt_ps"]))
        tr = np.repeat(np.array(r["core_track_xy"]), per, axis=0)
    return tr


def analyse(d, cfg, method, lag_ps, far):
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
    pos = pos - (com - com[0])[:, None, :]
    cell = np.array(meta["cell"], float)
    A = cell[:2, :2]
    b = float(np.linalg.norm(cell[2])) / dj["repeats"][2]
    dt = meta["frame_dt_ps"]
    wf = max(1, int(round(1.0 / dt)))
    tracks = run_tracks(d, method, cfg, wf)
    F = min(len(pos), len(tracks))
    sep_min = cfg["analysis"]["min_core_separation"]

    f_ref = reference_fractions(perfect, dj["tilt"])[an]
    tracker = CircuitTracker(f_ref, cell, b)
    nb = len(EDGES) - 1
    h_li, h_an, h_def, area = np.zeros(nb), np.zeros(nb), np.zeros(nb), np.zeros(nb)
    n_used = 0
    lag = max(1, int(round(lag_ps / dt)))
    msd_sum, msd_cnt = np.zeros(nb), np.zeros(nb)
    for w in range(F // wf):
        s = slice(w * wf, (w + 1) * wf)
        cores = tracks[s].mean(axis=0)
        sep = np.linalg.norm(_wrap_pbc(cores[1] - cores[0], A))
        if sep < sep_min:
            continue
        p = pos[s].mean(axis=0)
        h_li += np.histogram(nearest_core_distance(p[li, :2], cores, A), EDGES)[0]
        h_an += np.histogram(nearest_core_distance(p[an, :2], cores, A), EDGES)[0]
        area += annulus_area(cores, A, EDGES, n=40000, seed=w)
        _, u = line_displacements(p[an], cell, f_ref)
        P, N = tracker.defects(u)
        allx = np.concatenate([P, N]) if len(P) + len(N) else np.zeros((0, 2))
        if len(allx):
            dd = nearest_core_distance(allx, cores, A)
            # the two triangles closest to each core are the dislocations themselves
            keep = np.ones(len(dd), bool)
            for c in cores:
                dc = np.linalg.norm(_wrap_pbc(allx - c, A), axis=1)
                keep[np.argmin(dc)] = False
            h_def += np.histogram(dd[keep], EDGES)[0]
        n_used += 1
        i0 = w * wf
        if i0 + lag < F:
            dr = pos[i0 + lag, an] - pos[i0, an]
            r0 = nearest_core_distance(pos[i0, an, :2], cores, A)
            m = np.sum(dr ** 2, axis=1)
            idx = np.digitize(r0, EDGES) - 1
            ok = (idx >= 0) & (idx < nb)
            np.add.at(msd_sum, idx[ok], m[ok])
            np.add.at(msd_cnt, idx[ok], 1)
    if n_used == 0:
        return {"run": d.name, "windows_used": 0}
    mid = 0.5 * (EDGES[1:] + EDGES[:-1])
    farm = mid > far
    rho_li = h_li / area
    rho_an = h_an / area
    return {
        "run": d.name, "T": meta["T"], "core_method": method, "windows_used": n_used,
        "r_A": mid.tolist(),
        "li_density_rel": (rho_li / rho_li[farm].mean()).tolist(),
        "anion_density_rel": (rho_an / rho_an[farm].mean()).tolist(),
        "defects_per_window": (h_def / n_used).tolist(),
        "defect_areal_density_per_nm2": (h_def / area * 100.0).tolist(),
        "anion_msd_A2": (msd_sum / np.maximum(msd_cnt, 1)).tolist(),
        "anion_msd_lag_ps": lag * dt,
        "defects_total_per_window": float(h_def.sum() / n_used),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="config.yaml:csp or config.yaml:field")
    ap.add_argument("--lag-ps", type=float, default=10.0)
    ap.add_argument("--far", type=float, default=12.0)
    ap.add_argument("--temperature", type=float, default=450.0)
    args = ap.parse_args()
    out = []
    for item in args.runs:
        c, method = item.split(":")
        cfg = load_config(ROOT / c)
        for d in sorted(runs_dir(cfg, "md").glob("dislocation*_T*")):
            if abs(float(d.name.split("_T")[1]) - args.temperature) > 1e-6:
                continue
            r = analyse(d, cfg, method, args.lag_ps, args.far)
            if r is None:
                continue
            r["formula"] = cfg["system"]["formula"]
            r["calculator"] = cfg["calculator"].get("type")
            out.append(r)
            if r.get("windows_used"):
                print(f"{r['formula']:9s} {c:24s} {r['run']:22s} windows {r['windows_used']:4d} "
                      f"Li(0-3A) {np.mean(r['li_density_rel'][:3]):.2f} "
                      f"Cl(0-3A) {np.mean(r['anion_density_rel'][:3]):.2f} "
                      f"defects/window {r['defects_total_per_window']:.1f}", flush=True)
            else:
                print(f"{r['formula']:9s} {r['run']:22s} no window with separated cores", flush=True)
    save_json(out, ROOT / "runs" / "core_environment.json")


if __name__ == "__main__":
    main()
