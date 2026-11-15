"""Li transport near the dislocation cores versus the perfect crystal.

For every temperature:
  * perfect cell: Li MSD (all components) and axial (z) diffusivity; CSP
    distribution of the anion sublattice, used as the core-detection threshold;
  * dislocated cell: core positions tracked from window-averaged anion CSP,
    axial Li diffusivity in radial shells around the cores (atoms must stay in
    the shell for the whole lag), Li density profile, framework mobility check.
Then Arrhenius fits for every series.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hdt import transport as tr
from hdt.config import load_config, load_json, runs_dir, save_json
from hdt.screw import min_image_2d
from hdt.structure_metrics import centrosymmetry, locate_cores


def load_run(d):
    meta = load_json(d / "meta.json")
    files = sorted(d.glob("frames_*.npz"))
    if not files:
        return meta, None
    pos = np.concatenate([np.load(f)["pos"] for f in files])
    return meta, pos


def lag_frames(lags_ps, dtp, F):
    out = sorted({max(1, int(round(t / dtp))) for t in lags_ps})
    return [L for L in out if L < F // 2]


def window_csp(pos_an, cell, W):
    nwin = len(pos_an) // W
    vals = []
    avg = []
    for w in range(nwin):
        p = pos_an[w * W:(w + 1) * W].mean(axis=0)
        avg.append(p)
        vals.append(centrosymmetry(p, cell))
    return np.array(avg), np.array(vals)


def axial_D(pos_li, r, edges, lags, dtp, min_samples):
    msd, cnt = tr.shell_axial_msd(pos_li, r, edges, lags)
    t = np.array(lags) * dtp
    D, err = [], []
    for s in range(len(edges) - 1):
        ok = cnt[s] >= min_samples
        if ok.sum() >= 2:
            d, e = tr.fit_diffusion(t[ok], msd[s, ok], dim=1)
        else:
            d, e = np.nan, np.nan
        D.append(d)
        err.append(e)
    return np.array(D), np.array(err), msd, cnt


def analyze(meta, pos, cfg, csp_threshold=None):
    an_cfg = cfg["analysis"]
    sym = np.array(meta["symbols"])
    li = sym == cfg["system"]["mobile"]
    anion = sym == cfg["system"]["anion"]
    fw = ~li
    cell = np.array(meta["cell"])
    A = cell[:2, :2]
    Lz = float(np.linalg.norm(cell[2]))
    dtp = float(meta["frame_dt_ps"])

    com = pos[:, fw].astype(np.float64).mean(axis=1)
    shift = (com - com[0])[:, None, :]
    pli = pos[:, li].astype(np.float64) - shift
    pan = pos[:, anion].astype(np.float64) - shift
    F = len(pli)
    res = {"T": meta["T"], "frames": F, "ps": F * dtp, "n_li": int(li.sum())}

    half = F // 2
    res["anion_msd_half_run"] = float(((pan[half:] - pan[:-half]) ** 2).sum(axis=2).mean()) if half else np.nan

    lo, hi = an_cfg["bulk_fit_ps"]
    hi = min(hi, F * dtp / 3)
    lags_all = np.unique(np.linspace(max(1, lo / dtp), max(2, hi / dtp), 12).astype(int))
    m = tr.msd_components(pli, lags_all)
    Dxyz = [tr.fit_diffusion(lags_all * dtp, m[:, k], dim=1)[0] for k in range(3)]
    res["D_xyz_A2ps"] = Dxyz
    res["D_total_A2ps"] = float(np.mean(Dxyz))

    W = max(2, int(round(an_cfg["window_ps"] / dtp)))
    avg_an, csp = window_csp(pan, cell, W)
    lags = lag_frames(an_cfg["lags_ps"], dtp, F)
    res["lags_ps"] = [L * dtp for L in lags]

    if meta["system"] == "bulk":
        res["csp_threshold"] = float(np.percentile(csp, an_cfg["csp_percentile"]))
        r = np.zeros((F, pli.shape[1]))
        D, e, msd, cnt = axial_D(pli, r, [0.0, np.inf], lags, dtp, an_cfg["min_samples"])
        res["D_axial_A2ps"], res["D_axial_err"] = float(D[0]), float(e[0])
        return res

    thr = csp_threshold if csp_threshold is not None else float(np.percentile(csp, 99.0))
    cores = np.array(meta["cores_xy"], dtype=float)
    track = []
    counts = []
    for w in range(len(avg_an)):
        cores, cnt = locate_cores(avg_an[w][:, :2], csp[w], thr, cores, A, r_track=an_cfg["r_track"])
        track.append(cores.copy())
        counts.append(cnt)
    track = np.array(track)
    cores_f = np.repeat(track, W, axis=0)
    if len(cores_f) < F:
        cores_f = np.concatenate([cores_f, np.repeat(track[-1:], F - len(cores_f), axis=0)])
    cores_f = cores_f[:F]

    r = tr.distance_to_cores(pli[:, :, :2], cores_f, A)
    edges = list(an_cfg["shell_edges"])
    D, e, msd, cnt = axial_D(pli, r, edges, lags, dtp, an_cfg["min_samples"])
    res.update({
        "csp_threshold": thr, "shell_edges": edges,
        "D_shell_axial_A2ps": D.tolist(), "D_shell_axial_err": e.tolist(),
        "shell_msd": msd.tolist(), "shell_counts": cnt.tolist(),
        "core_track_first": track[0].tolist(), "core_track_last": track[-1].tolist(),
        "core_drift_A": [float(np.linalg.norm(min_image_2d(track[-1][k] - track[0][k], A)))
                         for k in range(track.shape[1])],
        "flagged_anions_mean": np.mean(counts, axis=0).tolist(),
    })

    imgs = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ A
    sep = min(np.linalg.norm(track[-1][1] - track[-1][0] + imgs, axis=1))
    rmax = 0.5 * sep
    bins = np.arange(0, rmax + 1e-9, an_cfg["density_bin"])
    if len(bins) > 2:
        mean_rho = pli.shape[1] / abs(np.linalg.det(cell))
        rc, rho = tr.radial_density(r, track.shape[1], Lz, bins, mean_rho)
        res["density_r"], res["density_rel"] = rc.tolist(), rho.tolist()
    res["core_separation_final"] = float(sep)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mdroot = runs_dir(cfg, "md")
    outdir = runs_dir(cfg, "results")

    temps = cfg["md"]["temperatures"]
    rows = []
    per_T = {}
    for T in temps:
        tk = str(int(T)) if float(T).is_integer() else str(T)
        rec = {}
        bdir, ddir = mdroot / f"bulk_T{tk}", mdroot / f"dislocation_T{tk}"
        thr = None
        if (bdir / "meta.json").exists():
            meta, pos = load_run(bdir)
            if pos is not None:
                rec["bulk"] = analyze(meta, pos, cfg)
                thr = rec["bulk"]["csp_threshold"]
        if (ddir / "meta.json").exists():
            meta, pos = load_run(ddir)
            if pos is not None:
                rec["dislocation"] = analyze(meta, pos, cfg, csp_threshold=thr)
        if not rec:
            continue
        per_T[tk] = rec
        save_json(rec, outdir / f"T{tk}.json")

        row = {"T": T}
        if "bulk" in rec:
            row["D_bulk_axial"] = rec["bulk"]["D_axial_A2ps"]
            row["D_bulk_total"] = rec["bulk"]["D_total_A2ps"]
        if "dislocation" in rec:
            d = rec["dislocation"]
            for k, v in enumerate(d["D_shell_axial_A2ps"]):
                row[f"D_shell{k}"] = v
            row["core_drift_max"] = max(d["core_drift_A"])
            row["anion_msd"] = d["anion_msd_half_run"]
            if "D_bulk_axial" in row and row["D_bulk_axial"] > 0:
                row["ratio_core_bulk"] = d["D_shell_axial_A2ps"][0] / row["D_bulk_axial"]
        rows.append(row)

        msg = f"T = {T} K"
        if "D_bulk_axial" in row:
            msg += f" | bulk D_z = {row['D_bulk_axial']:.3e} A^2/ps"
        if "D_shell0" in row:
            msg += f" | core D_z = {row['D_shell0']:.3e}"
        if "ratio_core_bulk" in row:
            msg += f" | ratio = {row['ratio_core_bulk']:.2f}"
        print(msg)
        if "dislocation" in rec:
            d = rec["dislocation"]
            if max(d["core_drift_A"]) > 5.0:
                print(f"  note: cores moved by up to {max(d['core_drift_A']):.1f} A during the run")
            if d["anion_msd_half_run"] > 2.0:
                print(f"  warning: anion sublattice mobile (MSD {d['anion_msd_half_run']:.1f} A^2); "
                      "check for melting or amorphisation at this temperature")

    if not rows:
        print("no MD output found")
        return

    series = {}
    Ts = np.array([r["T"] for r in rows], float)
    keys = sorted({k for r in rows for k in r if k.startswith("D_")})
    for k in keys:
        D = np.array([r.get(k, np.nan) for r in rows], float)
        series[k] = tr.arrhenius(Ts, D)
    save_json({"rows": rows, "arrhenius": series, "units": {"D": "A^2/ps", "Ea": "eV"}},
              outdir / "summary.json")

    cols = ["T"] + keys + [c for c in ["ratio_core_bulk", "core_drift_max", "anion_msd"]
                           if any(c in r for r in rows)]
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\nActivation energies (eV):")
    for k, v in series.items():
        if np.isfinite(v["Ea"]):
            err = f" +/- {v['Ea_err']:.3f}" if np.isfinite(v["Ea_err"]) else ""
            print(f"  {k:14s} {v['Ea']:.3f}{err}  (n = {v['n']})")


if __name__ == "__main__":
    main()
