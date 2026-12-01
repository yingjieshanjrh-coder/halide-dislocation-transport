"""Trajectory analysis shared by the MD driver (convergence checks) and 07_analyze.py.

Axial Li displacements are measured relative to the anion framework around
each ion's starting site, so lattice shifts caused by dislocation glide are
not counted as diffusion. Ions are binned by their distance to the nearest
core at the time origin. Standard errors come from block averaging.
"""

from pathlib import Path

import numpy as np

from . import transport as tr
from .config import load_json
from .screw import min_image_2d
from .structure_metrics import centrosymmetry, locate_cores


def load_run(d):
    d = Path(d)
    meta = load_json(d / "meta.json")
    if (d / "core_track.json").exists():         # written by scripts/09_core_mobility.py
        meta["core_track_field"] = load_json(d / "core_track.json")
    files = sorted(d.glob("frames_*.npz"))
    if not files:
        return meta, None
    return meta, np.concatenate([np.load(f)["pos"] for f in files])


def window_csp(pos_an, cell, W):
    avg, vals = [], []
    for w in range(max(1, len(pos_an) // W)):
        p = pos_an[w * W:(w + 1) * W].mean(axis=0)
        avg.append(p)
        vals.append(centrosymmetry(p, cell))
    return np.array(avg), np.array(vals)


def analyze(meta, pos, cfg, csp_threshold=None, light=False):
    """Analyse one run. ``light`` skips the density profile and the 3D MSD."""
    an = cfg["analysis"]
    sym = np.array(meta["symbols"])
    li = sym == cfg["system"]["mobile"]
    anion = sym == cfg["system"]["anion"]
    cell = np.array(meta["cell"], dtype=float)
    A = cell[:2, :2]
    Lz = float(np.linalg.norm(cell[2]))
    dtp = float(meta["frame_dt_ps"])
    is_bulk = meta["system"] == "bulk"

    com = pos[:, ~li].astype(np.float64).mean(axis=1)
    shift = (com - com[0])[:, None, :]
    pli = pos[:, li].astype(np.float64) - shift
    pan = pos[:, anion].astype(np.float64) - shift
    F = len(pli)
    res = {"T": meta["T"], "system": meta["system"], "frames": F, "ps": F * dtp,
           "n_li": int(li.sum()), "natoms": int(len(sym))}

    half = F // 2
    res["anion_msd_half_run"] = (float(((pan[half:] - pan[:-half]) ** 2).sum(axis=2).mean())
                                 if half else float("nan"))

    if not light:
        lo, hi = an["bulk_fit_ps"]
        hi = min(hi, F * dtp / 3)
        if hi / dtp >= 2:
            lg = np.unique(np.linspace(max(1, lo / dtp), max(2, hi / dtp), 12).astype(int))
            m = tr.msd_components(pli, lg)
            res["D_xyz_A2ps"] = [tr.fit_diffusion(lg * dtp, m[:, k], dim=1)[0] for k in range(3)]
            res["D_total_A2ps"] = float(np.mean(res["D_xyz_A2ps"]))

    lags = sorted({max(1, int(round(t / dtp))) for t in an["lags_ps"]})
    lags = [L for L in lags if L < F // 2]
    if len(lags) < 2:
        res["too_short"] = True
        return res
    lag_ps = np.array(lags) * dtp
    # blocks of at least 2.5x the longest lag; two or more are needed for an error bar
    nb = max(1, int(min(an["n_blocks"], (F * dtp) // (2.5 * lag_ps[-1]))))
    stride = max(1, int(round(an["origin_stride_ps"] / dtp)))
    origins = np.arange(0, F - lags[-1], stride)

    W = min(F, max(2, int(round(an["window_ps"] / dtp))))

    if is_bulk:
        if not light:
            _, csp = window_csp(pan, cell, W)
            res["csp_threshold"] = float(np.percentile(csp, an["csp_percentile"]))
        edges = [0.0, 1.0e9]
        r_all = np.zeros((F, pli.shape[1]))
    else:
        if an.get("core_method", "csp") == "field":
            # cores from the fitted displacement field (scripts/09_core_mobility.py)
            ct = meta.get("core_track_field")
            if ct is None:
                raise RuntimeError("analysis.core_method is 'field' but core_track.json is missing; "
                                   "run scripts/09_core_mobility.py first")
            wf = int(ct["window_frames"])
            cores_f = np.repeat(np.array(ct["track_xy"], dtype=float), wf, axis=0)
            thr = float("nan")
        else:
            avg_an, csp = window_csp(pan, cell, W)
            thr = csp_threshold if csp_threshold is not None else float(np.percentile(csp, 99.0))
            cores = np.array(meta["cores_xy"], dtype=float)
            track, counts = [], []
            for w in range(len(avg_an)):
                cores, cnt = locate_cores(avg_an[w][:, :2], csp[w], thr, cores, A, r_track=an["r_track"])
                track.append(cores.copy())
                counts.append(cnt)
            cores_f = np.repeat(np.array(track), W, axis=0)
        if len(cores_f) < F:
            cores_f = np.concatenate([cores_f, np.repeat(cores_f[-1:], F - len(cores_f), axis=0)])
        cores_f = cores_f[:F]
        track = cores_f[::W]
        counts = [[0] * track.shape[1]] if an.get("core_method", "csp") == "field" else counts
        edges = list(an["shell_edges"])
        r_all = tr.distance_to_cores(pli[:, :, :2], cores_f, A)
        imgs9 = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ A
        sep_f = np.min(np.linalg.norm((cores_f[:, 1] - cores_f[:, 0])[:, None, :] + imgs9[None], axis=2),
                       axis=1)
        good_frame = sep_f >= float(an.get("min_core_separation", 0.0))

        steps = np.array([[np.linalg.norm(min_image_2d(track[w + 1][k] - track[w][k], A))
                           for k in range(track.shape[1])] for w in range(len(track) - 1)])
        res.update({
            "csp_threshold": thr, "shell_edges": edges,
            "core_track_xy": track.tolist(), "core_track_dt_ps": W * dtp,
            "core_drift_A": [float(np.linalg.norm(min_image_2d(track[-1][k] - track[0][k], A)))
                             for k in range(track.shape[1])],
            "core_path_A": steps.sum(axis=0).tolist() if len(steps) else [0.0] * track.shape[1],
            "flagged_anions_mean": np.mean(counts, axis=0).tolist(),
        })
        imgs = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ A
        sep = float(min(np.linalg.norm(track[-1][1] - track[-1][0] + imgs, axis=1)))
        res["core_separation_final"] = sep
        bins = np.arange(0, 0.5 * sep + 1e-9, an["density_bin"])
        if not light and len(bins) > 2:
            rho0 = pli.shape[1] / abs(np.linalg.det(cell))
            rc, rho = tr.radial_density(r_all, track.shape[1], Lz, bins, rho0)
            res["density_r"], res["density_rel"] = rc.tolist(), rho.tolist()

    # neighbour lists are refreshed every neighbor_stride_ps and reused in between
    ns_frames = max(stride, int(round(an["neighbor_stride_ps"] / dtp)))
    nb_frames = np.arange(0, F, ns_frames)
    nbr_coarse = tr.framework_neighbors(pli[nb_frames], pan[nb_frames], cell, k=int(an["neighbors"]))
    nbr = nbr_coarse[np.minimum(origins // ns_frames, len(nb_frames) - 1)]
    zli, zan = pli[..., 2], pan[..., 2]
    sums, cnts = [], []
    used_frac = []
    for L in lags:
        dz, used = tr.local_frame_dz(zli, zan, nbr, origins, L)
        o = origins[used]
        if not is_bulk:
            # keep only windows in which the two cores stay far enough apart
            # that the radial shells around them do not overlap
            bad = np.concatenate([[0], np.cumsum(~good_frame)])
            keep = (bad[o + L + 1] - bad[o]) == 0
            dz, o = dz[keep], o[keep]
            used_frac.append(float(keep.mean()) if len(keep) else 0.0)
        s, c = tr.shell_block_sums(dz ** 2, r_all[o], o, edges, nb, F)
        sums.append(s)
        cnts.append(c)
    D, err, msd, cnt = tr.block_diffusion(np.array(sums), np.array(cnts), lag_ps, an["min_samples"])
    if used_frac:
        res["min_core_separation"] = float(an.get("min_core_separation", 0.0))
        res["origins_used_fraction"] = used_frac
        res["core_separation_track"] = sep_f[::W].tolist()
    res.update({"lags_ps": lag_ps.tolist(), "n_blocks": nb,
                "D_axial_A2ps": D.tolist(), "D_axial_err": err.tolist(),
                "msd_axial": msd.T.tolist(), "samples": cnt.T.tolist()})
    return res


def relative_error(res):
    """Relative standard error of the quantity that decides convergence of a run."""
    # an error bar from fewer than three blocks is too noisy to stop a run on
    if "D_axial_A2ps" not in res or res.get("n_blocks", 0) < 3:
        return float("inf")
    D, e = res["D_axial_A2ps"][0], res["D_axial_err"][0]
    if not (np.isfinite(D) and np.isfinite(e)) or D <= 0:
        return float("inf")
    return float(e / D)


def bulk_csp_threshold(run_dir, cfg):
    """Core-detection threshold from the perfect-crystal run at the same temperature."""
    run_dir = Path(run_dir)
    if not (run_dir / "meta.json").exists():
        return None
    meta, pos = load_run(run_dir)
    if pos is None:
        return None
    sym = np.array(meta["symbols"])
    an = sym == cfg["system"]["anion"]
    pan = pos[:, an].astype(np.float64)
    W = min(len(pan), max(2, int(round(cfg["analysis"]["window_ps"] / float(meta["frame_dt_ps"])))))
    _, csp = window_csp(pan, np.array(meta["cell"], dtype=float), W)
    return float(np.percentile(csp, cfg["analysis"]["csp_percentile"]))
