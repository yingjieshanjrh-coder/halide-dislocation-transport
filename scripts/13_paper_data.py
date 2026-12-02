"""Collect every number quoted in the manuscript into one file.

    python scripts/13_paper_data.py

Reads the outputs of the workflow (results, results_field, core_mobility,
core_environment, glide_check, peierls, gsfe, bulk, thermal expansion, core
tracks) and writes
runs/paper_data.json, so that each value in the text and figures can be
traced to one place.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from hdt.config import load_json, save_json

SYSTEMS = {
    "Li3InCl6": {"runs": "runs", "core_method": "csp"},
    "Li3ScCl6": {"runs": "runs_Li3ScCl6", "core_method": "field"},
    "Li3ErCl6": {"runs": "runs_Li3ErCl6", "core_method": "field"},
    "Li3InCl6 (SevenNet-0)": {"runs": "runs_crosscheck", "core_method": "field"},
}


def opt(path):
    p = ROOT / path
    return load_json(p) if p.exists() else None


def mean_sem(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None, None, 0
    if len(v) == 1:
        return float(v[0]), None, 1
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))), len(v)


def transport(R, sub):
    """Shell diffusivities at 450 K for every usable dislocation run, relative to the
    perfect-crystal bulk and to the outermost shell (> 10 A) of the same run."""
    s = opt(f"{R}/{sub}/summary.json")
    if s is None:
        return None
    row = next((r for r in s["rows"] if abs(r["T"] - 450) < 1), None)
    if row is None:
        return None
    Db, eb = row["D_bulk_axial"], row["D_bulk_axial_err"]
    runs = []
    for f in sorted((ROOT / R / sub).glob("*T450.json")):
        r = load_json(f)
        r = r.get("dislocation", r)
        D = np.array(r["D_axial_A2ps"], float)
        e = np.array(r["D_axial_err"], float)
        name = "main" if f.name.startswith("T450") else f.name.split("_T")[0].split("-", 1)[1]
        if not np.all(np.isfinite(D)):
            runs.append({"run": name, "ratio": None, "excluded": "cores closer than the minimum separation"})
            continue
        runs.append({"run": name, "D_shells": D.tolist(), "D_shells_err": e.tolist(),
                     "ratio": float(D[0] / Db), "ratio_err": float(D[0] / Db * np.hypot(e[0] / D[0], eb / Db)),
                     "far_bulk": float(D[-1] / Db),
                     "core_far": float(D[0] / D[-1]), "core_far_err": float(D[0] / D[-1] * np.hypot(e[0] / D[0], e[-1] / D[-1]))})
    m, se, n = mean_sem([r["ratio"] for r in runs])
    cf, cfe, _ = mean_sem([r.get("core_far") for r in runs])
    fb, fbe, _ = mean_sem([r.get("far_bulk") for r in runs])
    return {"D_bulk": Db, "D_bulk_err": eb, "runs": runs, "mean": m, "sem": se, "n_usable": n,
            "core_far_mean": cf, "core_far_sem": cfe, "far_bulk_mean": fb, "far_bulk_sem": fbe}


def temperature_series(R, sub):
    """Per-temperature diffusivities and ratios of the main runs, and the Arrhenius fits."""
    s = opt(f"{R}/{sub}/summary.json")
    if s is None:
        return None
    keys = ("T", "D_bulk_axial", "D_bulk_axial_err", "D_shell0", "ratio_core_bulk", "ratio_core_bulk_err",
            "ratio_far_bulk", "ratio_far_bulk_err")
    rows = [{k: r.get(k) for k in keys} for r in s["rows"]]
    return {"rows": rows, "arrhenius": s.get("arrhenius")}


def min_image_dist(d, A):
    f = np.asarray(d, float) @ np.linalg.inv(A)
    f -= np.round(f)
    return np.linalg.norm(f @ A, axis=-1)


def separations(R, sub, run, track_kind, min_sep=20.0, bound=10.0):
    """Distance between the two cores along a run: start, fraction of time below ``min_sep``
    (the cut used in the transport analysis) and first time below ``bound``."""
    meta = opt(f"{R}/md/{run}/meta.json")
    if meta is None:
        return None
    A = np.array(meta["cell"], float)[:2, :2]
    if track_kind == "csp":
        name = f"T{run.split('_T')[1]}.json" if run.startswith("dislocation_T") else f"{run}.json"
        r = opt(f"{R}/{sub}/{name}")
        if r is None:
            return None
        r = r.get("dislocation", r)
        tr, dt = r.get("core_track_xy"), r.get("core_track_dt_ps")
    else:
        ct = opt(f"{R}/md/{run}/core_track.json")
        if ct is None:
            return None
        tr, dt = ct["track_xy"], ct["dt_ps"]
    if tr is None:
        return None
    tr = np.array(tr, float)
    sep = min_image_dist(tr[:, 1] - tr[:, 0], A)
    below = np.nonzero(sep < bound)[0]
    return {"run": run, "track": track_kind, "dt_ps": dt, "start_A": float(sep[0]),
            "min_A": float(sep.min()), "max_A": float(sep.max()), "mean_A": float(sep.mean()),
            f"fraction_below_{min_sep:g}A": float(np.mean(sep < min_sep)),
            f"first_below_{bound:g}A_ps": float(below[0] * dt) if len(below) else None}


def hops(x, thr):
    """Number of glide events: the core moves more than thr from the position where it last settled."""
    n, anchor = 0, x[0]
    for v in x[1:]:
        if abs(v - anchor) > thr:
            n += 1
            anchor = v
    return n


def hop_stats(R, run, gdir, thresholds=(2.0, 3.0, 4.0)):
    ct = opt(f"{R}/md/{run}/core_track.json")
    if ct is None:
        return None
    tr = np.array(ct["track_xy"])
    x = (tr - tr[0]) @ np.asarray(gdir)                 # (W, 2)
    dur = len(tr) * ct["dt_ps"]
    return {f"{t:g}A": [100.0 * hops(x[:, k], t) / dur for k in range(x.shape[1])] for t in thresholds}


def main():
    out = {"systems": {}}
    mob = opt("runs/core_mobility.json") or []
    envr = opt("runs/core_environment.json") or []
    glide = opt("runs/glide_check.json") or []
    for name, spec in SYSTEMS.items():
        R = spec["runs"]
        formula = name.split()[0]
        calc = "sevennet" if "SevenNet" in name else "mace"
        d = {"runs_folder": R, "core_method_for_transport": spec["core_method"]}
        inp = opt(f"{R}/structures/bulk_input.json")
        if inp:
            d["structure"] = {k: inp.get(k) for k in ("material_id", "spacegroup", "e_above_hull", "natoms")}
        b = opt(f"{R}/bulk/bulk.json")
        if b:
            m = b["moduli_GPa"]
            d["elastic"] = {"K_H": m["K_H"], "G_H": m["G_H"], "pugh": m["K_H"] / m["G_H"],
                            "volume_change_pct": b.get("volume_change_pct")}
        te = opt(f"{R}/thermal_expansion.json")
        if te and "450" in te:
            d["lattice_scale_450K"] = te["450"]["scale"]
        if te:
            d["lattice_scale"] = {k: v["scale"] for k, v in te.items() if isinstance(v, dict) and "scale" in v}
        dj = opt(f"{R}/dislocation/dislocation.json")
        meta = opt(f"{R}/md/dislocation_T450/meta.json")
        if dj:
            d["dislocation"] = {"b_idx": dj["b_idx"], "b_length": dj["b_length"], "natoms": dj["natoms"],
                                "repeats": dj.get("repeats")}
            if meta:
                A = np.array(meta["cell"])[:2, :2]
                d["dislocation"]["cross_section_A2_450K"] = float(abs(np.linalg.det(A)))
                d["dislocation"]["density_m2"] = float(2 / (abs(np.linalg.det(A)) * 1e-20))
                d["dislocation"]["line_length_A_450K"] = float(np.linalg.norm(np.array(meta["cell"])[2]))
        p = opt(f"{R}/peierls/peierls.json")
        if p:
            d["peierls"] = {k: p.get(k) for k in (
                "plane", "b_idx", "b_length", "glide_period", "barrier_meV_per_A", "peierls_stress_GPa",
                "peierls_stress_sine_GPa", "neb_converged", "band_status", "scan_spread_meV_per_A",
                "reseeds_meV_per_A", "images", "natoms")}
            d["peierls"]["lowest_image_meV_per_A"] = 1000 * min(p["e_eV_per_A"])
            d["peierls"]["profile_x_A"] = p["x"]
            d["peierls"]["profile_meV_per_A"] = [1000 * e for e in p["e_eV_per_A"]]
        g = opt(f"{R}/gsfe/gsfe_summary.json")
        if g:
            d["gsfe"] = [{"plane": q["hkl"], "paths": [{"b_idx": t["b_idx"], "b_length": t["b_length"],
                                                        "gamma_us": t["gamma_us"]} for t in q["paths"]]}
                         for q in g["planes"]]
        d["transport_csp"] = transport(R, "results")
        d["transport_field"] = transport(R, "results_field")
        d["temperature_series_csp"] = temperature_series(R, "results")
        d["temperature_series_field"] = temperature_series(R, "results_field")
        d["core_separation"] = []
        for r in mob:
            if r["formula"] == formula and r.get("calculator") == calc and abs(r["T"] - 450) < 1:
                for kind, sub in (("circuit", None), ("csp", "results")):
                    sp = separations(R, sub, r["run"], kind)
                    if sp:
                        d["core_separation"].append(sp)
        d["mobility"] = [{"run": r["run"], "T": r["T"], "D_glide": r["g"]["D_A2_per_ps"],
                          "D_glide_err": r["g"]["D_err"], "D_normal": r["n"]["D_A2_per_ps"],
                          "D_normal_err": r["n"]["D_err"], "net_glide_A": r["g"]["net_A"],
                          "disorder_pairs": r["disorder_pairs_mean"],
                          "cores_found": r["cores_found_fraction"], "period": r["glide_period"],
                          "min_separation": r["separation_min_A"],
                          "glide_direction": r.get("glide_direction"),
                          "hops_per_100ps": hop_stats(R, r["run"], r["glide_direction"])
                          if r.get("glide_direction") else None}
                         for r in mob if r["formula"] == formula and r.get("calculator") == calc]
        d["environment"] = [r for r in envr if r["formula"] == formula and r.get("calculator") == calc]
        d["glide_check"] = [r for r in glide if r["formula"] == formula and r.get("calculator") == calc]
        out["systems"][name] = d

    # macroscopic estimate: dislocation lines parallel to the field (upper bound) and random (1/3)
    est = []
    for name in ("Li3InCl6", "Li3ScCl6", "Li3ErCl6"):
        s = out["systems"][name]
        tr = s["transport_field"] if s["core_method_for_transport"] == "field" else s["transport_csp"]
        ratio = tr["mean"] if tr else None
        envs = [e for e in s["environment"] if e.get("windows_used", 0) >= 20]
        if ratio is None or not envs:
            continue
        w = np.array([e["windows_used"] for e in envs], float)
        li = np.average([np.mean(e["li_density_rel"][:4]) for e in envs], weights=w)
        far = tr["far_bulk_mean"]
        for rho in (1e14, 1e15, 1e16):
            f = rho * np.pi * (4e-10) ** 2
            # extended field: the whole region within half the core spacing of the simulation cell
            # (r < 15 A) carries the far-shell enhancement
            f15 = min(1.0, rho * np.pi * (15e-10) ** 2)
            est.append({"system": name, "rho_m2": rho, "area_fraction_core": f, "Li_density_core_rel": float(li),
                        "D_ratio_core": ratio, "conductance_ratio_core": float(li * ratio),
                        "delta_sigma_core_parallel_pct": float(100 * f * (li * ratio - 1)),
                        "area_fraction_15A": f15, "far_bulk": far,
                        "delta_sigma_extended_parallel_pct": float(100 * (f * (li * ratio - 1) + (f15 - f) * (far - 1)))})
    out["macroscopic_estimate"] = {"core_radius_A": 4.0, "extended_radius_A": 15.0, "rows": est}
    save_json(out, ROOT / "runs" / "paper_data.json")
    for name, s in out["systems"].items():
        for key in ("transport_csp", "transport_field"):
            t = s.get(key)
            if t:
                f2 = lambda v: "-" if v is None else f"{v:.2f}"
                print(f"{name:24s} {key:16s} core/bulk {[f2(r['ratio']) for r in t['runs']]} "
                      f"mean {f2(t['mean'])} sem {f2(t['sem'])} | core/far mean {f2(t['core_far_mean'])} "
                      f"sem {f2(t['core_far_sem'])} | far/bulk {f2(t['far_bulk_mean'])} n {t['n_usable']}")
    for r in est:
        print(f"{r['system']:9s} rho {r['rho_m2']:.0e}: n*D core/bulk {r['conductance_ratio_core']:.2f}, "
              f"d sigma core {r['delta_sigma_core_parallel_pct']:+.4f} %, with extended field "
              f"{r['delta_sigma_extended_parallel_pct']:+.3f} %")
    for name, s in out["systems"].items():
        for m in s["mobility"]:
            if m["hops_per_100ps"] and abs(m["T"] - 450) < 1:
                print(f"{name:24s} {m['run']:22s} glide events per 100 ps (2/3/4 A): "
                      + " | ".join(f"{np.mean(v):.1f}" for v in m["hops_per_100ps"].values()))
    for name, s in out["systems"].items():
        for sp in s["core_separation"]:
            print(f"{name:24s} {sp['run']:22s} {sp['track']:7s} separation start {sp['start_A']:.1f} "
                  f"min {sp['min_A']:.1f} max {sp['max_A']:.1f} A, below 20 A {100 * sp['fraction_below_20A']:.0f} %, "
                  f"first below 10 A at {sp['first_below_10A_ps']} ps")
        ts = s.get("temperature_series_csp")
        if ts and ts.get("arrhenius"):
            for k, v in ts["arrhenius"].items():
                print(f"{name:24s} Arrhenius {k:16s} Ea {v.get('Ea')} +/- {v.get('Ea_err')} eV")
    for name, s in out["systems"].items():
        if "dislocation" in s and "density_m2" in s["dislocation"]:
            print(f"{name:24s} dislocation density in the cell {s['dislocation']['density_m2']:.2e} m^-2")


if __name__ == "__main__":
    main()
