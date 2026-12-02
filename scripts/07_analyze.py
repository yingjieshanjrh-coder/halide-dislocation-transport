"""Li transport near the dislocation cores versus the perfect crystal, all temperatures.

See hdt/analysis.py for the estimator. Writes runs/results/T<T>.json,
summary.json and summary.csv.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hdt import transport as tr
from hdt.analysis import analyze, load_run
from hdt.config import load_config, load_json, runs_dir, save_json


def tkey(T):
    return str(int(T)) if float(T).is_integer() else str(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cores", choices=["csp", "field"],
                    help="core positions: centro-symmetry parameter or the Burgers-circuit tracks of "
                         "09_core_mobility.py (default analysis.core_method); 'field' writes to results_field/")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.cores:
        cfg["analysis"]["core_method"] = args.cores
    mdroot = runs_dir(cfg, "md")
    outdir = runs_dir(cfg, "results_field" if cfg["analysis"].get("core_method") == "field" else "results")
    target = cfg["md"]["target_rel_err"]
    lines = []

    def say(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    rows = []
    for T in cfg["md"]["temperatures"]:
        tk = tkey(T)
        rec = {}
        thr = None
        for system in ("bulk", "dislocation"):
            d = mdroot / f"{system}_T{tk}"
            if not (d / "meta.json").exists():
                continue
            meta, pos = load_run(d)
            if pos is None:
                continue
            rec[system] = analyze(meta, pos, cfg, csp_threshold=thr)
            if system == "bulk":
                thr = rec[system].get("csp_threshold")
        if not rec:
            continue
        save_json(rec, outdir / f"T{tk}.json")

        row = {"T": T, "converged": False}
        b, d = rec.get("bulk", {}), rec.get("dislocation", {})
        if "D_axial_A2ps" in b:
            row["D_bulk_axial"], row["D_bulk_axial_err"] = b["D_axial_A2ps"][0], b["D_axial_err"][0]
            row["D_bulk_total"] = b.get("D_total_A2ps", float("nan"))
            row["ps_bulk"] = b["ps"]
        if "D_axial_A2ps" in d:
            for k, (v, e) in enumerate(zip(d["D_axial_A2ps"], d["D_axial_err"])):
                row[f"D_shell{k}"], row[f"D_shell{k}_err"] = v, e
            row["ps_dislocation"] = d["ps"]
            row["core_path_max"] = max(d["core_path_A"])
            row["anion_msd"] = d["anion_msd_half_run"]
        if "D_bulk_axial" in row and "D_shell0" in row:
            r, e = tr.ratio_with_error(row["D_shell0"], row["D_shell0_err"],
                                       row["D_bulk_axial"], row["D_bulk_axial_err"])
            row["ratio_core_bulk"], row["ratio_core_bulk_err"] = r, e
            last = len(d["D_axial_A2ps"]) - 1
            rf, ef = tr.ratio_with_error(row[f"D_shell{last}"], row[f"D_shell{last}_err"],
                                         row["D_bulk_axial"], row["D_bulk_axial_err"])
            row["ratio_far_bulk"], row["ratio_far_bulk_err"] = rf, ef
            # same criterion as the MD stopping rule: relative error of the core D
            d0, e0 = row["D_shell0"], row["D_shell0_err"]
            row["converged"] = bool(np.isfinite(e0) and d0 > 0 and e0 / d0 <= target)
        rows.append(row)

        msg = f"T = {T} K"
        if "D_bulk_axial" in row:
            msg += f" | bulk D_z = {row['D_bulk_axial']:.3e} +/- {row['D_bulk_axial_err']:.1e} A^2/ps"
        if "D_shell0" in row:
            msg += f" | core D_z = {row['D_shell0']:.3e} +/- {row['D_shell0_err']:.1e}"
        if "ratio_core_bulk" in row:
            msg += f" | ratio = {row['ratio_core_bulk']:.2f} +/- {row['ratio_core_bulk_err']:.2f}"
        say(msg)
        if "ratio_far_bulk" in row and np.isfinite(row["ratio_far_bulk_err"]):
            dev = abs(row["ratio_far_bulk"] - 1)
            if dev > 0.3 and dev > 2 * row["ratio_far_bulk_err"]:
                say(f"  warning: far-field D differs from the perfect crystal by a factor "
                      f"{row['ratio_far_bulk']:.2f}; the cross-section is probably too small")
        if d:
            if "core_path_A" in d and max(d["core_path_A"]) > 5.0:
                say(f"  note: core path length up to {max(d['core_path_A']):.1f} A (glide)")
            ab = b.get("anion_msd_half_run", float("nan"))
            if np.isfinite(ab) and ab > 1.5:
                say(f"  warning: anions mobile in the perfect crystal (MSD {ab:.1f} A^2); "
                      "temperature too high for this potential")
            elif np.isfinite(ab) and d["anion_msd_half_run"] > 3 * max(ab, 0.3):
                say(f"  note: anion MSD {d['anion_msd_half_run']:.1f} A^2 with dislocations vs "
                      f"{ab:.1f} A^2 without; framework motion is tied to the dislocations")

    if not rows:
        say("no MD output found")
        return

    # replicas: independent runs at one temperature with the cores started elsewhere;
    # their spread is the honest uncertainty of a single run
    replicas = {}
    for row in rows:
        tk = tkey(row["T"])
        dirs = sorted(mdroot.glob(f"dislocation-*_T{tk}"))
        if not dirs or "D_bulk_axial" not in row:
            continue
        thr = None
        tf = outdir / f"T{tk}.json"
        if tf.exists():
            thr = load_json(tf).get("bulk", {}).get("csp_threshold")
        ratios = []
        if "ratio_core_bulk" in row and np.isfinite(row["ratio_core_bulk"]):
            ratios.append(("main", row["ratio_core_bulk"], row["D_shell0"]))
        else:
            say(f"\nmain run at {tk} K excluded from the replica average (no frames with the cores "
                f"far enough apart)")
        for d in dirs:
            meta, pos = load_run(d)
            if pos is None:
                continue
            res = analyze(meta, pos, cfg, csp_threshold=thr)
            save_json(res, outdir / f"{d.name}.json")
            name = d.name.split("_T")[0].split("-", 1)[1]
            Dc = res.get("D_axial_A2ps", [np.nan])[0]
            if np.isfinite(Dc):
                ratios.append((name, Dc / row["D_bulk_axial"], Dc))
            else:
                used = res.get("origins_used_fraction", [0])[0]
                sep = res.get("core_separation_track", [np.nan])
                say(f"\nreplica {name} at {tk} K excluded: cores closer than "
                    f"{cfg['analysis']['min_core_separation']:g} A for {100 * (1 - used):.0f} % of the run "
                    f"(median separation {np.nanmedian(sep):.1f} A)")
        if len(ratios) >= 2:
            v = np.array([r[1] for r in ratios])
            replicas[tk] = {"runs": [{"name": n, "ratio": r, "D_core": dc} for n, r, dc in ratios],
                            "mean": float(v.mean()), "std": float(v.std(ddof=1)),
                            "sem": float(v.std(ddof=1) / np.sqrt(len(v))), "n": len(v)}
            say(f"\nreplicas at {tk} K: " + ", ".join(f"{n} {r:.2f}" for n, r, _ in ratios))
            say(f"  core/bulk = {v.mean():.2f} +/- {v.std(ddof=1) / np.sqrt(len(v)):.2f} (sem), "
                f"spread {v.std(ddof=1):.2f}, n = {len(v)}")
        elif len(ratios) == 1:
            n, r, _ = ratios[0]
            replicas[tk] = {"runs": [{"name": n, "ratio": r, "D_core": ratios[0][2]}], "n": 1}
            say(f"\nonly one run at {tk} K is usable: {n} core/bulk = {r:.2f}")

    Ts = np.array([r["T"] for r in rows], float)
    keys = sorted({k for r in rows for k in r if k.startswith("D_") and not k.endswith("_err")})
    series = {k: tr.arrhenius(Ts, np.array([r.get(k, np.nan) for r in rows], float)) for k in keys}
    save_json({"rows": rows, "arrhenius": series, "replicas": replicas,
               "units": {"D": "A^2/ps", "Ea": "eV"}},
              outdir / "summary.json")

    cols = ["T"]
    for k in keys:
        cols += [k] + ([k + "_err"] if any(k + "_err" in r for r in rows) else [])
    cols += [c for c in ["ratio_core_bulk", "ratio_core_bulk_err", "ratio_far_bulk", "ratio_far_bulk_err",
                         "ps_dislocation", "ps_bulk", "core_path_max", "anion_msd", "converged"]
             if any(c in r for r in rows)]
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    say("\nActivation energies (eV):")
    for k, v in series.items():
        if np.isfinite(v["Ea"]):
            e = f" +/- {v['Ea_err']:.3f}" if np.isfinite(v["Ea_err"]) else ""
            say(f"  {k:14s} {v['Ea']:.3f}{e}  (n = {v['n']})")
    not_conv = [r["T"] for r in rows if not r.get("converged")]
    if not_conv:
        say(f"\nnot converged to md.target_rel_err: T = {not_conv}")
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
