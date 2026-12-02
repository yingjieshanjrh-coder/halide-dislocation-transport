"""Figures of the manuscript and Supporting Information, from the workflow outputs.

    python scripts/14_figures.py --out paper/figures

Needs runs/paper_data.json (13_paper_data.py) and the MD runs for the
snapshot panels. Writes PDF (vector) and 600 dpi TIFF for each figure.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from matplotlib.lines import Line2D

from hdt.analysis import load_run
from hdt.config import load_config, load_json
from hdt.core_fit import CircuitTracker, _wrap_pbc, line_displacements, reference_fractions

COL = {"Li3InCl6": "#0072B2", "Li3ScCl6": "#D55E00", "Li3ErCl6": "#009E73"}
MRK = {"Li3InCl6": "o", "Li3ScCl6": "s", "Li3ErCl6": "^"}
TEX = {"Li3InCl6": r"Li$_3$InCl$_6$", "Li3ScCl6": r"Li$_3$ScCl$_6$", "Li3ErCl6": r"Li$_3$ErCl$_6$"}
INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e3e3e3"
MM = 1 / 25.4
SINGLE, DOUBLE = 82.5 * MM, 178 * MM          # ACS column widths (3.25 in, 7 in)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "mathtext.default": "regular",
})


def panel(ax, letter):
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="right")


def clean(ax, grid_y=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def save(fig, out, name, tight=True):
    out.mkdir(parents=True, exist_ok=True)
    bb = "tight" if tight else None
    fig.savefig(out / f"{name}.pdf", bbox_inches=bb)
    fig.savefig(out / f"{name}.tiff", bbox_inches=bb, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", bbox_inches=bb, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ snapshot maps

def snapshot(cfg_path, run, t_ps, method):
    cfg = load_config(ROOT / cfg_path)
    R = Path(cfg["paths"]["runs"])
    d = R / "md" / run
    meta, pos = load_run(d)
    tag = run.split("_T")[0].replace("dislocation-", "")
    ddir = R / ("dislocation" if tag == "dislocation" else f"dislocation_{tag}")
    perfect = read(ddir / "perfect.extxyz")
    dj = load_json(ddir / "dislocation.json")
    sym = np.array(meta["symbols"])
    li = sym == cfg["system"]["mobile"]
    an = sym == cfg["system"]["anion"]
    pos = pos.astype(float)
    com = pos[:, ~li].mean(axis=1)
    pos = pos - (com - com[0])[:, None, :]
    cell = np.array(meta["cell"], float)
    A = cell[:2, :2]
    b = float(np.linalg.norm(cell[2])) / dj["repeats"][2]
    f_ref = reference_fractions(perfect, dj["tilt"])[an]
    dt = meta["frame_dt_ps"]
    i0 = int(round(t_ps / dt))
    wf = int(round(1.0 / dt))
    p = pos[i0:i0 + wf].mean(axis=0)
    xy, u = line_displacements(p[an], cell, f_ref)
    tr = CircuitTracker(f_ref, cell, b)
    P, N = tr.defects(u)
    ct = load_json(d / "core_track.json")
    cores = np.array(ct["track_xy"])[min(int(t_ps / ct["dt_ps"]), len(ct["track_xy"]) - 1)]
    if method == "csp":
        res = load_json(R / "results" / (f"T{run.split('_T')[1]}.json" if run.startswith("dislocation_T")
                                         else f"{run}.json"))
        res = res.get("dislocation", res)
        cores = np.array(res["core_track_xy"])[min(int(t_ps / res["core_track_dt_ps"]),
                                                   len(res["core_track_xy"]) - 1)]
    # column positions and phases
    z = np.exp(2j * np.pi * u / b)
    nc = tr.ncol
    ph = np.angle(np.bincount(tr.col, z.real, nc) + 1j * np.bincount(tr.col, z.imag, nc))
    cxy = np.stack([np.bincount(tr.col, xy[:, k], nc) / np.bincount(tr.col, minlength=nc)
                    for k in range(2)], axis=1)
    return {"A": A, "cxy": cxy, "phase": ph, "P": P, "N": N, "cores": cores, "b": b}


def draw_map(ax, s, title):
    A = s["A"]
    f = (s["cxy"] @ np.linalg.inv(A)) % 1.0
    xy = f @ A
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=s["phase"], cmap="twilight", vmin=-np.pi, vmax=np.pi,
                    s=7, linewidths=0, rasterized=True)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) @ A
    ax.plot(corners[:, 0], corners[:, 1], color=MUTED, lw=0.5)

    def wrapin(pts):
        return ((np.asarray(pts).reshape(-1, 2) @ np.linalg.inv(A)) % 1.0) @ A
    if len(s["P"]):
        q = wrapin(s["P"])
        ax.scatter(q[:, 0], q[:, 1], marker="^", s=16, facecolor="black", edgecolor="black", lw=0.6,
                   zorder=4)
    if len(s["N"]):
        q = wrapin(s["N"])
        ax.scatter(q[:, 0], q[:, 1], marker="v", s=16, facecolor="white", edgecolor="black", lw=0.6,
                   zorder=4)
    c = wrapin(s["cores"])
    ax.scatter(c[:, 0], c[:, 1], s=110, facecolor="none", edgecolor="black", lw=0.9, zorder=5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, pad=2)
    return sc


# ------------------------------------------------------------------ figures

def fig1(out, D):
    """Core structure: displacement-phase maps and closure defects."""
    snaps = [
        ("config_Li3ScCl6.yaml", "dislocation_T450", 60.0, "field", "Li3ScCl6"),
        ("config.yaml", "dislocation-r2_T450", 60.0, "csp", "Li3InCl6"),
        ("config_Li3ErCl6.yaml", "dislocation-r2_T450", 60.0, "field", "Li3ErCl6"),
    ]
    fig = plt.figure(figsize=(DOUBLE, 0.62 * DOUBLE))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.45)
    for k, (c, run, t, m, f) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, k])
        s = snapshot(c, run, t, m)
        sc = draw_map(ax, s, f"{TEX[f]}, 450 K, t = {t:.0f} ps")
        panel(ax, "abc"[k])
    cax = fig.add_axes([0.915, 0.60, 0.008, 0.22])
    cb = fig.colorbar(sc, cax=cax, ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels(["−b/2", "0", "b/2"])
    cb.set_label("u$_z$ (mod b)", labelpad=1)
    cb.outline.set_linewidth(0.4)
    handles = [Line2D([], [], marker="^", ls="", mfc="black", mec="black", mew=0.6, ms=5, label="closure +b"),
               Line2D([], [], marker="v", ls="", mfc="white", mec="black", mew=0.6, ms=5, label="closure −b"),
               Line2D([], [], marker="o", ls="", mfc="none", mec="black", ms=8, label="tracked core")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))

    # d: closure-defect pairs per snapshot, all runs
    ax = fig.add_subplot(gs[1, 0])
    labels, x = [], 0
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6", "Li3InCl6 (SevenNet-0)"):
        f = name.split()[0]
        mob = [r for r in D["systems"][name]["mobility"] if abs(r["T"] - 450) < 1]
        v = [r["disorder_pairs"] for r in mob]
        open_ = "SevenNet" in name
        ax.scatter(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, marker=MRK[f], s=16,
                   facecolor="white" if open_ else COL[f], edgecolor=COL[f], lw=0.8, zorder=3)
        ax.hlines(np.mean(v), x - 0.28, x + 0.28, color=INK, lw=0.8)
        labels.append(TEX[f] + ("\n(SevenNet-0)" if open_ else ""))
        x += 1
    ax.scatter([x], [0], marker="D", s=12, color=MUTED, zorder=3)
    labels.append("perfect\ncrystal")
    labels = [l.replace(r"Li$_3$", "").replace(r"Cl$_6$", "").replace("(SevenNet-0)", "(7net)")
              for l in labels]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Li$_3$MCl$_6$, M =", fontsize=6.5, labelpad=1)
    ax.set_ylabel("local closure-defect pairs\nper snapshot")
    ax.set_ylim(-0.5, 12)
    clean(ax)
    panel(ax, "d")

    # e: radial areal density of closure defects
    ax = fig.add_subplot(gs[1, 1])
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6", "Li3InCl6 (SevenNet-0)"):
        f = name.split()[0]
        env = [e for e in D["systems"][name]["environment"] if e.get("windows_used", 0) >= 20]
        if not env:
            continue
        w = np.array([e["windows_used"] for e in env], float)
        r = np.array(env[0]["r_A"])
        y = np.average([e["defect_areal_density_per_nm2"] for e in env], axis=0, weights=w)
        sl = slice(1, 16)
        open_ = "SevenNet" in name
        ax.plot(r[sl], y[sl], color=COL[f], lw=1.2, ls="--" if open_ else "-",
                marker=MRK[f], ms=2.6, mfc="white" if open_ else COL[f], mec=COL[f], mew=0.6,
                label=f.replace("Li3", "").replace("Cl6", "") + (" (7net)" if open_ else ""))
    ax.set_xlabel("distance from nearest core (Å)")
    ax.set_ylabel("closure defects (nm$^{-2}$)")
    ax.set_xlim(0, 16)
    ax.set_ylim(bottom=0)
    ax.set_ylim(0, 3.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.02), handlelength=2.2)
    clean(ax)
    panel(ax, "e")

    # f: anion local-frame axial MSD, core vs far
    ax = fig.add_subplot(gs[1, 2])
    x = 0
    ticks, tl = [], []
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6", "Li3InCl6 (SevenNet-0)"):
        f = name.split()[0]
        gc = D["systems"][name]["glide_check"]
        if name == "Li3ErCl6":                         # main run has only 8 windows with separated cores
            gc = [g for g in gc if g["run"] != "dislocation_T450"]
        core = [g["anion"]["core"] for g in gc]
        far = [g["anion"]["far"] for g in gc]
        open_ = "SevenNet" in name
        for k, (v, xx) in enumerate(((far, x - 0.18), (core, x + 0.18))):
            ax.bar(xx, np.mean(v), width=0.32, color=(COL[f] if k else "white"), edgecolor=COL[f],
                   lw=0.8, hatch=("////" if open_ and k else None))
            ax.scatter(np.full(len(v), xx), v, s=5, color=INK, zorder=3)
        ticks.append(x)
        tl.append(f.replace("Li3", "").replace("Cl6", "") + ("\n(7net)" if open_ else ""))
        x += 1
    ax.set_xticks(ticks)
    ax.set_xticklabels(tl, fontsize=6.5)
    ax.set_xlabel("Li$_3$MCl$_6$, M =", fontsize=6.5, labelpad=1)
    ax.set_ylabel("anion local axial MSD\nat 10 ps (Å$^2$)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.6, label="> 10 Å from core"),
                       plt.Rectangle((0, 0), 1, 1, fc=MUTED, ec=MUTED, label="< 4 Å from core")],
              loc="upper right")
    ax.set_ylim(0, 1.0)
    clean(ax)
    panel(ax, "f")
    save(fig, out, "Figure1")


ENTRIES = [("Li3ScCl6", "field", "Sc"), ("Li3ScCl6", "csp", "Sc\n(CSP)"), ("Li3InCl6", "csp", "In"),
           ("Li3InCl6 (SevenNet-0)", "field", "In\n(7net)"), ("Li3ErCl6", "field", "Er")]


def usable(t):
    return [r for r in t["runs"] if r.get("ratio") is not None]


def ratio_panel(ax, D, key, err_key, mean_key, sem_key, ylabel):
    for x, (name, method, lab) in enumerate(ENTRIES):
        f = name.split()[0]
        t = D["systems"][name][f"transport_{method}"]
        runs = usable(t)
        v = np.array([r[key] for r in runs])
        open_ = method == "csp" and f != "Li3InCl6" or "SevenNet" in name
        xs = np.full(len(v), x) + (np.linspace(-0.1, 0.1, len(v)) if len(v) > 1 else 0)
        ax.scatter(xs, v, marker=MRK[f], s=16, facecolor="white" if open_ else COL[f], edgecolor=COL[f],
                   lw=0.8, zorder=3)
        if t[sem_key] is not None:
            ax.errorbar(x + 0.28, t[mean_key], yerr=t[sem_key], color=INK, marker="_", ms=6,
                        elinewidth=0.8, capsize=1.5)
        else:                                          # single run: its own statistical error
            ax.errorbar(x + 0.28, runs[0][key], yerr=runs[0][err_key], color=INK, marker="_", ms=6,
                        elinewidth=0.8, capsize=1.5)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xticks(range(len(ENTRIES)))
    ax.set_xticklabels([e[2] for e in ENTRIES], fontsize=6.5)
    ax.set_ylabel(ylabel)
    clean(ax)


def fig2(out, D):
    """Li around the cores: density, shell diffusivity, core/bulk and core/far-field ratios."""
    fig, axs = plt.subplots(2, 2, figsize=(DOUBLE * 0.82, 0.62 * DOUBLE),
                            gridspec_kw={"wspace": 0.33, "hspace": 0.45})
    ax = axs[0, 0]
    for name in ("Li3ScCl6", "Li3InCl6", "Li3ErCl6"):
        env = [e for e in D["systems"][name]["environment"] if e.get("windows_used", 0) >= 20]
        w = np.array([e["windows_used"] for e in env], float)
        r = np.array(env[0]["r_A"])
        y = np.average([e["li_density_rel"] for e in env], axis=0, weights=w)
        rb = 0.5 * (r[0::2] + r[1::2])
        yb = 0.5 * (y[0::2] + y[1::2])
        ax.plot(rb[:8], yb[:8], color=COL[name], marker=MRK[name], ms=3.2, lw=1.2, label=TEX[name])
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("distance from nearest core (Å)")
    ax.set_ylabel("Li density / far-field value")
    ax.set_ylim(0.5, 1.25)
    ax.legend(loc="lower right")
    clean(ax)
    panel(ax, "a")

    ax = axs[0, 1]
    xs = np.arange(4)
    for k, name in enumerate(("Li3ScCl6", "Li3InCl6", "Li3ErCl6")):
        t = D["systems"][name][f"transport_{D['systems'][name]['core_method_for_transport']}"]
        P = np.array([np.array(r["D_shells"]) / t["D_bulk"] for r in usable(t)])
        m = P.mean(axis=0)
        if len(P) > 1:
            e = P.std(axis=0, ddof=1) / np.sqrt(len(P))
        else:
            r0 = usable(t)[0]
            e = np.array(r0["D_shells_err"]) / t["D_bulk"]
        ax.errorbar(xs + (k - 1) * 0.18, m, yerr=e, color=COL[name], marker=MRK[name], ms=3.5, lw=0.8,
                    elinewidth=0.8, capsize=1.5, label=f"{TEX[name]} (n = {len(P)})")
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0–4", "4–7", "7–10", "> 10"])
    ax.set_xlabel("shell around the core (Å)")
    ax.set_ylabel(r"$D_{\parallel}^{\rm shell}$ / $D_{\parallel}^{\rm bulk}$")
    ax.set_ylim(0.3, 1.75)
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.4)
    clean(ax)
    panel(ax, "b")

    ratio_panel(axs[1, 0], D, "ratio", "ratio_err", "mean", "sem",
                r"$D_{\parallel}^{\rm core}$ / $D_{\parallel}^{\rm bulk}$")
    axs[1, 0].set_ylim(0, 2.0)
    axs[1, 0].set_xlabel("Li$_3$MCl$_6$, M =", fontsize=6.5, labelpad=1)
    panel(axs[1, 0], "c")
    ratio_panel(axs[1, 1], D, "core_far", "core_far_err", "core_far_mean", "core_far_sem",
                r"$D_{\parallel}^{\rm core}$ / $D_{\parallel}^{\rm >10\,Å}$ (same cell)")
    axs[1, 1].set_ylim(0, 1.8)
    axs[1, 1].set_xlabel("Li$_3$MCl$_6$, M =", fontsize=6.5, labelpad=1)
    panel(axs[1, 1], "d")
    save(fig, out, "Figure2")


def fig3(out, D):
    """Li3InCl6 temperature series."""
    s = load_json(ROOT / "runs" / "results" / "summary.json")
    rows = s["rows"]
    T = np.array([r["T"] for r in rows], float)
    fig, axs = plt.subplots(1, 2, figsize=(SINGLE * 2, 0.36 * DOUBLE), gridspec_kw={"wspace": 0.35})
    ax = axs[0]
    for key, lab, mk, face in (("D_bulk_axial", "bulk", "o", COL["Li3InCl6"]),
                                ("D_shell0", "core (r < 4 Å)", "s", "white")):
        y = np.array([r[key] for r in rows])
        e = np.array([r[key + "_err"] for r in rows])
        ax.errorbar(1000 / T, y, yerr=e, fmt=mk, ms=3.8, mfc=face, mec=COL["Li3InCl6"],
                    color=COL["Li3InCl6"], elinewidth=0.8, capsize=1.5, label=lab)
        a = s["arrhenius"][key]
        xx = np.linspace(1000 / 560, 1000 / 390, 50)
        ax.plot(xx, a["D0"] * np.exp(-a["Ea"] / (8.617333e-5 * 1000 / xx)), color=COL["Li3InCl6"],
                lw=0.8, ls="-" if key == "D_bulk_axial" else "--")
    ax.set_yscale("log")
    ax.set_xlabel("1000 / T (K$^{-1}$)")
    ax.set_ylabel(r"$D_{\parallel}$ (Å$^2$ ps$^{-1}$)")
    a0, a1 = s["arrhenius"]["D_bulk_axial"], s["arrhenius"]["D_shell0"]
    ax.text(0.04, 0.06, f"E$_a$ bulk = {a0['Ea']:.2f} ± {a0['Ea_err']:.2f} eV\n"
                        f"E$_a$ core = {a1['Ea']:.2f} ± {a1['Ea_err']:.2f} eV",
            transform=ax.transAxes, fontsize=6.5)
    ax.legend(loc="upper right")
    clean(ax)
    panel(ax, "a")
    ax = axs[1]
    y = np.array([r["ratio_core_bulk"] for r in rows])
    e = np.array([r["ratio_core_bulk_err"] for r in rows])
    ax.errorbar(T, y, yerr=e, fmt="o", ms=3.8, color=COL["Li3InCl6"], elinewidth=0.8, capsize=1.5,
                label="main runs")
    reps = [r for r in s["replicas"]["450"]["runs"] if r["name"] != "main" and np.isfinite(r["ratio"])]
    ax.scatter([452] * len(reps), [r["ratio"] for r in reps], marker="o", s=14, facecolor="white",
               edgecolor=COL["Li3InCl6"], lw=0.8, zorder=3, label="replicas at 450 K")
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("T (K)")
    ax.set_ylabel(r"$D_{\parallel}^{\rm core}$ / $D_{\parallel}^{\rm bulk}$")
    ax.set_ylim(0, 2.0)
    ax.legend(loc="upper right")
    clean(ax)
    panel(ax, "b")
    save(fig, out, "Figure3")


def gsfe_cut(R, plane_tag, m):
    z = np.load(ROOT / R / "gsfe" / f"gamma_{plane_tag}.npz")
    g = z["gamma"]
    n = g.shape[0]
    i = np.arange(n + 1)
    vals = np.array([g[(k * m[0]) % n, (k * m[1]) % n] for k in i])
    return i / n, vals


def fig4(out, D):
    """Glide: static Peierls profile of Li3ScCl6, core trajectories and glide-event rates at 450 K."""
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 0.33 * DOUBLE), gridspec_kw={"wspace": 0.4})
    ax = axs[0]
    p = D["systems"]["Li3ScCl6"]["peierls"]
    x = np.array(p["profile_x_A"])
    y = np.array(p["profile_meV_per_A"])
    ax.plot(x / p["glide_period"], y, color=COL["Li3ScCl6"], marker=MRK["Li3ScCl6"], ms=3.5, lw=1.1)
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("core position / Peierls period")
    ax.set_ylabel("energy (meV Å$^{-1}$ per dislocation)")
    ax.set_title(TEX["Li3ScCl6"] + ", 0 K", pad=2)
    clean(ax)
    panel(ax, "a")

    ax = axs[1]
    for f in ("Li3ErCl6", "Li3ScCl6"):
        for m in D["systems"][f]["mobility"]:
            if abs(m["T"] - 450) > 1:
                continue
            ct = load_json(ROOT / D["systems"][f]["runs_folder"] / "md" / m["run"] / "core_track.json")
            tr = np.array(ct["track_xy"])
            t = np.arange(len(tr)) * ct["dt_ps"]
            xg = (tr - tr[0]) @ np.array(m["glide_direction"])
            for k in range(2):
                ax.plot(t, xg[:, k], color=COL[f], lw=0.6, alpha=0.8)
    for f in ("Li3ScCl6", "Li3ErCl6"):
        ax.plot([], [], color=COL[f], lw=1.0, label=TEX[f])
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("t (ps)")
    ax.set_ylabel("core displacement along glide (Å)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    clean(ax)
    panel(ax, "b")

    ax = axs[2]
    for x, f in enumerate(("Li3ScCl6", "Li3ErCl6")):
        runs = [m for m in D["systems"][f]["mobility"] if abs(m["T"] - 450) < 1 and m["hops_per_100ps"]]
        v3 = np.array([np.mean(m["hops_per_100ps"]["3A"]) for m in runs])
        v2 = np.array([np.mean(m["hops_per_100ps"]["2A"]) for m in runs])
        v4 = np.array([np.mean(m["hops_per_100ps"]["4A"]) for m in runs])
        ax.bar(x, v3.mean(), width=0.55, color=COL[f])
        ax.scatter(np.full(len(v3), x) + np.linspace(-0.12, 0.12, len(v3)), v3, s=8, color=INK, zorder=3)
        ax.vlines(x + 0.36, v4.mean(), v2.mean(), color=MUTED, lw=1.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([TEX["Li3ScCl6"], TEX["Li3ErCl6"]])
    ax.set_ylabel("glide events per 100 ps")
    clean(ax)
    panel(ax, "c")
    save(fig, out, "Figure4")


def figS_gsfe(out, D):
    fig, ax = plt.subplots(figsize=(SINGLE, 0.75 * SINGLE))
    cuts = [("runs_Li3ScCl6", "001", (1, 0), "Li3ScCl6", "(001), b = a", "-"),
            ("runs", "001", (1, 1), "Li3InCl6", "(001), b = a + b", "-"),
            ("runs", "001", (1, 0), "Li3InCl6", "(001), b = a", ":"),
            ("runs_Li3ErCl6", "100", (1, 0), "Li3ErCl6", "(100), b = c", "-")]
    for R, tag, m, f, lab, ls in cuts:
        x, y = gsfe_cut(R, tag, m)
        ax.plot(x, y, color=COL[f], marker=MRK[f], ms=3, lw=1.1, ls=ls, label=f"{TEX[f]} {lab}")
    ax.set_xlabel("slip vector / b")
    ax.set_ylabel(r"$\gamma$ (J m$^{-2}$)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper center", fontsize=5.6, ncol=2, bbox_to_anchor=(0.5, 1.02))
    clean(ax)
    save(fig, out, "FigureS3")


def toc(out, D):
    """Graphical abstract: fixed 8.0 cm x 4.0 cm canvas (ACS limit 8.25 cm x 4.45 cm)."""
    fig = plt.figure(figsize=(8.0 / 2.54, 4.0 / 2.54))
    ax1 = fig.add_axes([0.01, 0.04, 0.42, 0.86])
    s = snapshot("config.yaml", "dislocation-r2_T450", 60.0, "csp")
    draw_map(ax1, s, "")
    ax1.set_title(TEX["Li3InCl6"] + " core", fontsize=6.5, pad=1)
    ax2 = fig.add_axes([0.6, 0.2, 0.37, 0.68])
    for x, (name, key, lab) in enumerate((("Li3ScCl6", "field", "Sc"), ("Li3InCl6", "csp", "In"),
                                          ("Li3ErCl6", "field", "Er"))):
        t = D["systems"][name][f"transport_{key}"]
        runs = usable(t)
        m = t["core_far_mean"]
        e = t["core_far_sem"] if t["core_far_sem"] is not None else runs[0]["core_far_err"]
        ax2.bar(x, m, color=COL[name], width=0.6)
        ax2.errorbar(x, m, yerr=e, color=INK, elinewidth=0.7, capsize=1.5)
    ax2.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["Sc", "In", "Er"], fontsize=6.5)
    ax2.set_ylabel(r"Li $D$: core / surroundings", fontsize=6.5)
    ax2.tick_params(labelsize=6)
    clean(ax2)
    save(fig, out, "TOC", tight=False)


def figS_peierls(out, D):
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.8, 0.3 * DOUBLE), gridspec_kw={"wspace": 0.35})
    for ax, name in zip(axs, ("Li3InCl6", "Li3ErCl6")):
        p = D["systems"][name]["peierls"]
        x = np.array(p["profile_x_A"]) / p["glide_period"]
        ax.plot(x, p["profile_meV_per_A"], color=COL[name], marker=MRK[name], ms=3.2, lw=1.0)
        ax.axhline(0, color=MUTED, lw=0.6, ls=":")
        ax.set_title(f"{TEX[name]}: {p['band_status']}", pad=2, fontsize=6.5)
        ax.set_xlabel("reaction coordinate / period")
        ax.set_ylabel("energy (meV Å$^{-1}$)")
        clean(ax)
    panel(axs[0], "a")
    panel(axs[1], "b")
    save(fig, out, "FigureS1")


def figS_tracks(out, D):
    """Core separation vs time for all 450 K runs (cores used for the transport analysis)."""
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 0.3 * DOUBLE), sharey=True, gridspec_kw={"wspace": 0.12})
    colors = {"main": INK, "r1": "#0072B2", "r2": "#D55E00", "r3": "#009E73"}
    for ax, f in zip(axs, ("Li3ScCl6", "Li3InCl6", "Li3ErCl6")):
        R = D["systems"][f]["runs_folder"]
        csp = D["systems"][f]["core_method_for_transport"] == "csp"
        for d in sorted((ROOT / R / "md").glob("dislocation*_T450")):
            A = np.array(load_json(d / "meta.json")["cell"])[:2, :2]
            if csp:
                rf = ROOT / R / "results" / ("T450.json" if d.name.startswith("dislocation_T") else f"{d.name}.json")
                r = load_json(rf)
                r = r.get("dislocation", r)
                tr, dt = np.array(r["core_track_xy"]), r["core_track_dt_ps"]
            else:
                ct = load_json(d / "core_track.json")
                tr, dt = np.array(ct["track_xy"]), ct["dt_ps"]
            sep = np.linalg.norm(_wrap_pbc(tr[:, 1] - tr[:, 0], A), axis=1)
            lab = d.name.split("_T")[0].replace("dislocation-", "").replace("dislocation", "main")
            ax.plot(np.arange(len(tr)) * dt, sep, lw=0.8, color=colors[lab], label=lab)
        ax.axhline(20, color=MUTED, lw=0.6, ls=":")
        ax.set_title(TEX[f] + (" (CSP cores)" if csp else ""), pad=2)
        ax.set_xlabel("t (ps)")
        clean(ax)
    axs[0].set_ylabel("core separation (Å)")
    axs[0].set_ylim(0, 36)
    h = [Line2D([], [], color=c, lw=1.0, label=k) for k, c in colors.items()]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    for k, ax in enumerate(axs):
        panel(ax, "abc"[k])
    save(fig, out, "FigureS2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    args = ap.parse_args()
    out = ROOT / args.out
    D = load_json(ROOT / "runs" / "paper_data.json")
    fig1(out, D)
    fig2(out, D)
    fig3(out, D)
    fig4(out, D)
    toc(out, D)
    figS_peierls(out, D)
    figS_tracks(out, D)
    figS_gsfe(out, D)
    print("figures written to", out)


if __name__ == "__main__":
    main()
