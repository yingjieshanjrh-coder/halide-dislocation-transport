"""Figures: Arrhenius plot, core/bulk ratio, Li density profiles, GSFE surfaces."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hdt.config import load_config, load_json, runs_dir

A2PS_TO_CM2S = 1e-4


def shell_labels(edges):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        out.append(f"r > {a:g} A" if b > 1e6 else f"{a:g}-{b:g} A")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = runs_dir(cfg, "results")
    figs = runs_dir(cfg, "figures")
    edges = cfg["analysis"]["shell_edges"]
    labels = shell_labels(edges)

    s = res / "summary.json"
    if s.exists():
        data = load_json(s)
        rows = data["rows"]
        T = np.array([r["T"] for r in rows], float)
        x = 1000.0 / T

        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        def series(key):
            y = np.array([r.get(key, np.nan) for r in rows], float) * A2PS_TO_CM2S
            e = np.array([r.get(key + "_err", np.nan) for r in rows], float) * A2PS_TO_CM2S
            return y, np.nan_to_num(e)

        if any("D_bulk_axial" in r for r in rows):
            y, e = series("D_bulk_axial")
            ax.errorbar(x, y, yerr=e, fmt="ko-", capsize=2, label="perfect crystal")
        cmap = plt.get_cmap("viridis")
        for k in range(len(edges) - 1):
            key = f"D_shell{k}"
            if any(key in r for r in rows):
                y, e = series(key)
                ax.errorbar(x, y, yerr=e, fmt="s--", ms=4, capsize=2,
                            color=cmap(k / max(1, len(edges) - 2)), label=labels[k])
        ax.set_yscale("log")
        ax.set_xlabel("1000 / T (K$^{-1}$)")
        ax.set_ylabel("$D_z$ (cm$^2$ s$^{-1}$)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figs / "arrhenius.png", dpi=300)
        plt.close(fig)

        if any("ratio_core_bulk" in r for r in rows):
            fig, ax = plt.subplots(figsize=(4.0, 3.0))
            y = [r.get("ratio_core_bulk", np.nan) for r in rows]
            e = np.nan_to_num([r.get("ratio_core_bulk_err", np.nan) for r in rows])
            ax.errorbar(T, y, yerr=e, fmt="o-", capsize=2, label="core / perfect")
            if any("ratio_far_bulk" in r for r in rows):
                yf = [r.get("ratio_far_bulk", np.nan) for r in rows]
                ef = np.nan_to_num([r.get("ratio_far_bulk_err", np.nan) for r in rows])
                ax.errorbar(T, yf, yerr=ef, fmt="s:", capsize=2, color="0.5", label="far field / perfect")
                ax.legend(fontsize=7, frameon=False)
            ax.axhline(1.0, color="0.6", lw=0.8)
            ax.set_xlabel("T (K)")
            ax.set_ylabel("$D_z$ ratio")
            fig.tight_layout()
            fig.savefig(figs / "core_bulk_ratio.png", dpi=300)
            plt.close(fig)

    tfiles = sorted(res.glob("T*.json"))
    prof = [(load_json(f)) for f in tfiles]
    prof = [p for p in prof if "dislocation" in p and "density_r" in p["dislocation"]]
    if prof:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        for p in prof:
            d = p["dislocation"]
            ax.plot(d["density_r"], d["density_rel"], label=f"{d['T']:g} K")
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_xlabel("distance to core (A)")
        ax.set_ylabel("relative Li density")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figs / "li_density_profile.png", dpi=300)
        plt.close(fig)

    gdir = runs_dir(cfg, "gsfe")
    gs = gdir / "gsfe_summary.json"
    if gs.exists():
        planes = load_json(gs)["planes"]
        n = len(planes)
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.6), squeeze=False)
        for ax, p in zip(axes[0], planes):
            f = gdir / f"gamma_{p['plane_tag']}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            g = d["gamma"]
            c = d["cell"]
            gg = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
            m = g.shape[0]
            u = np.linspace(0, 1, m + 1)
            U, V = np.meshgrid(u, u, indexing="ij")
            # in-plane orthonormal frame
            e1 = c[0] / np.linalg.norm(c[0])
            nrm = np.cross(c[0], c[1])
            e2 = np.cross(nrm, e1)
            e2 /= np.linalg.norm(e2)
            P = U[..., None] * c[0] + V[..., None] * c[1]
            X, Y = P @ e1, P @ e2
            im = ax.pcolormesh(X, Y, gg, shading="gouraud", cmap="magma")
            ax.set_aspect("equal")
            ax.set_title(f"({p['plane_tag']})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="J m$^{-2}$")
        fig.tight_layout()
        fig.savefig(figs / "gsfe_surfaces.png", dpi=300)
        plt.close(fig)

    print(f"figures written to {figs}")


if __name__ == "__main__":
    main()
