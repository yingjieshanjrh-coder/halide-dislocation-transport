"""Locating the structures produced by the earlier steps."""

import numpy as np
from ase.io import read, write

from .atomistic import oriented_supercell
from .config import load_json, runs_dir


def dislocation_cell(cfg, tag=None):
    f = runs_dir(cfg, f"dislocation_{tag}" if tag else "dislocation") / "relaxed.extxyz"
    if not f.exists():
        raise SystemExit(f"{f} not found; run scripts/03_build_dislocation.py first")
    return read(f)


def reference_cell(cfg):
    """Small perfect cell with the dislocation-cell orientation (built once if missing)."""
    ddir = runs_dir(cfg, "dislocation")
    f = ddir / "perfect_small.extxyz"
    if f.exists():
        return read(f)
    bulk = read(runs_dir(cfg, "structures") / "bulk_relaxed.vasp")
    info = load_json(ddir / "dislocation.json")
    dc = cfg["dislocation"]
    small, _ = oriented_supercell(bulk, np.array(info["b_idx"]), dc["bulk_cross_section"],
                                  dc["min_line_length"])
    small.info["b_length"] = info["b_length"]
    write(f, small)
    return small
