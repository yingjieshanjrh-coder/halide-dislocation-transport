import copy
import json
from pathlib import Path

import yaml

DEFAULTS = {
    "paths": {"runs": "runs"},
    "system": {"formula": "Li3InCl6", "structure": None, "mobile": "Li", "anion": "Cl"},
    "calculator": {"type": "mace", "model": "medium-mpa-0", "device": "cuda",
                   "default_dtype": "float32", "enable_cueq": False},
    "relax": {"fmax": 0.01, "steps": 2000, "dtype": "float64"},
    "elastic": {"strain": 0.005},
    "gsfe": {"planes": [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, -1, 0]],
             "grid": 6, "min_thickness": 16.0, "fmax": 0.02, "steps": 300, "max_b_ratio": 1.5},
    "dislocation": {"burgers": "auto", "cross_section": 40.0, "bulk_cross_section": 20.0,
                    "min_line_length": 10.0,
                    "core_offset": [0.013, 0.021], "image_sum": 6, "fmax": 0.02, "steps": 3000},
    "md": {"temperatures": [400, 450, 500, 550, 600], "timestep_fs": 1.0, "taut_fs": 100.0,
           "equil_ps": 10.0, "sample_every_fs": 200.0, "chunk_frames": 500,
           "budget_hours": 20.0, "round_ps": 50.0, "min_ps": 100.0, "bulk_min_ps": 100.0, "max_ps": 1000.0,
           "bulk_time_ratio": 0.5, "target_rel_err": 0.15, "adaptive": True,
           "check_every_ps": 25.0, "jobs": 1},
    "thermal_expansion": {"enabled": True, "scales": [1.0, 1.008, 1.016, 1.024], "equil_ps": 2.0,
                          "sample_ps": 4.0, "min_width": 12.0, "step": 0.008, "max_scale": 1.06,
                          "warn_scale": 1.025},
    "analysis": {"shell_edges": [0.0, 4.0, 7.0, 10.0, 1.0e9], "lags_ps": [2.0, 4.0, 6.0, 8.0, 10.0],
                 "window_ps": 5.0, "csp_percentile": 99.9, "r_track": 8.0,
                 "bulk_fit_ps": [5.0, 50.0], "min_samples": 200, "density_bin": 0.5,
                 "neighbors": 8, "origin_stride_ps": 0.4, "neighbor_stride_ps": 2.0,
                 "min_core_separation": 20.0, "n_blocks": 4, "core_method": "csp"},
    "benchmark": {"models": []},
    "auto_dt": {"candidate": 2.0, "max_drift": 0.5, "ps": 2.0},
    "peierls": {"plane": [0, 0, 1], "burgers": "shortest", "images": "auto", "dtype": "float32",
                "energy_dtype": "float64", "gpu_memory_fraction": 0.85,
                "fmax_endpoints": 0.02, "steps_cell": 1500, "steps_endpoints": 800,
                "scan_points": 8, "fmax_scan": 0.05, "steps_scan": 300,
                "fmax_neb": 0.05, "steps_neb": 1000, "reseed": 3},
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _to_number(v):
    # PyYAML reads 1.0e9 (no sign in the exponent) as a string
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    if isinstance(v, list):
        return [_to_number(x) for x in v]
    return v


NUMERIC_LISTS = [("analysis", "shell_edges"), ("analysis", "lags_ps"), ("analysis", "bulk_fit_ps"),
                 ("md", "temperatures"), ("thermal_expansion", "scales")]


def load_config(path="config.yaml"):
    p = Path(path)
    user = (yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}) if p.exists() else {}
    cfg = _merge(DEFAULTS, user)
    for sec, key in NUMERIC_LISTS:
        cfg[sec][key] = _to_number(cfg[sec][key])
    return cfg


def timestep(cfg):
    """MD timestep in fs. ``md.timestep_fs: auto`` uses the value chosen by 04_benchmark_plan.py."""
    dt = cfg["md"]["timestep_fs"]
    if isinstance(dt, (int, float)):
        return float(dt)
    plan = Path(cfg["paths"]["runs"]) / "plan.json"
    if plan.exists():
        return float(json.loads(plan.read_text()).get("timestep_fs", 1.0))
    return 1.0


def runs_dir(cfg, *parts):
    d = Path(cfg["paths"]["runs"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=_np_default))


def load_json(path):
    return json.loads(Path(path).read_text())


def _np_default(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))
