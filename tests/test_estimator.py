import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from hdt import transport as tr

ROOT = Path(__file__).resolve().parents[1]


def _walk(rng, F, n, D, dt):
    return np.cumsum(rng.normal(0, np.sqrt(2 * D * dt), (F, n)), axis=0)


def test_local_frame_removes_framework_jumps():
    rng = np.random.default_rng(0)
    F, n_li, n_fw, dt = 2000, 200, 400, 0.2
    D = 0.05
    cell = np.diag([30.0, 30.0, 12.0])
    li0 = rng.random((n_li, 3)) @ cell
    fw0 = rng.random((n_fw, 3)) @ cell
    # glide: every 200 frames the whole lattice jumps by 3 A along z
    jump = 3.0 * (np.arange(F) // 200)
    z_li = li0[:, 2] + _walk(rng, F, n_li, D, dt) + jump[:, None]
    z_fw = fw0[:, 2] + rng.normal(0, 0.05, (F, n_fw)) + jump[:, None]
    p_li = np.repeat(li0[None], F, 0)
    p_fw = np.repeat(fw0[None], F, 0)
    p_li[..., 2], p_fw[..., 2] = z_li, z_fw

    origins = np.arange(0, F - 50, 2)
    nbr = tr.framework_neighbors(p_li[origins], p_fw[origins], cell, k=8)
    lags = [10, 20, 30, 40, 50]
    raw, loc = [], []
    for L in lags:
        dz, used = tr.local_frame_dz(z_li, z_fw, nbr, origins, L)
        loc.append((dz ** 2).mean())
        raw.append(((z_li[origins[used] + L] - z_li[origins[used]]) ** 2).mean())
    D_loc = tr.fit_diffusion(np.array(lags) * dt, loc)[0]
    D_raw = tr.fit_diffusion(np.array(lags) * dt, raw)[0]
    assert D_loc == pytest.approx(D, rel=0.12)
    assert D_raw > 1.5 * D


def test_block_diffusion_errors_cover_truth():
    rng = np.random.default_rng(5)
    F, n, dt = 4000, 300, 0.1
    D_true = np.array([0.4, 0.1])
    z = np.concatenate([_walk(rng, F, n // 2, D_true[0], dt), _walk(rng, F, n // 2, D_true[1], dt)], 1)
    r = np.concatenate([np.full(n // 2, 2.0), np.full(n // 2, 20.0)])
    origins = np.arange(0, F - 100, 5)
    lags = [20, 40, 60, 80, 100]
    S, C = [], []
    for L in lags:
        dz = z[origins + L] - z[origins]
        s, c = tr.shell_block_sums(dz ** 2, np.tile(r, (len(origins), 1)), origins, [0, 5, 1e9], 4, F)
        S.append(s)
        C.append(c)
    D, err, msd, cnt = tr.block_diffusion(np.array(S), np.array(C), np.array(lags) * dt)
    assert np.all(np.abs(D - D_true) < 4 * err + 0.05 * D_true)
    assert np.all(err > 0)
    assert cnt.shape == (5, 2)


def test_ratio_with_error():
    r, e = tr.ratio_with_error(2.0, 0.2, 1.0, 0.1)
    assert r == pytest.approx(2.0)
    assert e == pytest.approx(2.0 * np.sqrt(0.02))
    assert np.isnan(tr.ratio_with_error(1.0, 0.1, 0.0, 0.1)[0])


def _load_run_all():
    spec = importlib.util.spec_from_file_location("run_all", ROOT / "scripts" / "run_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scheduler_order_and_failure(tmp_path, monkeypatch):
    mod = _load_run_all()
    order = tmp_path / "order.txt"
    script = (
        "import sys, time, pathlib\n"
        "s, T = sys.argv[1], sys.argv[2]\n"
        f"pathlib.Path(r'{order}').open('a').write(f'start {{s}} {{T}}\\n')\n"
        "time.sleep(0.3 if s == 'bulk' else 0.1)\n"
        f"pathlib.Path(r'{order}').open('a').write(f'end {{s}} {{T}}\\n')\n"
        "sys.exit(1 if (s, T) == ('bulk', '500') else 0)\n")
    fake = tmp_path / "fake.py"
    fake.write_text(script)

    def fake_cmd(name, cfg, *extra):
        e = list(map(str, extra))
        return [sys.executable, str(fake), e[1], e[3]]

    monkeypatch.setattr(mod, "cmd", fake_cmd)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    tasks = [("bulk", "450"), ("bulk", "500"), ("dislocation", "450"), ("dislocation", "500")]

    def ready(task, busy):
        return task[0] == "bulk" or ("bulk", task[1]) not in busy

    logs = []
    failed = mod.run_md_pool(tasks, "cfg", 3, tmp_path, logs.append, ready=ready)
    lines = order.read_text().splitlines()
    for T in ("450", "500"):
        assert lines.index(f"end bulk {T}") < lines.index(f"start dislocation {T}")
    assert failed == [("bulk", "500")]
    assert sum(l.startswith("start") for l in lines) == 4


def test_config_reads_exponent_without_sign(tmp_path):
    from hdt.config import load_config
    f = tmp_path / "c.yaml"
    f.write_text("analysis:\n  shell_edges: [0.0, 4.0, 1.0e9]\n")
    assert load_config(f)["analysis"]["shell_edges"] == [0.0, 4.0, 1.0e9]
