"""Quick check that the configured calculator loads and runs on this machine.

    python scripts/check_calculator.py --config config_crosscheck.yaml

Prints the energy, the largest force and the time per force call for the
starting structure repeated to about 1000 atoms.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.io import read

from hdt.calculators import describe, get_calculator
from hdt.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    src = cfg["system"].get("structure")
    if not src or not Path(src).exists():
        raise SystemExit(f"starting structure not found: {src}")
    atoms = read(src)
    rep = max(1, int(round((1000 / len(atoms)) ** (1 / 3))))
    atoms = atoms.repeat((rep, rep, rep))
    atoms.calc = get_calculator(cfg)
    t0 = time.time()
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    t1 = time.time()
    n = 5
    for _ in range(n):
        atoms.rattle(1e-3, seed=int(1e6 * t1) % 1000)
        atoms.get_forces()
    dt = (time.time() - t1) / n
    if not np.isfinite(e) or not np.all(np.isfinite(f)):
        raise SystemExit("calculator returned non-finite values")
    print(f"{describe(cfg)}: {len(atoms)} atoms, E = {e / len(atoms):.4f} eV/atom, "
          f"max |F| = {np.abs(f).max():.3f} eV/A, first call {t1 - t0:.1f} s, "
          f"{dt:.3f} s per force call ({len(atoms) / dt:.0f} atom-steps/s)")


if __name__ == "__main__":
    main()
