"""Get the starting bulk structure.

Either downloads the lowest-energy entry for the formula from the Materials
Project (needs MP_API_KEY in the environment) or copies a user-supplied CIF.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase.io import read, write

from hdt.config import load_config, runs_dir, save_json


def from_mp(formula, prefer_sg=None):
    from mp_api.client import MPRester
    from pymatgen.io.ase import AseAtomsAdaptor

    key = os.environ.get("MP_API_KEY")
    keyfile = Path(__file__).resolve().parents[1] / "mp_api_key.txt"
    if not key and keyfile.exists():
        key = keyfile.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise SystemExit("no Materials Project API key: put it in mp_api_key.txt in the project "
                         "folder (https://next-gen.materialsproject.org/api) or pass --cif")
    with MPRester(key) as mpr:
        docs = mpr.materials.summary.search(
            formula=formula, fields=["material_id", "energy_above_hull", "symmetry", "structure"])
    if not docs:
        raise SystemExit(f"no Materials Project entries for {formula}; supply a structure with --cif")
    docs = sorted(docs, key=lambda d: d.energy_above_hull)
    if prefer_sg:
        pref = [d for d in docs if d.symmetry.symbol == prefer_sg]
        docs = pref or docs
    d = docs[0]
    atoms = AseAtomsAdaptor.get_atoms(d.structure)
    meta = {"source": "materials_project", "material_id": str(d.material_id),
            "spacegroup": d.symmetry.symbol, "e_above_hull": float(d.energy_above_hull),
            "candidates": [(str(x.material_id), x.symmetry.symbol, float(x.energy_above_hull)) for x in docs]}
    return atoms, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cif", help="use this structure instead of querying the Materials Project")
    ap.add_argument("--spacegroup", help="preferred space group (default system.spacegroup)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = runs_dir(cfg, "structures")

    src = args.cif or cfg["system"].get("structure")
    if src:
        atoms = read(src)
        meta = {"source": str(src)}
    else:
        atoms, meta = from_mp(cfg["system"]["formula"],
                              args.spacegroup or cfg["system"].get("spacegroup"))

    formula = atoms.get_chemical_formula(mode="reduce")
    meta.update({"formula": formula, "natoms": len(atoms)})
    write(out / "bulk_input.vasp", atoms, format="vasp", direct=True, sort=True)
    save_json(meta, out / "bulk_input.json")
    print(f"{formula}: {len(atoms)} atoms -> {out / 'bulk_input.vasp'}")
    if "candidates" in meta:
        for c in meta["candidates"][:5]:
            print("  ", *c)


if __name__ == "__main__":
    main()
