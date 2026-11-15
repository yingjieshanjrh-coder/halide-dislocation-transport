# halide-dislocation-transport

Atomistic workflow for Li<sup>+</sup> transport along screw dislocations in halide solid
electrolytes, using a universal machine-learning interatomic potential (no fine-tuning).
The default system is Li<sub>3</sub>InCl<sub>6</sub>.

The question addressed is simple: does a dislocation core act as a fast or a slow
path for Li<sup>+</sup> compared with the perfect crystal? The workflow measures the
axial (along the line) Li diffusivity in radial shells around the cores and
compares it with the same quantity in a defect-free cell of identical shape,
over several temperatures.

## Workflow

| step | script | what it does |
|---|---|---|
| 0 | `00_fetch_structure.py` | lowest-energy structure from the Materials Project, or a user CIF |
| 1 | `01_relax_bulk.py` | full cell relaxation, relaxed-ion elastic constants, VRH moduli |
| 2 | `02_gsfe.py` | GSFE surfaces on a set of planes; picks the Burgers vector with the lowest unstable stacking-fault energy |
| 3 | `03_build_dislocation.py` | screw dislocation quadrupole (+b / -b) in a periodic cell, relaxed with the cell; matching perfect cell |
| 4 | `04_benchmark_plan.py` | measures MD throughput and splits the time budget over temperatures |
| 5 | `05_thermal_expansion.py` | zero-pressure lattice scale at each temperature |
| 6 | `06_md.py` | NVT MD (Bussi thermostat), restartable, frames stored as npz chunks |
| 7 | `07_analyze.py` | core tracking, shell-resolved axial diffusivity, Li density profile, Arrhenius fits |
| 8 | `08_plot.py` | figures |

`scripts/run_all.py` runs everything in order, skips finished steps and resumes
MD from checkpoints, so it can be stopped and restarted at any point.

### Dislocation construction

The cell is oriented with the line direction (parallel to **b**) along z. Two
screw dislocations of opposite sign are placed at fractional positions
(1/4, 1/4) and (3/4, 3/4) of the cross-section. The displacement field is the
isotropic Volterra solution summed over a block of periodic images; the
residual mismatch across the boundaries is removed by tilting the two
in-plane cell vectors along z (circular mean of the mismatch modulo b), and
the structure is then relaxed together with the cell.

### Core tracking and transport analysis

Cores are located from the centro-symmetry parameter of the anion sublattice,
computed on positions averaged over short windows (default 10 ps) to remove
thermal noise; the threshold is a high percentile of the same quantity in the
perfect cell at the same temperature. For each lag time the axial MSD is
accumulated only over Li atoms that stay inside a given shell for the entire
lag, and D<sub>z</sub> is obtained from the slope over several lags. The perfect
cell gives the reference D<sub>z</sub> along the same crystallographic direction.

## Installation

```bash
conda env create -f environment.yml
conda activate hdt
# then install a CUDA build of PyTorch matching your driver (see pytorch.org),
# and finally
pip install mace-torch mp-api
```

A Materials Project API key is needed for step 0 unless a structure is
supplied: `export MP_API_KEY=...` (PowerShell: `$env:MP_API_KEY="..."`).

`enable_cueq: true` in `config.yaml` speeds up MD substantially but requires
`cuequivariance` (Linux / WSL2).

## Usage

```bash
python scripts/run_all.py --config config.yaml
# or with your own structure
python scripts/run_all.py --config config.yaml --cif Li3InCl6.cif
```

Single steps can be run on their own, e.g.

```bash
python scripts/06_md.py --system dislocation --T 500
python scripts/07_analyze.py
```

Unit tests (numpy only, no potential needed):

```bash
pytest -q tests
```

## Run time

Everything except MD takes on the order of one to two hours on a single
consumer GPU. MD gets `md.budget_hours` (default 20 h); step 4 measures the
speed of the chosen model on the actual dislocation cell and sets the run
length per temperature accordingly. If the planned production time is below
`md.min_ps`, reduce `dislocation.cross_section`, the number of temperatures,
or switch to a faster model.

## Outputs (`runs/`)

```
structures/   input and relaxed bulk
bulk/         bulk.json (lattice, elastic tensor, moduli)
gsfe/         gamma_<hkl>.npz, gsfe_summary.json
dislocation/  perfect.extxyz, unrelaxed.extxyz, relaxed.extxyz, dislocation.json
md/           <system>_T<T>/frames_*.npz, meta.json, md.log
results/      T<T>.json, summary.json, summary.csv
figures/      arrhenius.png, core_bulk_ratio.png, li_density_profile.png, gsfe_surfaces.png
```

## Limitations

* Universal potentials are known to soften potential-energy surfaces, which
  tends to overestimate absolute diffusivities. Ratios between the core region
  and the perfect crystal computed with the same potential are more robust;
  cross-checking with a second model (`calculator.type: sevennet`) is advised.
* The Materials Project structure is an ordered model of Li<sub>3</sub>InCl<sub>6</sub>; the
  experimental Li/In site disorder is not represented.
* Only screw dislocations are built. Edge dislocations in ionic crystals need
  charge-neutral extra half-planes and are not handled here.
* The largest-gap rule used to place the fault plane in GSFE cells picks one
  termination per plane; other terminations may have lower energies.

## Data

Large trajectories are not stored in this repository. Processed results and
relaxed structures are kept under `runs/results` and `runs/dislocation`; full
trajectories will be deposited on Zenodo.

## License

Code: MIT. Data produced by the workflow: CC BY 4.0.
