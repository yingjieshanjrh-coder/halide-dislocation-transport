# halide-dislocation-transport

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24750029.svg)](https://doi.org/10.5281/zenodo.24750029)

Atomistic workflow for Li<sup>+</sup> transport along screw dislocations in halide solid
electrolytes, using a universal machine-learning interatomic potential (no fine-tuning).
The default system is Li<sub>3</sub>InCl<sub>6</sub>; configurations for Li<sub>3</sub>ScCl<sub>6</sub> and
Li<sub>3</sub>ErCl<sub>6</sub> and a cross-check with SevenNet-0 are included.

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
| 3 | `03_build_dislocation.py` | screw dislocation quadrupole (+b / -b) in a periodic cell, relaxed with the cell; a smaller perfect cell of the same orientation as the MD reference |
| 4 | `04_benchmark_plan.py` | MD throughput (single and concurrent processes), model comparison, timestep check; sets upper run lengths |
| 5 | `05_thermal_expansion.py` | zero-pressure lattice scale at each temperature (bracketed scan) |
| 6 | `06_md.py` | NVT MD (Bussi thermostat), restartable, stops when the diffusivity has converged |
| 7 | `07_analyze.py` | core tracking, shell-resolved axial diffusivity with block errors, Li density profile, Arrhenius fits |
| 8 | `08_plot.py` | figures |

`scripts/run_all.py` runs everything in order, skips finished steps and resumes
MD from checkpoints, so it can be stopped and restarted at any point. With
`--jobs N` it keeps N MD runs alive on the GPU at once; reference runs start
first and each dislocation run waits for the reference at its temperature.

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
computed on positions averaged over short windows (default 5 ps); the
threshold is a high percentile of the same quantity in the perfect cell at the
same temperature.

Screw dislocations in these cells glide at the MD temperatures, and every
passage shifts the crystal on one side of the glide plane by b along z. A plain
MSD would count this as Li diffusion. The axial displacement of each Li is
therefore measured relative to the mean displacement of its eight nearest
framework atoms, chosen at the time origin. Li ions are assigned to radial
shells by their distance to the nearest core at the time origin, D<sub>z</sub> is
the slope of the shell MSD over several lags, and its standard error comes
from splitting the run into blocks. The perfect cell gives the reference
D<sub>z</sub> along the same crystallographic direction, and the outermost shell of the
dislocated cell should agree with it; `07_analyze.py` warns when it does not.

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

On Windows the same is available as

```powershell
powershell -ExecutionPolicy Bypass -File windows\diagnose.ps1   # what limits MD speed
powershell -ExecutionPolicy Bypass -File windows\run.ps1        # full workflow, keeps the PC awake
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

## Run time and how to shorten it

Everything except MD takes one to two hours on a single consumer GPU. MD
dominates, and the following options reduce it, roughly in order of effect:

1. **Concurrent runs** (`md.jobs`, `--jobs`). Cells of 1000-3000 atoms leave
   most of a GPU idle. `python scripts/04_benchmark_plan.py --jobs 3` reports
   the total throughput of three processes against one.
2. **Adaptive run length** (`md.adaptive`, `md.target_rel_err`). Each run is
   analysed every `md.check_every_ps` after `md.min_ps` and stops when the
   axial diffusivity has the requested relative error. High temperatures
   usually converge in 100-200 ps.
3. **Small reference cell** (`dislocation.bulk_cross_section`). The perfect
   crystal needs no 40 A cross-section; the default reference has about a
   quarter of the atoms.
4. **Faster model**. `--models` benchmarks every entry under
   `benchmark.models`. `enable_cueq: true` needs `cuequivariance`,
   `cuequivariance-torch` and the `cuequivariance-ops-torch-cu11/cu12` wheel
   matching `torch.version.cuda`. Changing the model changes the physics, so
   keep one model for all temperatures and report it.
5. **Timestep**. With `md.timestep_fs: auto`, step 4 runs short NVE tests at
   1 fs and 2 fs on the reference cell and uses 2 fs when its energy drift is
   acceptable, halving the cost.

`scripts/diagnose_speed.py` times force calls while sampling GPU utilisation
and power, and says whether the GPU, its power limit or CPU-side overhead is
the bottleneck.

`md.budget_hours` sets the upper limit; `04_benchmark_plan.py` measures the
speed of the chosen model on the actual cells and divides the budget.

## Replicas

A single run samples one history of a gliding core, and its block-averaged
error bar underestimates the run-to-run spread. The `replicas` section of
`config.yaml` builds extra dislocation structures with the cores started at
other positions in the crystal (`03_build_dislocation.py --tag`), runs them
at one temperature, and `07_analyze.py` reports the mean core/bulk ratio with
the standard error over all runs at that temperature.

## Peierls barriers across halides

`scripts/10_peierls.py` moves both dislocations of the quadrupole by one
Peierls period. The cell is relaxed first, a scan across one period finds
the Peierls valley, the other endpoint is its symmetry-equivalent copy one
period further (a rigid translation with one-to-one re-matching of the
atoms, checked to give the same energy), and an elastic band gives the barrier.
If the band finds a deeper valley than the endpoints, it is restarted from there. The default is a
screw dislocation gliding on the basal (001) plane, between the cation layers.
Structures are optimised in single precision and all reported energies are
double-precision single points.
`scripts/run_peierls.py` runs it for `config.yaml` (Li3InCl6),
`config_Li3ScCl6.yaml` (same ccp framework, different metal) and
`config_Li3ErCl6.yaml` (hcp framework) with structures from the Materials Project and writes
`runs/peierls_comparison.txt` with the barrier, Peierls stress, unstable
stacking-fault energy on the glide plane and Pugh ratio. Each material uses
its shortest lattice vector as the Burgers vector: in trigonal Li3ErCl6 that
is c (6.1 A, screw on the prismatic plane), because the basal translation
a = 11.1 A is too long for a perfect dislocation. On Windows: `start_peierls.bat`.

The Materials Project key is read from `MP_API_KEY` or from `mp_api_key.txt`
in the project folder (ignored by git).

## Motion of the dislocation cores

`scripts/09_core_mobility.py --configs config.yaml config_Li3ScCl6.yaml config_Li3ErCl6.yaml`
locates the cores in every dislocation run by Burgers circuits on the anion
columns: the displacement along the line is taken modulo b, the columns are
triangulated, and a triangle whose closure failure is +b or -b contains a
core (adjacent +/- pairs are local disorder and are removed). This needs no
structural descriptor and works for any framework. Core mean-squared
displacements along the glide direction and normal to it give a core
diffusivity (`runs/core_mobility.txt`); the tracks (`core_track.json` in each
run folder) can replace the centro-symmetry tracking in `07_analyze.py` with
`analysis.core_method: field`.

## Paper figures and numbers

After the runs, `scripts/11_core_environment.py` (Li and anion densities,
closure defects and anion motion around the cores), `scripts/12_glide_check.py`
(control for the local-frame estimator), `scripts/13_paper_data.py` (every
quoted number in `runs/paper_data.json`), `scripts/14_figures.py` (figures as
PDF/TIFF) and `scripts/15_si_tables.py` (Supporting Information tables)
reproduce the analysis of the manuscript from the stored trajectories.

## Cross-check with a second potential

SevenNet-0 (a NequIP-type potential) is the second model. It needs e3nn >= 0.5
while MACE pins e3nn 0.4.4, so it is installed in a separate environment,
`.venv-7net` (`windows/setup_7net.ps1`, with the same CUDA build of PyTorch).

- `scripts/run_peierls.py --override config_7net.yaml` repeats the Peierls
  barriers of all three halides from the same starting structures, in
  `<runs folder>_7net/`, and writes `runs/peierls_comparison_7net.txt` with
  both potentials side by side. On Windows: `start_crosscheck.bat`.
- `config_crosscheck.yaml` repeats the core/bulk diffusion at 450 K in
  `runs_crosscheck/` (optional, one night). On Windows: `start_crosscheck_md.bat`.

`scripts/check_calculator.py --config <file>` checks that a calculator loads
and reports its speed.

## Outputs (`runs/`)

```
structures/   input and relaxed bulk
bulk/         bulk.json (lattice, elastic tensor, moduli)
gsfe/         gamma_<hkl>.npz, gsfe_summary.json
dislocation/  perfect.extxyz, unrelaxed.extxyz, relaxed.extxyz, dislocation.json
md/           <system>_T<T>/frames_*.npz, meta.json, md.log
results/      T<T>.json, summary.json, summary.csv, summary.txt
figures/      arrhenius.png, core_bulk_ratio.png, li_density_profile.png, gsfe_surfaces.png
logs/         one log per MD run when started from run_all.py
```

## Limitations

* Universal potentials are known to soften potential-energy surfaces, which
  tends to overestimate absolute diffusivities. Ratios between the core region
  and the perfect crystal computed with the same potential are more robust;
  cross-checking with a second model (`calculator.type: sevennet`) is advised.
* The experimental Li/In site disorder is not represented.
* Only screw dislocations are built. Edge dislocations in ionic crystals need
  charge-neutral extra half-planes and are not handled here.
* The C2 Materials Project entry (mp-676109) is an ordered approximant of the
  experimental C2/m structure.
* With the screw dislocations gliding, the core shell samples a moving
  region; the local-frame displacement removes rigid shifts but not the
  short-lived distortion left behind a passing core.
* The largest-gap rule used to place the fault plane in GSFE cells picks one
  termination per plane; other terminations may have lower energies.

## Data

`data/` holds the processed results used in the manuscript:

- `paper_data.json`: every number quoted in the text, tables and figures
  (written by `scripts/13_paper_data.py`), including the per-temperature
  results and Arrhenius fits for Li3InCl6 and the core separations of every
  run at 450 K
- `core_mobility.json`, `core_environment.json`, `glide_check.json`: core
  motion, environment around the cores and the control for the local-frame
  estimator (scripts 09, 11 and 12)

Trajectories, dislocation cells, stacking-fault and Peierls-barrier data are
too large for the repository and are archived separately on Zenodo:
<https://doi.org/10.5281/zenodo.24750995>. Unpack the archive in the root of
this repository to rerun the analysis (scripts 07 and 09-15).

## Citation

If you use this code, please cite the accompanying paper (submitted) and the
archived code; `CITATION.cff` has the metadata.

- Code, all versions: <https://doi.org/10.5281/zenodo.24750029>
- Code, version used for the paper (v1.0.1): <https://doi.org/10.5281/zenodo.24750795>
- Trajectories and structures: <https://doi.org/10.5281/zenodo.24750995>

## License

Code: MIT. Data produced by the workflow: CC BY 4.0.
