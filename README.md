# kvorum

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25050547.svg)](https://doi.org/10.5281/zenodo.25050547)

Committee-based active learning for [NequIP](https://github.com/mir-group/nequip)
interatomic potentials.

A committee (*kvorum*, "quorum") of NequIP models, trained on the same data from
different seeds, runs molecular dynamics and flags the configurations its members
disagree on. Those are labelled with a reference method and added to the training
set, and the loop repeats until the disagreement falls below the thresholds you set.

- **Model:** NequIP 0.16-0.19. Training, compilation and model loading are the only
  NequIP-specific steps and live in `trainer.py`, `compiler.py` and `nequip_backend.py`.
- **Reference method:** pluggable. Quantum ESPRESSO (local, or split between a
  workstation and a PBS cluster), any ASE calculator, or your own runner class.
- **Loop:** unattended, restartable at any phase, controllable while it runs.

## Install

```bash
pip install "kvorum[nequip]"        # or: pip install -e ".[nequip,soap,test]" from a clone
```

NequIP itself and a matching PyTorch build are best installed first, following the
NequIP instructions for your GPU. The `soap` extra (dscribe) is only needed for the
SOAP diversity filter.

## Quick Start

### 1. Get the example configs

```bash
kvorum --init .          # writes al_config.yaml and nequip_config.yaml here
```

### 2. Edit them for your system

```yaml
# al_config.yaml - minimal changes needed:
project:
  name: my_material          # run and file naming
paths:
  base_dir: /path/to/my/active_learning
  relaxed_structure: /path/to/POSCAR_relaxed

dft:
  code: qe
  qe:
    pseudo_dir: /path/to/pseudopotentials
    pseudopotentials:
      Fe: Fe.pbe-spn-kjpaw_psl.1.0.0.UPF
```

Put the seed dataset at `<base_dir>/dataset/1/dataset.xyz` (extxyz with energy,
forces and stress).

### 3. Run

```bash
kvorum --config al_config.yaml --iter 1

# long runs
nohup kvorum --config al_config.yaml --iter 1 > al.log 2>&1 &

kvorum --config al_config.yaml --status
```

## Workflow Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                    ACTIVE LEARNING LOOP                          │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. TRAIN ──────► Train N models with different random seeds     │
│       │           (ensemble for uncertainty estimation)          │
│       ▼                                                          │
│  2. COMPILE ────► Compile models for fast inference              │
│       │           (NequIP → .pt2 format)                         │
│       ▼                                                          │
│  3. SAMPLE ─────► Run NPT MD at various T,P conditions           │
│       │           Collect structures with high uncertainty       │
│       ▼                                                          │
│  3b. SAMPLE_STRAINED (optional)                                  │
│       │           Sample strained structures for elastic props   │
│       ▼                                                          │
│  4. SELECT ─────► Filter unphysical structures                   │
│       │           Select top N by forces uncertainty             │
│       ▼                                                          │
│  5. REPORT ─────► Generate plots and metrics                     │
│       │                                                          │
│       ▼                                                          │
│  6. DFT ────────► Run DFT calculations on selected structures    │
│       │           (QE, VASP, or custom)                          │
│       ▼                                                          │
│  7. MERGE ──────► Combine new DFT data with training set         │
│       │                                                          │
│       ▼                                                          │
│  8. CHECK ──────► Check convergence criteria                     │
│       │           If not converged → go to step 1                │
│       ▼                                                          │
│     DONE                                                         │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

## Configuration Reference

### Project Settings

```yaml
project:
  name: my_material              # Project name (used in wandb, filenames)
  base_dir: /path/to/al          # Base directory for all outputs

paths:
  relaxed_structure: POSCAR      # Starting structure (relaxed at 0K)
  pseudo_dir: /path/to/pseudos   # Directory with pseudopotentials
```

### Convergence Thresholds

These determine when active learning stops:

```yaml
convergence:
  energy_std: 0.010    # eV - max ensemble std for energy
  forces_std: 0.040    # eV/Å - max ensemble std for forces
  stress_std: 0.0015   # eV/Å³ - max ensemble std for stress
```

**Typical values by application:**

| Application | energy_std | forces_std | stress_std |
|-------------|------------|------------|------------|
| General MD  | 0.010 eV   | 0.050 eV/Å | 0.002 eV/Å³|
| Phonons     | 0.005 eV   | 0.020 eV/Å | 0.001 eV/Å³|
| Elastic     | 0.010 eV   | 0.040 eV/Å | 0.001 eV/Å³|

### Uncertainty Metrics (Important for Elastic Constants!)

By default, uncertainties are **averaged** across components:
- `forces_std` = mean of per-atom force std norms
- `stress_std` = mean of stress component stds (6 Voigt components)

**Problem:** Averaging can mask high uncertainty in specific directions!

Example: If σ₃₃ (c-axis stress) has high uncertainty but other components don't,
the mean `stress_std` may be low, and structures with poor c-axis sampling
won't be selected. This can lead to poor C33 elastic constant predictions.

**Solution:** Use `max` metrics for elastic constants training:

```yaml
uncertainty_metrics:
  forces: mean         # 'mean' or 'max'
  stress: max          # Use 'max' for elastic constants!
```

With `stress: max`, if ANY stress component has high uncertainty, the structure
will be selected for DFT. This ensures all directions are properly sampled.

### Training Settings

```yaml
training:
  seeds: [20, 40, 60, 80, 100]   # Random seeds for ensemble
  max_epochs: 2000                # Max training epochs
  max_time: "02:00:00:00"         # Max training time (D:HH:MM:SS)
```

**Why 5 seeds?** Research shows 3-5 models provide good uncertainty estimates.
More seeds = better uncertainty but slower training.

### Sampling Settings

```yaml
sampling:
  timestep_fs: 1.0              # MD timestep (fs)
  equilibration_steps: 500      # Steps to equilibrate
  production_steps: 2000        # Steps to sample
  sample_interval: 50           # Steps between samples

  conditions:                   # (Temperature K, Pressure GPa)
    - [300, 0]                  # Room temperature, ambient
    - [1000, 0]                 # High temperature
    - [300, 50]                 # High pressure
    - [2000, 100]               # Extreme conditions
```

**Choosing conditions:**
- Cover the T,P range you'll use the potential for
- Include extreme conditions to improve extrapolation
- More conditions = better coverage but slower

### Strained Sampling (Optional)

Enable this for accurate elastic constants:

```yaml
sampling_strained:
  enabled: true
  temperatures: [300, 1200, 2400]
  samples_per_strain: 5
  # Strain types are auto-generated:
  # - Uniaxial (x, y, z)
  # - Shear (xy, xz, yz)
  # - Biaxial, Hydrostatic
  # - Random combined strains
```

### Selection Settings

```yaml
selection:
  n_candidates: 20              # Structures per iteration
  max_volume_deviation: 0.5     # ±50% from reference
  min_nearest_neighbor: 1.5     # Minimum atomic distance (Å)
```

**Tuning:**
- More candidates = faster convergence but more DFT cost
- Typical: 10-30 structures per iteration

### Reference calculations (`dft`)

`dft.code` picks the backend; the section named after it holds its settings.
The keys directly under `dft` are the same for every backend.

```yaml
dft:
  code: qe                      # qe | qe_distributed | ase | custom
  poll_interval: 60             # completion check cadence (s)
  timeout: 172800               # give up waiting after this (s)
  min_success_rate: 0.5         # go on once this fraction has finished

  qe:                           # Quantum ESPRESSO (pw.x)
    pseudo_dir: /path/to/pseudopotentials
    pseudopotentials:
      Ti: Ti.pbe-spn-kjpaw_psl.1.0.0.UPF
      B: B.pbe-n-kjpaw_psl.1.0.0.UPF
    ecutwfc: 90.0               # Ry; ecutrho defaults to 4 x ecutwfc
    kpts: [4, 4, 4]
    np: 22                      # MPI processes per job
    npool: 2                    # k-point pools
    parallel_runs: 2            # job scripts run side by side
    command: "mpirun -np {np} pw.x -nk {npool}"   # how pw.x is launched
    env: []                     # shell lines for the top of each job script
    system_params:              # anything for &SYSTEM
      ecutrho: 720.0
      nspin: 2
      starting_magnetization: 0.1
```

Any other code that ASE can drive:

```yaml
dft:
  code: ase
  ase:
    calculator: ase.calculators.vasp.Vasp     # dotted path to the calculator class
    calculator_kwargs: {xc: pbe, encut: 520, kpts: [4, 4, 4]}
    parallel_runs: 1
```

Settings that differ between structures go under `sampling.structures[].dft_params`.
kvorum does not interpret them: they travel with every candidate drawn from that
structure and reach the backend as its per-structure `metadata`. `kpts`, `koffset`
and `ecutwfc` directly on a structure entry are shorthands the Quantum ESPRESSO
backend understands.

The older layout (QE keys directly under `dft`, a top-level `pseudopotentials`
block and `paths.pseudo_dir`) is still read.

### NequIP options (`nequip`)

```yaml
nequip:
  compile_modifiers: [enable_OpenEquivariance]   # passed to nequip-compile (NequIP >= 0.19)
  compile_workers: 1                             # models compiled at a time (default: all)
  calculator:
    neighborlist_backend: vesin                  # passed to the ASE calculator
```

All optional. The NequIP model itself is described by `nequip_config.yaml`, an
ordinary NequIP training config that kvorum copies per seed, filling in the seed,
the dataset paths and the run name.

## Advanced Features (production parity)

These are all **opt-in** — omit the relevant config block and the pipeline behaves
exactly as the basic single-structure, top-N-by-uncertainty workflow above. See
the commented blocks in `examples/al_config.yaml` for the exact keys, and
[`PORTING_CONTRACTS.md`](PORTING_CONTRACTS.md) for the cross-module data contracts.

### Multi-structure sampling

Provide `sampling.structures` (a list of `{name, path, supercell, kpts, koffset,
ecutwfc, strained, enabled}` entries) to sample several phases/compositions in one
loop. The full `(T, P)` grid runs for every enabled structure; all candidates merge
into **one** unified dataset and **one** model (the model's species set is the union
of all structures). Each candidate is tagged with its `source_name`, per-source
`ref_volume_per_atom` (so physicality is judged per phase), and its own k-grid /
cutoff. Omit the list to fall back to `paths.relaxed_structure`.

### Parallel per-structure sampling

`sampling.parallel_workers > 1` runs each structure in its own subprocess
(`sample_single` / `sample_single_strained`), each writing a per-worker DB that is
merged into the canonical `uncertainty.db`. Actual workers =
`min(parallel_workers, n_enabled_structures)`. The MD entry points are guarded
against ASE barostat failures at extreme `(T, P)`: non-finite state and
pathological per-step slowdown abort the offending condition (keeping partial data)
rather than hanging — tunable via `AL_STEPTIME_K` / `AL_STEPTIME_BOOTSTRAP`.
The parallel path is NequIP-only; a custom `calculator_factory` / `assessor_class`
applies to the sequential path (`parallel_workers: 1`).

### Adaptive (T, P) weighting

`sampling.adaptive: true` reweights production steps per condition using the
previous iteration's uncertainty — high-uncertainty conditions get more steps,
converged ones fewer (uniform for the first two iterations).

### Persistent splits + warm-start

`training.split` makes the merger assign each frame to `train`/`val`/`test`
deterministically by structure hash and **keep it there for life**, writing
`dataset/{iter}/{train,val,test}.xyz` (plus the combined `dataset.xyz` for tooling).
This is the prerequisite for honest test-RMSE under `training.warm_start`, which
initialises each seed at iteration *N* from its own iteration *N-1* checkpoint
(fresh optimizer, LR scaled by `lr_scale`); a seed with a missing checkpoint
cold-starts with a warning. Both blocks are off by default and fully backward
compatible (omit `split` → legacy single-`dataset.xyz` mode).

### Selection: per-source metrics, quotas, and diversity

- **Per-source uncertainty metrics** — `uncertainty_metrics.npt_forces` /
  `strained_forces` override the global `forces` metric inside each source pool.
  CV variants (`max_cv`/`mean_cv`) rank by structure-relative uncertainty for
  better balance across chemistries; older DBs without CV columns fall back to
  absolute std automatically.
- **Source quota** (`selection.source_quota`) — guarantees minimum NPT vs strained
  representation.
- **Strain-category quota** (`selection.strain_category_quota`) — reserves slots
  for off-diagonal elastic regimes (shear/biaxial/hydrostatic), with an optional
  per-source floor so no phase is starved.
- **SOAP diversity filter** (`selection.diversity_filter`) — drops near-duplicates
  of existing training data and re-ranks the rest by a blend of uncertainty and
  structural diversity (farthest-point). Requires `dscribe`, imported lazily only
  when enabled. Quota-protected frames bypass the duplicate filter so they are not
  starved.

### Balanced (stratified) selection

Ranking all candidates by committee spread always favours the hottest / most distorted
frames (largest absolute spread), so the dataset drifts to the edge of the sampled range
and the near-equilibrium regime starves. `selection.balance` replaces the source /
strain-category quotas and the global ranking with a stratified apportionment:

```yaml
selection:
  n_candidates: 160
  balance:
    enabled: true
    dims: [source_name, source, temperature]   # stratum = (structure, npt|strained, T band)
    temperature_edges: [800, 1300, 1700]       # K -> T<800 | 800-1300 | 1300-1700 | >=1700
    weights:                                   # optional per-dimension multipliers (default 1)
      source: {npt: 1.0, strained: 0.5}
    min_uncertainty: 0.04                      # eV/A: stratum with max forces_max_std below
                                               # this is "converged" and gets no frames
  source_name_max: {b12_120: 10}               # per-structure caps still apply
  random_fraction: 0.15                        # random picks still added on top
```

* Target composition: each stratum's share = product of its dimension weights, normalised
  over the strata present in this iteration's pool.
* History: every frame selected in earlier iterations (`selected_ids.json`, conditions read
  back from the sampling DBs for older selections) counts toward its stratum, so each batch
  fills the strata that are furthest below target — the DATASET is balanced, not the batch.
* Within a stratum frames are ranked by the configured uncertainty metric.
* The SELECT log prints a table: stratum, history, pool size, target share, picked, max spread.
* `selected_ids.json` entries now carry `temperature` / `pressure`.

Replay a new selection on an old pool without re-sampling: copy `npt_active_learning/<it>/`
and `strained_sampling/<it>/uncertainty.db` plus earlier `selected_ids.json` files to a scratch
base_dir and call `run_selection(..., balance_config=...)` there.

### Runtime control (stop at a phase, pick up config edits)

`al_config.yaml` stays the record of the experiment; operational control lives next to it and
is re-read after every phase:

* `<base_dir>/al_control.yaml`
  ```yaml
  stop_after: "8:REPORT"     # or a list; a bare phase ("REPORT") stops at the next one reached
  reload_config: true        # re-read al_config.yaml at the next phase boundary if it changed
  ```
* `<base_dir>/STOP` — `touch STOP` stops after the current phase (the file is removed).

A stopped (or killed) run resumes from the phase after the last completed one: relaunch
with the same command (no `--iter/--phase`). The state file now takes precedence over the
config's `start_iteration`, which only applies to a fresh project. A config reload that
fails to parse is ignored with a warning (the running config is kept).

### Per-structure k-grid grouping (QE)

The Quantum ESPRESSO backend groups candidates by `(ecutwfc, kpts, koffset)` and
emits one batch per group, so a mixed multi-structure selection gets the correct
k-sampling and cutoff per phase. With several job scripts side by side, make sure
they do not share cores: with Open MPI add `--bind-to none` to `dft.qe.command`;
with Intel MPI, `dft.qe.cpu_pin_lists` (e.g. `["0-21", "22-43"]`) pins each script.

## Weights & Biases Integration

The trainer logs to [Weights & Biases](https://wandb.ai/) for experiment tracking.

### Setup

```bash
pip install wandb
wandb login
```

### Configuration

In `nequip_config.yaml`:

```yaml
trainer:
  logger:
    _target_: lightning.pytorch.loggers.WandbLogger
    project: mlip-active-learning    # Your W&B project
    name: null                       # Auto-generated: {project_name}-seed{N}-iter{M}
    save_dir: ${paths.output_dir}
```

### Disable W&B

To run without wandb:

```yaml
trainer:
  logger: false
```

Or set environment variable:
```bash
export WANDB_MODE=disabled
```

## Directory Structure

After running, your project will have:

```
base_dir/
├── al_config.yaml              # Your config
├── nequip_config.yaml          # NequIP template
├── al_state.json               # Current state (for resume)
│
├── dataset/
│   ├── 1/dataset.xyz           # Initial dataset (combined)
│   │   └── {train,val,test}.xyz  # Persistent splits (if training.split set)
│   ├── 2/dataset.xyz           # After iteration 1
│   └── .../
│
├── nequip_train/
│   └── {iteration}/
│       ├── seed20/
│       │   ├── config.yaml
│       │   ├── train.log
│       │   └── outputs/best.ckpt
│       ├── seed40/
│       └── .../
│
├── built_models/
│   └── {iteration}/
│       ├── seed20.nequip.pt2
│       └── .../
│
├── npt_active_learning/
│   └── {iteration}/
│       ├── uncertainty.db      # ASE database with samples
│       ├── dft_candidates.xyz  # High-uncertainty structures
│       ├── selected_ids.json   # Selected for DFT
│       └── uncertainty_data.json
│
├── strained_sampling/          # If enabled
│   └── {iteration}/
│       └── ...
│
├── qe/                         # DFT outputs
│   └── {iteration}/
│       ├── *.pwi               # QE inputs
│       ├── *.pwo               # QE outputs
│       └── run*.sh             # Job scripts
│
└── reports/
    └── {iteration}/
        ├── report.txt
        ├── uncertainty_distributions.png
        ├── uncertainty_vs_volume.png
        └── uncertainty_correlations.png
```

## Customization

### Custom DFT Code

Subclass `DFTRunnerBase` and point the config at it:

```python
from kvorum.dft import DFTRunnerBase

class MyRunner(DFTRunnerBase):
    def generate_inputs(self, structures, structure_ids, output_dir, metadata=None, **kwargs):
        ...   # write one input per structure; metadata[i] holds its dft_params
        return True

    def run_calculations(self, output_dir, **kwargs):
        ...   # start the jobs, return the Popen handles
        return processes

    def check_completion(self, output_dir, n_expected):
        ...
        return n_completed, n_failed

    def get_output_pattern(self):
        return '*.out'     # files ase.io.read can turn into labelled frames
```

```yaml
dft:
  code: custom
  custom_runner: mypackage.runners.MyRunner
  custom_params: {...}      # passed to MyRunner(...)
```

### Custom Calculator

For non-NequIP potentials:

```python
from kvorum import run_sampling

def my_calculator_factory(model_path, seed, device):
    # Return your ASE calculator
    from mace.ase import MACECalculator
    return MACECalculator(model_path, device=device)

run_sampling(
    ...,
    calculator_factory=my_calculator_factory,
)
```

### Custom Uncertainty Assessor

```python
from kvorum.assessor import MLPUncertainityAssessor

class MyAssessor(MLPUncertainityAssessor):
    def _compute_forces_uncertainty(self, forces_list):
        # Custom uncertainty metric
        ...

run_sampling(..., assessor_class=MyAssessor)
```

## Troubleshooting

### "No checkpoint found"

Training didn't complete. Check `nequip_train/{iter}/seed{N}/train.log`.

### "CUDA out of memory"

- Reduce batch size in `nequip_config.yaml`
- Use fewer ensemble models (3 instead of 5)

### "No physical structures after filtering"

- Your MD is exploding. Reduce timestep or equilibrate longer
- Check starting structure is well-relaxed
- Increase `max_volume_deviation` threshold

### Slow convergence

- Add more sampling conditions (T, P combinations)
- Increase `n_candidates` per iteration
- Check if strained sampling is enabled for elastic properties

## Examples

### Minimal Example

```python
from kvorum import (
    run_sampling,
    run_selection,
    run_merge,
    run_check,
)

convergence = {'energy_std': 0.01, 'forces_std': 0.04, 'stress_std': 0.0015}
conditions = [(300, 0), (1000, 0), (2000, 50)]

for iteration in range(1, 20):
    # Assume models are trained externally
    run_sampling(base_dir, iteration, seeds, conditions, convergence,
                 relaxed_structure_path=structure)
    run_selection(base_dir, iteration, n_candidates=20, relaxed_structure_path=structure)
    # Run your DFT here
    run_merge(base_dir, iteration)
    if run_check(base_dir, iteration, convergence):
        break
```

### Full Automated Example

```bash
# Just run this and wait
kvorum --config al_config.yaml --iter 1
```

## Tests

```bash
pip install -e ".[test]" && pytest
```

The suite needs no NequIP model, GPU or DFT code: it runs the loop with a
Lennard-Jones committee and ASE's EMT as the reference method.

## Citation

Cite the archived release: https://doi.org/10.5281/zenodo.25050547 (this DOI always resolves to
the latest version; each release also has its own DOI on the Zenodo record). Author and title
metadata are in `CITATION.cff`. Please also cite NequIP (https://github.com/mir-group/nequip).

## License

MIT, see `LICENSE`.
