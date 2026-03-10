# Active Learning for MLIPs

A modular, plug-and-play active learning workflow for training Machine Learning Interatomic Potentials (MLIPs).

## Quick Start

### 1. Copy the example config to your project

```bash
cp /path/to/myhelper/myhelper/mlp/al/examples/al_config.yaml ./
cp /path/to/myhelper/myhelper/mlp/al/examples/nequip_config.yaml ./
```

### 2. Edit the config for your system

```yaml
# al_config.yaml - minimal changes needed:
project:
  name: my_material          # Used for wandb, file naming
  base_dir: /path/to/my/active_learning

paths:
  relaxed_structure: /path/to/POSCAR_relaxed
  pseudo_dir: /path/to/pseudopotentials

pseudopotentials:
  Fe: Fe.pbe-spn-kjpaw_psl.1.0.0.UPF
  # ... your elements
```

### 3. Run the active learning

```bash
# Start from iteration 1
python -m myhelper.mlp.al.runner --config al_config.yaml --iter 1

# Or run with nohup (recommended for long runs)
nohup python -m myhelper.mlp.al.runner --config al_config.yaml --iter 1 > al.log 2>&1 &

# Check status
python -m myhelper.mlp.al.runner --config al_config.yaml --status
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

### DFT Settings

```yaml
dft:
  code: qe                      # qe, vasp, or custom
  ecutwfc: 90.0                 # Plane-wave cutoff (Ry for QE)
  kpts: [4, 4, 4]               # K-point grid

  # QE-specific
  np: 22                        # MPI processes
  npool: 2                      # K-point pools
  parallel_runs: 2              # Parallel QE jobs

  # System-specific (customize for your material)
  system_params:
    nspin: 2                    # Spin-polarized
    starting_magnetization: 0.1 # For magnetic systems
```

### Pseudopotentials

```yaml
pseudopotentials:
  Ti: Ti.pbe-spn-kjpaw_psl.1.0.0.UPF
  Zr: Zr.pbe-spn-kjpaw_psl.1.0.0.UPF
  # Add all elements in your system
```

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
│   ├── 1/dataset.xyz           # Initial dataset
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

Implement the `DFTRunner` interface:

```python
from myhelper.mlp.al.dft_runner import DFTRunnerBase

class VASPRunner(DFTRunnerBase):
    def generate_inputs(self, structures, output_dir):
        # Generate VASP input files
        ...

    def run_calculations(self, output_dir):
        # Submit/run VASP jobs
        ...

    def check_completion(self, output_dir, n_expected):
        # Check if calculations finished
        ...

# In config:
dft:
  code: custom
  custom_runner: path.to.VASPRunner
```

### Custom Calculator

For non-NequIP potentials:

```python
from myhelper.mlp.al import run_sampling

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
from myhelper.mlp.active_learning import MLPUncertainityAssessor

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
from myhelper.mlp.al import (
    run_sampling,
    run_selection,
    run_merge,
    run_check,
)

convergence = {'energy_std': 0.01, 'forces_std': 0.04, 'stress_std': 0.0015}
conditions = [(300, 0), (1000, 0), (2000, 50)]

for iteration in range(1, 20):
    # Assume models are trained externally
    run_sampling(base_dir, iteration, seeds, structure, conditions, convergence)
    run_selection(base_dir, iteration, n_candidates=20, relaxed_structure_path=structure)
    # Run your DFT here
    run_merge(base_dir, iteration)
    if run_check(base_dir, iteration, convergence):
        break
```

### Full Automated Example

```bash
# Just run this and wait
python -m myhelper.mlp.al.runner --config al_config.yaml --iter 1
```

## Citation

If you use this code, please cite:
- NequIP: https://github.com/mir-group/nequip
- This active learning framework (if published)
