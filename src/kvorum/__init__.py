"""
Active Learning Module for Machine Learning Interatomic Potentials (MLIPs)

A plug-and-play active learning workflow for training MLIPs with NequIP.

Quick Start:
    1. Copy example configs to your project:
       cp <kvorum>/examples/al_config.yaml ./
       cp <kvorum>/examples/nequip_config.yaml ./

    2. Edit configs for your system (elements, paths, etc.)

    3. Run:
       kvorum --config al_config.yaml --iter 1

For detailed documentation, see README.md in this directory.

Workflow:
    1. TRAIN     - Train ensemble of models with different seeds
    2. COMPILE   - Compile models for fast inference (NequIP)
    3. SAMPLE    - Run NPT MD and collect ensemble uncertainties
    4. SAMPLE_STRAINED - (Optional) Strained sampling for elastic props
    5. SELECT    - Select high-uncertainty structures for DFT
    6. REPORT    - Generate plots and metrics
    7. DFT       - Run DFT calculations (QE built-in, or custom)
    8. MERGE     - Combine new DFT data with dataset
    9. CHECK     - Check convergence, decide to continue or stop

Individual functions can also be imported and used standalone:
    from kvorum import (
        run_sampling,
        run_selection,
        run_merge,
        run_check,
    )
"""

from .sampler import (
    run_sampling,
    run_strained_sampling,
    ensure_standard_cell,
    generate_strain_matrices_for_sampling,
    apply_strain,
)
from .selector import (
    run_selection,
    is_physical_structure,
    get_min_distance,
    compute_c_axis_strain,
    filter_near_duplicates,
    diversity_select,
)
from .compiler import run_compilation, compile_model
from .merger import run_merge, clean_atoms_for_mlip, structure_hash, assign_split
from .reporter import run_report, plot_convergence_history
from .checker import run_check, check_improvement
from .trainer import run_training, generate_nequip_config
from .dft import DFTRunnerBase, run_dft_calculations, build_runner
from .dft.qe import QuantumEspressoRunner
from .dft.ase_calculator import ASECalculatorRunner

__all__ = [
    # Main workflow functions
    'run_training',
    'run_sampling',
    'run_strained_sampling',
    'run_selection',
    'run_compilation',
    'run_dft_calculations',
    'run_merge',
    'run_report',
    'run_check',
    # DFT runners
    'DFTRunnerBase',
    'QuantumEspressoRunner',
    'ASECalculatorRunner',
    'build_runner',
    # Utility functions
    'generate_nequip_config',
    'ensure_standard_cell',
    'generate_strain_matrices_for_sampling',
    'apply_strain',
    'is_physical_structure',
    'get_min_distance',
    'compute_c_axis_strain',
    'filter_near_duplicates',
    'diversity_select',
    'compile_model',
    'clean_atoms_for_mlip',
    'structure_hash',
    'assign_split',
    'plot_convergence_history',
    'check_improvement',
]
