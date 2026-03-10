"""
Active Learning Module for Machine Learning Interatomic Potentials (MLIPs)

This module provides a modular, framework-agnostic active learning workflow
for training MLIPs. The workflow consists of:

1. TRAIN     - Train ensemble of models with different seeds
2. COMPILE   - Compile models for fast inference (NequIP-specific)
3. SAMPLE    - Run MD and collect ensemble uncertainties
4. SELECT    - Select high-uncertainty structures for DFT
5. REPORT    - Generate plots and metrics
6. DFT       - Run DFT calculations (user-provided)
7. MERGE     - Combine new DFT data with dataset
8. CHECK     - Check convergence, decide to continue or stop

Usage:
    from myhelper.mlp.al import (
        run_sampling,
        run_strained_sampling,
        run_selection,
        run_merge,
        run_report,
        run_check,
        run_compilation,  # NequIP-specific
    )

The DFT step is intentionally not included as it varies significantly
between projects (QE, VASP, etc.). Users should implement their own
DFT runner following the interface pattern.
"""

from .sampler import (
    run_sampling,
    run_strained_sampling,
    ensure_standard_cell,
    generate_strain_matrices_for_sampling,
    apply_strain,
)
from .selector import run_selection, is_physical_structure, get_min_distance
from .compiler import run_compilation, compile_model
from .merger import run_merge, clean_atoms_for_mlip
from .reporter import run_report, plot_convergence_history
from .checker import run_check, check_improvement

__all__ = [
    # Main workflow functions
    'run_sampling',
    'run_strained_sampling',
    'run_selection',
    'run_compilation',
    'run_merge',
    'run_report',
    'run_check',
    # Utility functions
    'ensure_standard_cell',
    'generate_strain_matrices_for_sampling',
    'apply_strain',
    'is_physical_structure',
    'get_min_distance',
    'compile_model',
    'clean_atoms_for_mlip',
    'plot_convergence_history',
    'check_improvement',
]
