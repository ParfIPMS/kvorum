"""
NPT/NVT MD Sampling Module

Runs molecular dynamics with ensemble uncertainty estimation.
Collects high-uncertainty structures for DFT calculations.

Supports:
- NPT sampling with Nosé-Hoover thermostat + Parrinello-Rahman barostat
- NVT strained structure sampling for elastic constants training
"""

from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from ase import Atoms, units
from ase.db import connect
from ase.io import read, write
from ase.md.npt import NPT
from ase.md.langevin import Langevin
from ase.md.nptberendsen import Inhomogeneous_NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution


def ensure_standard_cell(atoms: Atoms) -> Atoms:
    """
    Ensure cell is in lower triangular (standard) form required by ASE's NPT.

    ASE's NPT class requires the cell to be in lower triangular form:
    [[a, 0, 0], [b*cos(gamma), b*sin(gamma), 0], [cx, cy, cz]]

    This function transforms the cell while preserving atomic positions.

    Args:
        atoms: ASE Atoms object to transform

    Returns:
        Atoms object with lower triangular cell
    """
    from ase.cell import Cell

    cell = atoms.get_cell()

    # Check if already lower triangular
    if abs(cell[0, 1]) < 1e-10 and abs(cell[0, 2]) < 1e-10 and abs(cell[1, 2]) < 1e-10:
        return atoms

    # Get standard (lower triangular) form
    std_cell, Q = Cell(cell).standard_form()

    # Transform positions: new_pos = old_pos @ Q.T
    new_positions = atoms.get_positions() @ Q.T

    atoms.set_cell(std_cell)
    atoms.set_positions(new_positions)

    return atoms


def run_sampling(
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    relaxed_structure_path: str,
    conditions: List[Tuple[int, int]],
    convergence: Dict[str, float],
    timestep_fs: float = 1.0,
    equilibration_steps: int = 500,
    production_steps: int = 2000,
    sample_interval: int = 50,
    calculator_factory: Optional[Callable[[Path, int, str], 'Calculator']] = None,
    assessor_class: Optional[type] = None,
) -> bool:
    """
    Run NPT MD and collect ensemble uncertainties.

    Args:
        base_dir: Base directory for active learning output
        iteration: Current iteration number
        seeds: List of model seeds (for ensemble)
        relaxed_structure_path: Path to relaxed starting structure
        conditions: List of (temperature_K, pressure_GPa) tuples
        convergence: Dict with 'energy_std', 'forces_std', 'stress_std' thresholds
        timestep_fs: MD timestep in femtoseconds
        equilibration_steps: Number of equilibration steps per condition
        production_steps: Number of production steps per condition
        sample_interval: Steps between samples
        calculator_factory: Optional factory function(model_path, seed, device) -> Calculator
                          If None, uses NequIP compiled models
        assessor_class: Optional uncertainty assessor class. If None, uses MLPUncertainityAssessor

    Returns:
        True when sampling is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: SAMPLE (Iteration {iteration})")
    print(f"{'='*60}")

    # Lazy imports for GPU modules
    import torch
    from myhelper.mlp.active_learning import MLPUncertainityAssessor

    if assessor_class is None:
        assessor_class = MLPUncertainityAssessor

    output_dir = Path(base_dir) / 'npt_active_learning' / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = output_dir / 'uncertainty.db'
    candidates_path = output_dir / 'dft_candidates.xyz'

    # Check if already done
    if db_path.exists() and candidates_path.exists():
        db = connect(str(db_path))
        if len(db) > 0:
            print(f"Sampling already complete ({len(db)} samples), skipping...")
            return True

    # Load models
    built_dir = Path(base_dir) / 'built_models' / str(iteration)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\nLoading {len(seeds)} ensemble models on {device}...")
    calculators = []

    if calculator_factory is None:
        # Default: NequIP compiled models
        from nequip.ase import NequIPCalculator
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = NequIPCalculator.from_compiled_model(
                compile_path=str(model_path),
                device=device,
                chemical_species_to_atom_type_map=True,
            )
            calculators.append(calc)
            print(f"  Loaded: seed{seed}")
    else:
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = calculator_factory(model_path, seed, device)
            calculators.append(calc)
            print(f"  Loaded: seed{seed}")

    # Initialize assessor
    assessor = assessor_class(calculators, str(db_path))

    # Load starting structure
    atoms_initial = read(relaxed_structure_path)
    print(f"\nStarting structure: {len(atoms_initial)} atoms")

    # Thresholds
    energy_thr = convergence['energy_std']
    forces_thr = convergence['forces_std']
    stress_thr = convergence['stress_std']

    print(f"Thresholds: E<{energy_thr*1000:.1f}meV, F<{forces_thr*1000:.1f}meV/Å, S<{stress_thr*1000:.2f}meV/Å³")

    timestep = timestep_fs * units.fs
    total_samples = 0

    md_calculator = calculators[0]

    for i, (temperature, pressure) in enumerate(conditions):
        print(f"\n[{i+1}/{len(conditions)}] T={temperature}K, P={pressure}GPa")

        atoms = atoms_initial.copy()
        atoms = ensure_standard_cell(atoms)  # NPT requires lower triangular cell
        atoms.calc = md_calculator

        MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)
        pressure_eV_A3 = pressure * units.GPa

        # True NPT with Nosé-Hoover thermostat + Parrinello-Rahman barostat
        # Full cell tensor flexibility (mask=None) allows shear relaxation
        dyn = NPT(
            atoms,
            timestep=timestep,
            temperature_K=temperature,
            externalstress=pressure_eV_A3,
            ttime=25 * units.fs,       # Thermostat time constant
            pfactor=(75 * units.fs)**2 * 160 * units.GPa,  # Barostat factor (B*tau_p^2)
            mask=None,  # Full 6 DOF cell flexibility
        )

        # Equilibration
        print(f"  Equilibrating ({equilibration_steps} steps)...")
        dyn.run(equilibration_steps)

        # Production
        print(f"  Sampling ({production_steps} steps)...")
        condition_samples = 0

        for step in range(0, production_steps, sample_interval):
            dyn.run(sample_interval)

            current_atoms = atoms.copy()
            current_atoms.info['temperature'] = temperature
            current_atoms.info['pressure'] = pressure
            current_atoms.info['md_step'] = step + sample_interval
            current_atoms.info['volume_per_atom'] = atoms.get_volume() / len(atoms)

            assessor.run(current_atoms, energy=True, forces=True, stress=True)

            condition_samples += 1
            total_samples += 1

        vol = atoms.get_volume() / len(atoms)
        print(f"  Vol: {vol:.3f} Å³/atom, Samples: {condition_samples}")

    # Grade all entries and export uncertain structures
    assessor.grade(mode='db', ue=energy_thr, uf=forces_thr, us=stress_thr)

    candidates = []
    with connect(str(db_path)) as db:
        for row in db.select(is_uncertain=True):
            atoms = row.toatoms()
            atoms.info.update(row.key_value_pairs)
            candidates.append(atoms)

    total_uncertain = len(candidates)

    if candidates:
        candidates.sort(key=lambda a: a.info.get('forces_std', 0), reverse=True)
        write(str(candidates_path), candidates)

    print(f"\nTotal: {total_samples} samples, {total_uncertain} uncertain ({100*total_uncertain/total_samples:.1f}%)")
    print(f"Candidates saved to: {candidates_path}")

    return True


# =============================================================================
# STRAINED STRUCTURE SAMPLING
# =============================================================================

def generate_strain_matrices_for_sampling(
    strain_magnitudes: Optional[List[float]] = None,
    include_random: bool = True,
    include_tensile: bool = True,
    random_seed: int = 42,
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Generate strain matrices for elastic constants training.

    Args:
        strain_magnitudes: List of strain magnitudes (default: [-0.02, -0.01, -0.005, 0.005, 0.01, 0.02])
        include_random: Include random combined strains for generalization
        include_tensile: Include progressive uniaxial tension (failure path)
        random_seed: Seed for random strain generation

    Returns:
        Tuple of (strain_matrices, descriptions)
    """
    strains = []
    descriptions = []

    if strain_magnitudes is None:
        strain_magnitudes = [-0.02, -0.01, -0.005, 0.005, 0.01, 0.02]

    # 1. Uniaxial strains (ε11, ε22, ε33)
    for axis, name in enumerate(['x', 'y', 'z']):
        for mag in strain_magnitudes:
            strain = np.zeros((3, 3))
            strain[axis, axis] = mag
            strains.append(strain)
            descriptions.append(f"uniaxial_{name}_{mag:+.3f}")

    # 2. Shear strains (ε23, ε13, ε12)
    shear_indices = [(1, 2, 'yz'), (0, 2, 'xz'), (0, 1, 'xy')]
    for i, j, name in shear_indices:
        for mag in strain_magnitudes:
            strain = np.zeros((3, 3))
            strain[i, j] = strain[j, i] = mag
            strains.append(strain)
            descriptions.append(f"shear_{name}_{mag:+.3f}")

    # 3. Biaxial strains (useful for C12 determination)
    for mag in strain_magnitudes[::2]:  # Fewer samples
        strain = np.zeros((3, 3))
        strain[0, 0] = strain[1, 1] = mag
        strains.append(strain)
        descriptions.append(f"biaxial_xy_{mag:+.3f}")

    # 4. Hydrostatic strain (for bulk modulus)
    for mag in strain_magnitudes[::2]:
        strain = np.eye(3) * mag
        strains.append(strain)
        descriptions.append(f"hydrostatic_{mag:+.3f}")

    # 5. Random combined strains (for generalization)
    if include_random:
        np.random.seed(random_seed)
        for idx in range(16):
            # Random symmetric strain tensor - bias toward tension
            strain = np.random.uniform(-0.08, 0.20, (3, 3))
            strain = (strain + strain.T) / 2  # symmetrize
            strains.append(strain)
            descriptions.append(f"random_{idx:02d}")

    # 6. Progressive uniaxial tension (for failure path)
    if include_tensile:
        for axis, name in enumerate(['x', 'y', 'z']):
            for mag in [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:  # up to 20%
                strain = np.zeros((3, 3))
                strain[axis, axis] = mag
                strains.append(strain)
                descriptions.append(f"tensile_{name}_{mag:+.2f}")

    return strains, descriptions


def apply_strain(atoms: Atoms, strain_matrix: np.ndarray) -> Atoms:
    """
    Apply strain matrix to atomic structure.

    For small strains, the deformation gradient F = I + ε.
    Cell transforms as: new_cell = cell @ F (for symmetric ε).

    Args:
        atoms: ASE Atoms object
        strain_matrix: 3x3 strain tensor

    Returns:
        New Atoms object with applied strain
    """
    atoms_strained = atoms.copy()
    cell = atoms.get_cell().array

    F = np.eye(3) + strain_matrix
    new_cell = cell @ F

    atoms_strained.set_cell(new_cell, scale_atoms=True)
    return atoms_strained


def equilibrate_strained_structure(
    atoms: Atoms,
    calc: 'Calculator',
    temperature: float,
    n_steps: int = 300,
    dt: float = 1.0,
) -> Atoms:
    """
    Equilibrate structure at temperature with NPT to relax internal stresses.

    Uses Inhomogeneous_NPTBerendsen for anisotropic cell relaxation.

    Args:
        atoms: ASE Atoms object
        calc: ASE Calculator
        temperature: Temperature in Kelvin
        n_steps: Number of equilibration steps
        dt: Timestep in femtoseconds

    Returns:
        Equilibrated Atoms object
    """
    atoms_eq = atoms.copy()
    atoms_eq.calc = calc

    MaxwellBoltzmannDistribution(atoms_eq, temperature_K=temperature)

    dyn = Inhomogeneous_NPTBerendsen(
        atoms_eq,
        timestep=dt * units.fs,
        temperature_K=temperature,
        pressure_au=0.0,
        taut=100 * units.fs,
        taup=100 * units.fs,
        compressibility_au=2e-4 / units.GPa,
        mask=(1, 1, 1)
    )

    dyn.run(n_steps)
    return atoms_eq


def sample_strained_nvt(
    atoms: Atoms,
    calc: 'Calculator',
    temperature: float,
    assessor: 'MLPUncertainityAssessor',
    convergence: Dict[str, float],
    n_samples: int = 10,
    sample_interval: int = 20,
    dt: float = 1.0,
) -> List[Atoms]:
    """
    Run NVT MD at fixed (strained) cell and collect uncertain structures.

    Uses Langevin thermostat to maintain temperature while keeping cell fixed.
    This samples configurations under stress, important for elastic constants.

    Args:
        atoms: ASE Atoms object with strained cell
        calc: ASE Calculator for MD
        temperature: Temperature in Kelvin
        assessor: Uncertainty assessor instance
        convergence: Dict with uncertainty thresholds
        n_samples: Number of samples to collect
        sample_interval: MD steps between samples
        dt: Timestep in femtoseconds

    Returns:
        List of uncertain structures
    """
    atoms_run = atoms.copy()
    atoms_run.calc = calc

    MaxwellBoltzmannDistribution(atoms_run, temperature_K=temperature)

    # Langevin NVT - keeps cell FIXED (crucial for stress measurement)
    dyn = Langevin(
        atoms_run,
        timestep=dt * units.fs,
        temperature_K=temperature,
        friction=0.01 / units.fs
    )

    # Brief thermalization
    dyn.run(50)

    energy_thr = convergence['energy_std']
    forces_thr = convergence['forces_std']
    stress_thr = convergence['stress_std']

    uncertain_structures = []

    for _ in range(n_samples):
        dyn.run(sample_interval)

        current_atoms = atoms_run.copy()
        result = assessor.run(current_atoms, energy=True, forces=True, stress=True)

        is_uncertain = (
            (result['energy_std'] is not None and result['energy_std'] > energy_thr) or
            (result['forces_std'] is not None and result['forces_std'] > forces_thr) or
            (result['stress_std'] is not None and result['stress_std'] > stress_thr)
        )

        if is_uncertain:
            current_atoms.info['energy_std'] = result['energy_std']
            current_atoms.info['forces_std'] = result['forces_std']
            current_atoms.info['stress_std'] = result['stress_std']
            current_atoms.info['db_row_id'] = result['row_id']
            uncertain_structures.append(current_atoms)

    return uncertain_structures


def run_strained_sampling(
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    relaxed_structure_path: str,
    temperatures: List[int],
    convergence: Dict[str, float],
    timestep_fs: float = 1.0,
    equilibration_steps: int = 300,
    samples_per_strain: int = 5,
    sample_interval: int = 20,
    strain_magnitudes: Optional[List[float]] = None,
    include_random_strains: bool = True,
    include_tensile_strains: bool = True,
    calculator_factory: Optional[Callable[[Path, int, str], 'Calculator']] = None,
    assessor_class: Optional[type] = None,
) -> bool:
    """
    Run strained structure sampling for elastic constants training.

    Applies various strains at different temperatures and collects
    high-uncertainty structures for DFT calculations.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        seeds: Model seeds to use
        relaxed_structure_path: Path to relaxed starting structure
        temperatures: Temperatures to sample at (K)
        convergence: Uncertainty thresholds (energy_std, forces_std, stress_std)
        timestep_fs: MD timestep in fs
        equilibration_steps: Steps for NPT equilibration before strained sampling
        samples_per_strain: Number of samples to collect per strain configuration
        sample_interval: MD steps between samples
        strain_magnitudes: Custom strain magnitudes (default: standard set)
        include_random_strains: Include random combined strains
        include_tensile_strains: Include progressive tensile strains
        calculator_factory: Optional factory for creating calculators
        assessor_class: Optional uncertainty assessor class

    Returns:
        True when sampling is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: STRAINED SAMPLING (Iteration {iteration})")
    print(f"{'='*60}")

    # Lazy imports for GPU modules
    import torch
    from myhelper.mlp.active_learning import MLPUncertainityAssessor

    if assessor_class is None:
        assessor_class = MLPUncertainityAssessor

    output_dir = Path(base_dir) / 'strained_sampling' / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = output_dir / 'uncertainty.db'
    candidates_path = output_dir / 'dft_candidates.xyz'

    # Check if already done
    if db_path.exists() and candidates_path.exists():
        db = connect(str(db_path))
        if len(db) > 0:
            print(f"Strained sampling already complete ({len(db)} samples), skipping...")
            return True

    # Load models
    built_dir = Path(base_dir) / 'built_models' / str(iteration)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\nLoading {len(seeds)} ensemble models on {device}...")
    calculators = []

    if calculator_factory is None:
        from nequip.ase import NequIPCalculator
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = NequIPCalculator.from_compiled_model(
                compile_path=str(model_path),
                device=device,
                chemical_species_to_atom_type_map=True,
            )
            calculators.append(calc)
            print(f"  Loaded: seed{seed}")
    else:
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = calculator_factory(model_path, seed, device)
            calculators.append(calc)
            print(f"  Loaded: seed{seed}")

    # Initialize assessor
    assessor = assessor_class(calculators, str(db_path))

    # Load starting structure
    atoms_initial = read(relaxed_structure_path)
    atoms_initial = ensure_standard_cell(atoms_initial)
    print(f"\nStarting structure: {len(atoms_initial)} atoms")

    # Generate strains
    strain_matrices, strain_descriptions = generate_strain_matrices_for_sampling(
        strain_magnitudes=strain_magnitudes,
        include_random=include_random_strains,
        include_tensile=include_tensile_strains,
    )
    print(f"Generated {len(strain_matrices)} strain configurations")
    print(f"Temperatures: {temperatures} K")
    print(f"Total configurations: {len(strain_matrices) * len(temperatures)}")

    print(f"\nThresholds: E<{convergence['energy_std']*1000:.1f}meV, "
          f"F<{convergence['forces_std']*1000:.1f}meV/Å, "
          f"S<{convergence['stress_std']*1000:.2f}meV/Å³")

    md_calculator = calculators[0]
    all_candidates = []
    total_samples = 0
    total_uncertain = 0

    for temp in temperatures:
        print(f"\n--- Temperature: {temp} K ---")

        # First equilibrate the unstrained structure at this temperature
        print(f"  Equilibrating reference structure...")
        atoms_ref = atoms_initial.copy()
        atoms_ref.calc = md_calculator
        atoms_ref = equilibrate_strained_structure(
            atoms_ref, md_calculator, temp,
            n_steps=equilibration_steps, dt=timestep_fs
        )

        for strain_idx, (strain_matrix, desc) in enumerate(zip(strain_matrices, strain_descriptions)):
            # Apply strain to equilibrated structure
            atoms_strained = apply_strain(atoms_ref, strain_matrix)
            atoms_strained.calc = md_calculator

            # Sample at fixed strained cell (NVT)
            uncertain = sample_strained_nvt(
                atoms_strained, md_calculator, temp, assessor, convergence,
                n_samples=samples_per_strain,
                sample_interval=sample_interval,
                dt=timestep_fs
            )

            # Add metadata
            for atoms in uncertain:
                atoms.info['temperature'] = temp
                atoms.info['strain_type'] = desc
                atoms.info['strain_matrix'] = strain_matrix.tolist()

            all_candidates.extend(uncertain)
            total_samples += samples_per_strain
            total_uncertain += len(uncertain)

            if strain_idx % 12 == 0:
                print(f"  [{strain_idx+1}/{len(strain_matrices)}] {desc}: "
                      f"{len(uncertain)}/{samples_per_strain} uncertain")

        print(f"  T={temp}K complete: {total_uncertain} uncertain so far")

    # Export candidates
    if all_candidates:
        all_candidates.sort(key=lambda a: a.info.get('forces_std', 0), reverse=True)
        write(str(candidates_path), all_candidates)

    print(f"\nTotal: {total_samples} samples, {total_uncertain} uncertain "
          f"({100*total_uncertain/max(1, total_samples):.1f}%)")
    print(f"Candidates saved to: {candidates_path}")

    # Grade all entries
    energy_thr = convergence['energy_std']
    forces_thr = convergence['forces_std']
    stress_thr = convergence['stress_std']
    assessor.grade(mode='db', ue=energy_thr, uf=forces_thr, us=stress_thr)

    return True
