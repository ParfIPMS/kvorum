"""
Dataset Merger Module

Combines new DFT data with existing dataset for next iteration.
Supports various input formats and ensures clean output for MLIP training.
"""

from pathlib import Path
from typing import Callable, List, Optional, Union

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


def clean_atoms_for_mlip(atoms: Atoms) -> Atoms:
    """
    Create clean Atoms with only energy, forces, stress for MLIP training.

    Extracts properties from calculator results or atoms.info/arrays
    and creates a minimal Atoms object suitable for training.

    Args:
        atoms: ASE Atoms object with DFT results

    Returns:
        Clean Atoms object with SinglePointCalculator
    """
    results = {}
    if atoms.calc is not None and hasattr(atoms.calc, 'results'):
        results = atoms.calc.results

    # Try calculator results first, then info/arrays
    energy = results.get('energy')
    if energy is None:
        energy = atoms.info.get('energy')

    forces = results.get('forces')
    if forces is None:
        forces = atoms.arrays.get('forces')

    stress = results.get('stress')
    if stress is None:
        stress = atoms.info.get('stress')

    clean = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )

    calc = SinglePointCalculator(
        clean,
        energy=float(energy) if energy is not None else None,
        forces=np.array(forces) if forces is not None else None,
        stress=np.array(stress) if stress is not None else None,
    )
    clean.calc = calc
    return clean


def run_merge(
    base_dir: Path,
    iteration: int,
    dft_subdir: str = 'qe',
    dataset_subdir: str = 'dataset',
    dft_pattern: str = '*.pwo',
    output_filename: str = 'dataset.xyz',
    output_format: str = 'extxyz',
    shuffle: bool = True,
    random_seed: Optional[int] = None,
    cleaner_func: Optional[Callable[[Atoms], Atoms]] = None,
    dft_reader: Optional[Callable[[Path], List[Atoms]]] = None,
) -> bool:
    """
    Merge new DFT data with existing dataset.

    Creates dataset for iteration+1.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        dft_subdir: Subdirectory containing DFT outputs
        dataset_subdir: Subdirectory for datasets
        dft_pattern: Glob pattern for DFT output files
        output_filename: Name for the merged dataset file
        output_format: Output format (default: 'extxyz')
        shuffle: Whether to shuffle the combined dataset
        random_seed: Random seed for shuffling (for reproducibility)
        cleaner_func: Custom function to clean atoms (default: clean_atoms_for_mlip)
        dft_reader: Custom function to read DFT outputs. Takes Path, returns List[Atoms].
                   If None, uses ase.io.read for each file.

    Returns:
        True when merge is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: MERGE (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    dft_dir = base_dir / dft_subdir / str(iteration)
    dataset_dir = base_dir / dataset_subdir / str(iteration + 1)

    # Check if already done
    output_path = dataset_dir / output_filename
    if output_path.exists():
        existing = read(str(output_path), index=':')
        print(f"Dataset already exists ({len(existing)} structures), skipping...")
        return True

    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Load previous dataset
    prev_dataset_path = base_dir / dataset_subdir / str(iteration) / output_filename
    if prev_dataset_path.exists():
        prev_dataset = read(str(prev_dataset_path), index=':')
        print(f"Previous dataset: {len(prev_dataset)} structures")
    else:
        prev_dataset = []
        print("No previous dataset found, starting fresh")

    # Load new DFT results
    dft_files = sorted(dft_dir.glob(dft_pattern))
    new_structures = []

    if dft_reader is not None:
        # Use custom reader
        for dft_file in dft_files:
            try:
                structures = dft_reader(dft_file)
                new_structures.extend(structures)
            except Exception as e:
                print(f"  Warning: Failed to read {dft_file.name}: {e}")
    else:
        # Default: read each file with ASE
        for dft_file in dft_files:
            try:
                atoms = read(str(dft_file))
                new_structures.append(atoms)
            except Exception as e:
                print(f"  Warning: Failed to read {dft_file.name}: {e}")

    print(f"New structures from DFT: {len(new_structures)}")

    if len(new_structures) == 0:
        print("ERROR: No new structures loaded from DFT outputs")
        return False

    # Use default or custom cleaner
    if cleaner_func is None:
        cleaner_func = clean_atoms_for_mlip

    # Combine and clean
    combined = prev_dataset + new_structures
    combined = [cleaner_func(a) for a in combined]

    # Shuffle
    if shuffle:
        if random_seed is not None:
            np.random.seed(random_seed)
        np.random.shuffle(combined)

    # Save
    write(str(output_path), combined, format=output_format)

    print(f"\nCombined dataset: {len(combined)} structures")
    print(f"Saved to: {output_path}")

    return True
