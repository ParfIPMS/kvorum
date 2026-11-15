"""
Dataset Merger Module

Combines new DFT data with existing dataset for next iteration.
Supports various input formats and ensures clean output for MLIP training.

Two modes:

- **Legacy single-file (default, backward compatible):** when ``split_fractions``
  is None, a single combined ``dataset.xyz`` (``output_filename``) is written by
  concatenating the previous dataset with the new DFT frames, optionally shuffled.
  This reproduces the pre-sync behaviour exactly.

- **Persistent train/val/test splits:** when ``split_fractions`` is provided
  (e.g. ``{'train': 0.85, 'val': 0.10, 'test': 0.05}``), the merge writes three
  files — ``train.xyz`` / ``val.xyz`` / ``test.xyz`` — plus a combined
  ``dataset.xyz`` for backward-compatible analysis tooling. Each frame is
  deterministically assigned to a split via a structure hash (stable across atom
  reorderings and tiny numerical noise), so a frame that landed in ``test.xyz`` at
  iteration N stays in ``test.xyz`` at N+1, N+2, .... This makes warm-starting
  (loading iter N-1 weights into iter N training) honest: weights never see
  test-set frames as training gradients in any iteration.

  The merger reads the previous iteration's persistent splits if present; if only
  the legacy ``dataset.xyz`` exists it **bootstraps** by re-hashing every frame into
  a split. Duplicate frames (same hash, already in any split) are skipped.
"""

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional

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


def structure_hash(atoms: Atoms) -> str:
    """Deterministic hash of an atomic configuration.

    Hashes (sorted atomic numbers + positions + cell) at 6-decimal
    precision so floating-point round-off doesn't perturb the hash.
    Sorting by atomic number first removes ordering ambiguity (the
    same physical structure with atoms in a different order yields
    the same hash).
    """
    numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions()
    cell = np.asarray(atoms.get_cell())

    # Sort by (Z, x, y, z) for canonical ordering. Round positions to
    # 6 decimals to make hashing robust against float jitter.
    pos_rounded = np.round(positions, 6)
    order = np.lexsort((
        pos_rounded[:, 2],
        pos_rounded[:, 1],
        pos_rounded[:, 0],
        numbers,
    ))
    h = hashlib.sha1()
    h.update(numbers[order].tobytes())
    h.update(pos_rounded[order].tobytes())
    h.update(np.round(cell, 6).tobytes())
    return h.hexdigest()


def assign_split(struct_hash: str, fractions: Dict[str, float]) -> str:
    """Map a structure hash to one of the splits, deterministically.

    Uses the first 8 hex chars of the hash as an integer in [0, 2^32),
    normalizes to [0, 1), then assigns to a bucket according to the
    given cumulative fractions. Same input → same split, forever.
    """
    keys = list(fractions.keys())
    cum = 0.0
    bucket_for = []
    for k in keys:
        cum += fractions[k]
        bucket_for.append((cum, k))
    # Numerical guard: ensure the last cumulative fraction is exactly 1.0
    # so any tiny float overshoot doesn't drop a frame.
    if abs(cum - 1.0) > 1e-6:
        raise ValueError(
            f"split fractions must sum to 1.0, got {cum}: {fractions}"
        )
    bucket_for[-1] = (1.0, keys[-1])

    score = int(struct_hash[:8], 16) / 0x1_0000_0000
    for upper, k in bucket_for:
        if score < upper:
            return k
    return keys[-1]  # numerical fallback


def _read_xyz_safe(path: Path) -> List[Atoms]:
    """Read every frame from an xyz file, returning [] if it does not exist."""
    if not path.exists():
        return []
    return read(str(path), index=':')


def _read_new_structures(
    dft_dir: Path,
    dft_pattern: str,
    dft_reader: Optional[Callable[[Path], List[Atoms]]],
) -> List[Atoms]:
    """Load new DFT frames from ``dft_dir`` matching ``dft_pattern``."""
    dft_files = sorted(dft_dir.glob(dft_pattern))
    new_structures: List[Atoms] = []

    if dft_reader is not None:
        for dft_file in dft_files:
            try:
                new_structures.extend(dft_reader(dft_file))
            except Exception as e:
                print(f"  Warning: Failed to read {dft_file.name}: {e}")
    else:
        for dft_file in dft_files:
            try:
                new_structures.append(read(str(dft_file)))
            except Exception as e:
                print(f"  Warning: Failed to read {dft_file.name}: {e}")

    return new_structures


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
    split_fractions: Optional[Dict[str, float]] = None,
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
        output_filename: Name for the merged (combined) dataset file
        output_format: Output format (default: 'extxyz')
        shuffle: Whether to shuffle the combined dataset (legacy mode only)
        random_seed: Random seed for shuffling (for reproducibility)
        cleaner_func: Custom function to clean atoms (default: clean_atoms_for_mlip)
        dft_reader: Custom function to read DFT outputs. Takes Path, returns List[Atoms].
                   If None, uses ase.io.read for each file.
        split_fractions: When provided (e.g. {'train': .85, 'val': .10, 'test': .05}),
                   switches to persistent train/val/test splits: writes
                   ``train.xyz`` / ``val.xyz`` / ``test.xyz`` (deterministic
                   structure-hash assignment, fixed for life) plus a combined
                   ``output_filename`` for backward-compatible tooling. Must sum to
                   1.0. When None (default), stays in legacy single-file mode.

    Returns:
        True when merge is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: MERGE (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    dft_dir = base_dir / dft_subdir / str(iteration)
    dataset_dir = base_dir / dataset_subdir / str(iteration + 1)
    prev_dir = base_dir / dataset_subdir / str(iteration)

    cleaner = cleaner_func or clean_atoms_for_mlip

    # ------------------------------------------------------------------ #
    # Persistent-split mode
    # ------------------------------------------------------------------ #
    if split_fractions is not None:
        return _run_merge_persistent(
            dft_dir=dft_dir,
            dataset_dir=dataset_dir,
            prev_dir=prev_dir,
            dft_pattern=dft_pattern,
            output_filename=output_filename,
            output_format=output_format,
            cleaner=cleaner,
            dft_reader=dft_reader,
            split_fractions=split_fractions,
            iteration=iteration,
        )

    # ------------------------------------------------------------------ #
    # Legacy single-file mode (backward compatible)
    # ------------------------------------------------------------------ #
    # Check if already done
    output_path = dataset_dir / output_filename
    if output_path.exists():
        existing = read(str(output_path), index=':')
        print(f"Dataset already exists ({len(existing)} structures), skipping...")
        return True

    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Load previous dataset
    prev_dataset_path = prev_dir / output_filename
    if prev_dataset_path.exists():
        prev_dataset = read(str(prev_dataset_path), index=':')
        print(f"Previous dataset: {len(prev_dataset)} structures")
    else:
        prev_dataset = []
        print("No previous dataset found, starting fresh")

    # Load new DFT results
    new_structures = _read_new_structures(dft_dir, dft_pattern, dft_reader)
    print(f"New structures from DFT: {len(new_structures)}")

    if len(new_structures) == 0:
        print("ERROR: No new structures loaded from DFT outputs")
        return False

    # Combine and clean
    combined = prev_dataset + new_structures
    combined = [cleaner(a) for a in combined]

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


def _run_merge_persistent(
    dft_dir: Path,
    dataset_dir: Path,
    prev_dir: Path,
    dft_pattern: str,
    output_filename: str,
    output_format: str,
    cleaner: Callable[[Atoms], Atoms],
    dft_reader: Optional[Callable[[Path], List[Atoms]]],
    split_fractions: Dict[str, float],
    iteration: int,
) -> bool:
    """Merge into persistent train/val/test splits (see ``run_merge``)."""
    print(f"Split fractions: {split_fractions}")

    train_out = dataset_dir / 'train.xyz'
    val_out = dataset_dir / 'val.xyz'
    test_out = dataset_dir / 'test.xyz'
    combined_out = dataset_dir / output_filename

    # Skip if outputs already exist (resume after partial run).
    if train_out.exists() and val_out.exists() and test_out.exists():
        n_train = len(_read_xyz_safe(train_out))
        n_val = len(_read_xyz_safe(val_out))
        n_test = len(_read_xyz_safe(test_out))
        print(f"Persistent splits already exist: "
              f"train={n_train}, val={n_val}, test={n_test} — skipping.")
        return True

    dataset_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load existing splits (preferred) or bootstrap from single dataset ----
    prev_train = _read_xyz_safe(prev_dir / 'train.xyz')
    prev_val = _read_xyz_safe(prev_dir / 'val.xyz')
    prev_test = _read_xyz_safe(prev_dir / 'test.xyz')

    have_persistent_splits = bool(prev_train or prev_val or prev_test)
    if have_persistent_splits:
        print(f"Found previous persistent splits in {prev_dir}: "
              f"train={len(prev_train)}, val={len(prev_val)}, "
              f"test={len(prev_test)}")
    else:
        # Bootstrap: hash every frame in the legacy single-file dataset and
        # assign to splits deterministically. Future iterations will find the
        # persistent splits and skip this branch.
        legacy_dataset = _read_xyz_safe(prev_dir / output_filename)
        print(f"No persistent splits in {prev_dir}; bootstrapping from "
              f"legacy {output_filename} ({len(legacy_dataset)} frames).")
        prev_train, prev_val, prev_test = [], [], []
        for atoms in legacy_dataset:
            split = assign_split(structure_hash(atoms), split_fractions)
            if split == 'train':
                prev_train.append(atoms)
            elif split == 'val':
                prev_val.append(atoms)
            else:
                prev_test.append(atoms)
        print(f"Bootstrap split: train={len(prev_train)}, "
              f"val={len(prev_val)}, test={len(prev_test)}")

    # Track existing hashes per split — we'll skip duplicates if any frame
    # happens to recur (e.g. from re-MERGE with stale DFT output).
    seen_hashes = {
        structure_hash(a) for a in (prev_train + prev_val + prev_test)
    }

    # ---- Load new DFT results and split deterministically ----
    new_atoms_list = _read_new_structures(dft_dir, dft_pattern, dft_reader)
    print(f"New structures from DFT: {len(new_atoms_list)}")
    if not new_atoms_list:
        print("ERROR: No new structures loaded from DFT outputs")
        return False

    new_train, new_val, new_test = [], [], []
    n_dup = 0
    n_bad = 0  # frames missing energy/forces/stress (e.g. unconverged SCF)
    for atoms in new_atoms_list:
        clean = cleaner(atoms)
        res = clean.calc.results if clean.calc is not None else {}
        if any(res.get(k) is None for k in ('energy', 'forces', 'stress')):
            n_bad += 1
            continue
        h = structure_hash(clean)
        if h in seen_hashes:
            n_dup += 1
            continue
        seen_hashes.add(h)
        split = assign_split(h, split_fractions)
        if split == 'train':
            new_train.append(clean)
        elif split == 'val':
            new_val.append(clean)
        else:
            new_test.append(clean)

    if n_dup:
        print(f"  Skipped {n_dup} duplicate frame(s) (already present in dataset)")
    if n_bad:
        print(f"  Skipped {n_bad} frame(s) without energy/forces/stress")
    print(f"New frames assigned: train={len(new_train)}, "
          f"val={len(new_val)}, test={len(new_test)}")

    # ---- Concatenate and clean previous frames as well (in case any are
    # missing the SinglePointCalculator wrapper) ----
    train_all = [cleaner(a) for a in prev_train] + new_train
    val_all = [cleaner(a) for a in prev_val] + new_val
    test_all = [cleaner(a) for a in prev_test] + new_test

    # ---- Write splits ----
    write(str(train_out), train_all, format=output_format)
    write(str(val_out), val_all, format=output_format)
    write(str(test_out), test_all, format=output_format)

    # Backward-compat: also write a single combined dataset so legacy tooling
    # (notebooks, audit scripts) keeps working. Order is train + val + test;
    # not shuffled (deterministic for diff/audit purposes), but downstream
    # consumers should treat it as orderless.
    combined = train_all + val_all + test_all
    write(str(combined_out), combined, format=output_format)

    print(f"\nDataset for iteration {iteration + 1}:")
    print(f"  train: {len(train_all)} structures → {train_out.name}")
    print(f"  val:   {len(val_all)} structures → {val_out.name}")
    print(f"  test:  {len(test_all)} structures → {test_out.name}")
    print(f"  total: {len(combined)} structures (also in {combined_out.name})")

    return True
