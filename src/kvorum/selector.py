"""
Candidate Selection Module

Selects high-uncertainty structures for DFT calculations.
Uses top N by forces_std (proven most effective).

Filters out unphysical structures (melted/gaseous) based on:
- Volume per atom deviation from reference
- Minimum nearest-neighbor distance
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from ase import Atoms
from ase.db import connect
from ase.io import read
from ase.neighborlist import neighbor_list


def get_min_distance(atoms: Atoms) -> float:
    """
    Get minimum interatomic distance in the structure.

    Args:
        atoms: ASE Atoms object

    Returns:
        Minimum distance between any two atoms in Angstroms
    """
    if len(atoms) < 2:
        return float('inf')
    # Get all distances using neighbor list with large cutoff
    i, j, d = neighbor_list('ijd', atoms, cutoff=5.0)
    if len(d) == 0:
        # No neighbors within 5 Å - structure is very sparse
        return float('inf')
    return float(np.min(d))


def is_physical_structure(
    atoms: Atoms,
    ref_volume_per_atom: float,
    max_volume_deviation: float = 0.5,
    min_nearest_neighbor: float = 1.5,
) -> Tuple[bool, str]:
    """
    Check if structure is physically reasonable (solid-like).

    Args:
        atoms: Structure to check
        ref_volume_per_atom: Reference volume per atom from relaxed structure (Å³)
        max_volume_deviation: Maximum fractional deviation from reference (e.g., 0.5 = ±50%)
        min_nearest_neighbor: Minimum allowed nearest-neighbor distance (Å)

    Returns:
        (is_valid, reason) - True if physical, False with reason if not
    """
    vol_per_atom = atoms.get_volume() / len(atoms)

    # Check volume deviation
    vol_ratio = vol_per_atom / ref_volume_per_atom
    if vol_ratio > (1 + max_volume_deviation):
        return False, f"volume too large ({vol_ratio:.2f}x reference)"
    if vol_ratio < (1 - max_volume_deviation):
        return False, f"volume too small ({vol_ratio:.2f}x reference)"

    # Check minimum distance (atoms too close = unphysical overlap)
    min_dist = get_min_distance(atoms)
    if min_dist < min_nearest_neighbor:
        return False, f"atoms too close (min dist = {min_dist:.2f} Å)"

    return True, "ok"


def _collect_from_db(
    db_path: Path,
    ref_volume_per_atom: float,
    max_volume_deviation: float,
    min_nearest_neighbor: float,
    source_name: str = "npt",
) -> Tuple[Dict, int, Dict]:
    """
    Collect and filter structures from a database.

    Args:
        db_path: Path to ASE database
        ref_volume_per_atom: Reference volume per atom
        max_volume_deviation: Maximum volume deviation fraction
        min_nearest_neighbor: Minimum nearest neighbor distance
        source_name: Name for this data source

    Returns:
        (data_dict, rejected_count, rejection_reasons)
    """
    if not db_path.exists():
        return defaultdict(list), 0, {}

    db = connect(str(db_path))
    data = defaultdict(list)
    rejected_count = 0
    rejection_reasons = defaultdict(int)

    for row in db.select():
        atoms = row.toatoms()

        is_physical, reason = is_physical_structure(
            atoms,
            ref_volume_per_atom,
            max_volume_deviation,
            min_nearest_neighbor,
        )

        if not is_physical:
            rejected_count += 1
            rejection_reasons[reason] += 1
            continue

        data['energy_std'].append(row.get('energy_std'))
        data['forces_std'].append(row.get('forces_std'))
        data['stress_std'].append(row.get('stress_std'))
        data['row_id'].append(row.id)
        data['volume_per_atom'].append(atoms.get_volume() / len(atoms))
        data['source'].append(source_name)
        data['db_path'].append(str(db_path))

    return data, rejected_count, rejection_reasons


def run_selection(
    base_dir: Path,
    iteration: int,
    n_candidates: int = 20,
    ref_volume_per_atom: Optional[float] = None,
    max_volume_deviation: float = 0.5,
    min_nearest_neighbor: float = 1.5,
    relaxed_structure_path: Optional[str] = None,
    include_strained: bool = True,
    npt_subdir: str = 'npt_active_learning',
    strained_subdir: str = 'strained_sampling',
) -> bool:
    """
    Select high-uncertainty structures for DFT.

    Uses top N by forces_std - proven to work better than diverse selection.
    Filters out unphysical structures (melted/gaseous/exploded cells).
    Combines candidates from both NPT and strained sampling.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        n_candidates: Number of structures to select
        ref_volume_per_atom: Reference volume per atom (Å³). If None, computed from relaxed_structure_path
        max_volume_deviation: Maximum fractional deviation from reference volume (default 0.5 = ±50%)
        min_nearest_neighbor: Minimum allowed nearest-neighbor distance (Å, default 1.5)
        relaxed_structure_path: Path to relaxed reference structure (used if ref_volume_per_atom is None)
        include_strained: If True, also include candidates from strained sampling
        npt_subdir: Subdirectory name for NPT sampling results
        strained_subdir: Subdirectory name for strained sampling results

    Returns:
        True when selection is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: SELECT (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    npt_dir = base_dir / npt_subdir / str(iteration)
    strained_dir = base_dir / strained_subdir / str(iteration)

    selection_file = npt_dir / 'selected_ids.json'
    data_file = npt_dir / 'uncertainty_data.json'

    # Check if already done
    if selection_file.exists():
        with open(selection_file) as f:
            existing = json.load(f)
        print(f"Selection already exists ({len(existing)} structures), skipping...")
        return True

    # Get reference volume per atom
    if ref_volume_per_atom is None:
        if relaxed_structure_path is None:
            print("ERROR: Either ref_volume_per_atom or relaxed_structure_path must be provided")
            return False
        ref_atoms = read(relaxed_structure_path)
        ref_volume_per_atom = ref_atoms.get_volume() / len(ref_atoms)

    print(f"\nPhysicality filters:")
    print(f"  Reference volume: {ref_volume_per_atom:.3f} Å³/atom")
    print(f"  Volume range: {ref_volume_per_atom*(1-max_volume_deviation):.3f} - {ref_volume_per_atom*(1+max_volume_deviation):.3f} Å³/atom")
    print(f"  Min nearest-neighbor: {min_nearest_neighbor:.2f} Å")

    # Collect from NPT sampling
    npt_db = npt_dir / 'uncertainty.db'
    if not npt_db.exists():
        print(f"ERROR: NPT database not found: {npt_db}")
        return False

    data_npt, rejected_npt, reasons_npt = _collect_from_db(
        npt_db, ref_volume_per_atom, max_volume_deviation, min_nearest_neighbor, "npt"
    )

    print(f"\nNPT sampling:")
    print(f"  Accepted: {len(data_npt['row_id'])}, Rejected: {rejected_npt}")

    # Collect from strained sampling (if exists and enabled)
    data_strained = defaultdict(list)
    rejected_strained = 0
    reasons_strained = {}

    strained_db = strained_dir / 'uncertainty.db'
    if include_strained and strained_db.exists():
        data_strained, rejected_strained, reasons_strained = _collect_from_db(
            strained_db, ref_volume_per_atom, max_volume_deviation, min_nearest_neighbor, "strained"
        )
        print(f"\nStrained sampling:")
        print(f"  Accepted: {len(data_strained['row_id'])}, Rejected: {rejected_strained}")
    elif include_strained:
        print(f"\nStrained sampling: not available (no database found)")

    # Combine data
    data = defaultdict(list)
    for key in ['energy_std', 'forces_std', 'stress_std', 'row_id', 'volume_per_atom', 'source', 'db_path']:
        data[key] = list(data_npt.get(key, [])) + list(data_strained.get(key, []))

    total_rejected = rejected_npt + rejected_strained
    all_reasons = defaultdict(int)
    for r, c in reasons_npt.items():
        all_reasons[r] += c
    for r, c in reasons_strained.items():
        all_reasons[r] += c

    print(f"\nCombined filtering results:")
    print(f"  Total accepted: {len(data['row_id'])}")
    print(f"  Total rejected: {total_rejected}")
    if all_reasons:
        for reason, count in sorted(all_reasons.items(), key=lambda x: -x[1]):
            print(f"    - {reason}: {count}")

    if len(data['row_id']) == 0:
        print("\nERROR: No physical structures remaining after filtering!")
        return False

    for key in data:
        data[key] = np.array(data[key])

    # Select top N by forces_std from physical structures
    sorted_indices = np.argsort(data['forces_std'])[::-1]
    n_to_select = min(n_candidates, len(sorted_indices))

    # Build selection info (need both row_id and source/db_path for extraction)
    selected = []
    for idx in sorted_indices[:n_to_select]:
        selected.append({
            'row_id': int(data['row_id'][idx]),
            'source': str(data['source'][idx]),
            'db_path': str(data['db_path'][idx]),
            'forces_std': float(data['forces_std'][idx]),
        })

    print(f"\nSelected {len(selected)} structures by highest forces_std:")
    print(f"{'Rank':<6}{'Source':<10}{'Row ID':<10}{'F_std (meV/Å)':<16}{'Vol/atom (Å³)':<15}")
    print("-" * 60)

    for rank, idx in enumerate(sorted_indices[:n_to_select], 1):
        print(f"{rank:<6}{data['source'][idx]:<10}{data['row_id'][idx]:<10}"
              f"{data['forces_std'][idx]*1000:<16.2f}"
              f"{data['volume_per_atom'][idx]:<15.3f}")

    # Count by source
    npt_count = sum(1 for s in selected if s['source'] == 'npt')
    strained_count = sum(1 for s in selected if s['source'] == 'strained')
    print(f"\nSelection breakdown: {npt_count} NPT, {strained_count} strained")

    # Save selection (now includes source info)
    with open(selection_file, 'w') as f:
        json.dump(selected, f, indent=2)

    # Save full data dict for later analysis
    data_serializable = {k: v.tolist() for k, v in data.items()}
    data_serializable['_filter_stats'] = {
        'total_accepted': len(data['row_id']),
        'total_rejected': total_rejected,
        'rejection_reasons': dict(all_reasons),
        'ref_volume_per_atom': ref_volume_per_atom,
        'max_volume_deviation': max_volume_deviation,
        'min_nearest_neighbor': min_nearest_neighbor,
        'npt_accepted': len(data_npt['row_id']),
        'strained_accepted': len(data_strained['row_id']),
    }
    with open(data_file, 'w') as f:
        json.dump(data_serializable, f, indent=2)

    print(f"\nSelection saved to: {selection_file}")
    print(f"Data saved to: {data_file}")

    return True
