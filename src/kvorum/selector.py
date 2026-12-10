"""
Candidate Selection Module

Selects high-uncertainty structures for DFT calculations.
Supports two selection strategies:

1. Uncertainty-based: Top N by forces uncertainty (original approach)
2. Hybrid: Combines uncertainty-based with strain-stratified selection

The hybrid approach addresses a blind spot in query-by-committee active learning:
if all ensemble models make the same systematic error (e.g., for c-axis strained
configurations), the uncertainty is low and these structures are never selected.
Strain-stratified selection ensures coverage of critical strain regions.

Post-selection diversity filtering (optional):
- SOAP-based farthest-point sampling balances uncertainty with structural diversity
- Min-distance filter rejects candidates too close to existing training data

Filters out unphysical structures (melted/gaseous) based on:
- Volume per atom deviation from reference
- Minimum nearest-neighbor distance

Material-agnostic: no element lists, compound names, or paths are hard-coded. The
SOAP species set is derived from the candidate / training structures, the strain
quota categories and fractions come from config, and per-source reference volumes
are read from the per-row metadata the sampler tagged onto each DB row.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from ase import Atoms
from ase.db import connect
from ase.io import read
from ase.neighborlist import neighbor_list


# Strain-type taxonomy parser. Keep in sync with the sampler's strain-matrix
# generator if it adds a new family. The strain_type tags are written by the
# strained sampler onto each DB row. Format examples:
#   uniaxial_x_+0.005, shear_xy_-0.020, biaxial_xy_+0.010,
#   hydrostatic_+0.020, tensile_z_+0.20, random_07
_STRAIN_RE = re.compile(
    r"^(?P<cat>uniaxial_[xyz]|shear_(?:xy|xz|yz)|biaxial_xy|hydrostatic"
    r"|tensile_[xyz])"
    r"_[+-][0-9.]+$"
)
_RANDOM_RE = re.compile(r"^random_\d+$")


def _resolve_strain_category(strain_type) -> Optional[str]:
    """Map a strain_type tag to one of the elastic-regime quota buckets.

    Returns the bucket name ('shear', 'biaxial', 'hydrostatic',
    'uniaxial') or None for large-strain (random, tensile_*) and
    untagged rows. The quota config decides which buckets are actually
    enforced; this parser just classifies. 'uniaxial' is returned for
    completeness even when not quotaed.
    """
    if strain_type is None:
        return None
    s = str(strain_type)
    if _RANDOM_RE.match(s):
        return None
    m = _STRAIN_RE.match(s)
    if not m:
        return None
    cat = m.group("cat")
    if cat.startswith("shear_"):
        return "shear"
    if cat == "biaxial_xy":
        return "biaxial"
    if cat == "hydrostatic":
        return "hydrostatic"
    if cat.startswith("uniaxial_"):
        return "uniaxial"
    if cat.startswith("tensile_"):
        return None
    return None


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


def compute_c_axis_strain(atoms: Atoms, ref_c: float) -> float:
    """
    Compute the c-axis strain relative to a reference c value.

    The c-axis is approximated as the magnitude of the third cell vector
    (which is roughly aligned with z for the supercells used here).

    Args:
        atoms: Structure to analyze
        ref_c: Reference c-axis length (Å)

    Returns:
        Strain as a fraction (e.g., 0.05 = 5% tension)
    """
    c_current = np.linalg.norm(atoms.get_cell()[2])
    return (c_current - ref_c) / ref_c


def _collect_from_db(
    db_path: Path,
    ref_volume_per_atom: float,
    max_volume_deviation: float,
    min_nearest_neighbor: float,
    source_name: str = "npt",
    ref_c: Optional[float] = None,
) -> Tuple[Dict, int, Dict]:
    """
    Collect and filter structures from a database.

    Per-row reference volume (stored in row.key_value_pairs['ref_volume_per_atom']
    by the sampler for multi-structure runs) is preferred over the function
    argument. The function argument remains the fallback for legacy DBs.

    The per-row source label is taken from row.key_value_pairs['source_name'] when
    present; otherwise it's the caller-provided `source_name`. Note this is distinct
    from the `source` column ('npt' / 'strained') which records the sampling channel.

    Args:
        db_path: Path to ASE database
        ref_volume_per_atom: Fallback reference volume per atom (Å³)
        max_volume_deviation: Maximum allowed volume deviation fraction
        min_nearest_neighbor: Minimum allowed nearest-neighbor distance (Å)
        source_name: Sampling-channel label for this DB ('npt' / 'strained')
        ref_c: Reference c-axis length for strain computation (optional)

    Returns (data_dict, rejected_count, rejection_reasons).
    """
    if not db_path.exists():
        return defaultdict(list), 0, {}

    db = connect(str(db_path))
    data = defaultdict(list)
    rejected_count = 0
    rejection_reasons = defaultdict(int)

    for row in db.select():
        atoms = row.toatoms()

        # Per-row reference volume takes precedence (multi-structure runs:
        # each compound is judged against its own equilibrium volume).
        row_ref_vol = row.get('ref_volume_per_atom', ref_volume_per_atom)
        # Per-row source tag takes precedence (e.g. a per-compound label).
        row_source = row.get('source_name', source_name)

        is_physical, reason = is_physical_structure(
            atoms,
            row_ref_vol,
            max_volume_deviation,
            min_nearest_neighbor,
        )

        if not is_physical:
            # Prefix rejection reason with the per-row source for easier debugging.
            rejected_count += 1
            rejection_reasons[f"{row_source}: {reason}"] += 1
            continue

        data['energy_std'].append(row.get('energy_std'))
        data['forces_std'].append(row.get('forces_std'))
        data['forces_max_std'].append(row.get('forces_max_std'))
        data['forces_max_cv'].append(row.get('forces_max_cv'))   # CV variants: newer DBs only
        data['forces_mean_cv'].append(row.get('forces_mean_cv'))
        data['stress_std'].append(row.get('stress_std'))
        data['stress_max_std'].append(row.get('stress_max_std'))
        data['stress_max_cv'].append(row.get('stress_max_cv'))
        data['stress_mean_cv'].append(row.get('stress_mean_cv'))
        data['row_id'].append(row.id)
        data['volume_per_atom'].append(atoms.get_volume() / len(atoms))
        data['source'].append(source_name)           # npt / strained channel
        data['source_name'].append(row_source)       # per-compound label
        data['db_path'].append(str(db_path))
        # Carry through k-grid + ecutwfc metadata so the DFT runner can group
        # candidates by all three (different cutoffs and k-grids cannot share
        # QE input batches).
        data['kpts_str'].append(row.get('kpts_str'))
        data['koffset_str'].append(row.get('koffset_str'))
        data['ecutwfc'].append(row.get('ecutwfc'))  # float or None
        data['dft_params'].append(row.get('dft_params'))  # JSON string or None
        # Strain provenance — present only on strained-DB rows the strained
        # sampler tagged. NPT rows and older strained rows return None. Used by
        # the strain-category quota to ensure off-diagonal elastic frames don't
        # get starved by large-strain (random, tensile_*) uncertainty winners.
        data['strain_type'].append(row.get('strain_type'))
        # Sampling conditions (NPT rows: temperature + pressure; strained rows: temperature).
        # Used by balanced selection to stratify by temperature band.
        data['temperature'].append(row.get('temperature'))
        data['pressure'].append(row.get('pressure'))

        # Compute c-axis strain if a reference is provided
        if ref_c is not None:
            c_strain = compute_c_axis_strain(atoms, ref_c)
            data['c_strain'].append(c_strain)
        else:
            data['c_strain'].append(None)

    return data, rejected_count, rejection_reasons


def _compute_soap_descriptors(
    atoms_list: List[Atoms],
    species: List[str],
    r_cut: float = 5.0,
    n_max: int = 4,
    l_max: int = 4,
    n_jobs: int = 22,
) -> np.ndarray:
    """Compute average SOAP descriptors for a list of structures.

    Threading note: dscribe parallelizes via joblib's loky backend. Each
    worker process inherits the parent's BLAS thread settings; if BLAS is
    free to spawn many threads per worker the kernel collapses them onto
    a few cores via lock contention, leaving most cores idle. Capping
    BLAS threads to 1 lets the joblib workers each saturate one core.
    """
    import os
    # Set thread caps for the duration of this call. Use threadpool_limits
    # (joblib helper) so BLAS pools inside the loky workers also pick up
    # the cap, not just OpenMP. This is a context manager — on exit the
    # original thread caps are restored.
    from dscribe.descriptors import SOAP
    from sklearn.preprocessing import normalize
    try:
        from threadpoolctl import threadpool_limits
        thread_ctx = threadpool_limits(limits=1)
    except ImportError:
        # threadpoolctl is a sklearn dependency; if missing for some reason
        # fall back to env vars (they only affect newly-spawned workers).
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        thread_ctx = None

    try:
        soap = SOAP(
            species=species,
            r_cut=r_cut,
            n_max=n_max,
            l_max=l_max,
            average='outer',
            periodic=True,
        )
        descs = soap.create(atoms_list, n_jobs=n_jobs)
        return normalize(descs)
    finally:
        if thread_ctx is not None:
            thread_ctx.__exit__(None, None, None)


def filter_near_duplicates(
    candidate_atoms: List[Atoms],
    candidate_indices: List[int],
    existing_dataset: List[Atoms],
    species: List[str],
    min_distance: float = 0.1,
    soap_kwargs: Optional[Dict] = None,
    cand_descs: Optional[np.ndarray] = None,
    exist_descs: Optional[np.ndarray] = None,
) -> List[int]:
    """
    Remove candidates whose SOAP descriptor is too close to existing training data.

    Args:
        candidate_atoms: Atoms objects for each candidate
        candidate_indices: Original indices into the data arrays
        existing_dataset: Current training set structures (used only when
            descriptors aren't pre-computed)
        species: Chemical species list
        min_distance: Minimum SOAP distance to nearest existing structure
        soap_kwargs: Override SOAP parameters (r_cut, n_max, l_max)
        cand_descs: Optional pre-computed candidate SOAP descriptors. When
            provided, skips the internal SOAP call (saves time when this fn
            is called alongside diversity_select on the same inputs).
        exist_descs: Optional pre-computed existing-dataset SOAP descriptors.

    Returns:
        Filtered list of candidate indices
    """
    from sklearn.metrics.pairwise import euclidean_distances

    kw = soap_kwargs or {}
    soap_params = dict(
        r_cut=kw.get('r_cut', 5.5),
        n_max=kw.get('n_max', 4),
        l_max=kw.get('l_max', 4),
    )
    if cand_descs is None:
        cand_descs = _compute_soap_descriptors(candidate_atoms, species, **soap_params)
    if exist_descs is None:
        exist_descs = _compute_soap_descriptors(existing_dataset, species, **soap_params)

    # Vectorized: one matrix multiply gives every candidate-vs-dataset pair.
    all_dists = euclidean_distances(cand_descs, exist_descs)
    min_dists = all_dists.min(axis=1)
    filtered = [
        candidate_indices[i] for i, d in enumerate(min_dists) if d > min_distance
    ]

    n_removed = len(candidate_indices) - len(filtered)
    if n_removed > 0:
        print(f"  Diversity filter: removed {n_removed} near-duplicate candidates "
              f"(min SOAP dist < {min_distance:.3f})")
        print(f"  SOAP distances to training set: "
              f"min={float(min_dists.min()):.4f}, "
              f"median={float(np.median(min_dists)):.4f}, "
              f"max={float(min_dists.max()):.4f}")
    else:
        print(f"  Diversity filter: all candidates sufficiently distinct from training set "
              f"(min SOAP dist={float(min_dists.min()):.4f})")

    return filtered


def diversity_select(
    candidate_atoms: List[Atoms],
    candidate_indices: List[int],
    uncertainties: np.ndarray,
    n_select: int,
    species: List[str],
    alpha: float = 0.5,
    existing_dataset: Optional[List[Atoms]] = None,
    soap_kwargs: Optional[Dict] = None,
    cand_descs: Optional[np.ndarray] = None,
    exist_descs: Optional[np.ndarray] = None,
) -> List[int]:
    """
    Greedy farthest-point selection balancing uncertainty and structural diversity.

    At each step, selects the candidate that maximizes:
        score = alpha * uncertainty_rank + (1 - alpha) * diversity_rank

    where diversity = min SOAP distance to all already-selected structures
    (and optionally to the existing training set).

    Args:
        candidate_atoms: Atoms objects for each candidate
        candidate_indices: Original indices into the data arrays
        uncertainties: Uncertainty values for each candidate (higher = more uncertain)
        n_select: Number of structures to select
        species: Chemical species list
        alpha: Balance parameter (0=pure diversity, 1=pure uncertainty)
        existing_dataset: If provided, also maximize distance from training data
        soap_kwargs: Override SOAP parameters
        cand_descs: Optional pre-computed candidate SOAP descriptors. When the
            caller has already computed these (e.g. when calling diversity_select
            multiple times for quota-aware selection), passing them here skips
            the dominant SOAP cost.
        exist_descs: Optional pre-computed existing-dataset SOAP descriptors.

    Returns:
        List of selected indices (into the original data arrays)
    """
    from sklearn.metrics.pairwise import euclidean_distances

    n_candidates = len(candidate_indices)
    if n_candidates <= n_select:
        return list(candidate_indices)

    kw = soap_kwargs or {}
    soap_params = dict(
        r_cut=kw.get('r_cut', 5.5),
        n_max=kw.get('n_max', 4),
        l_max=kw.get('l_max', 4),
    )
    if cand_descs is None:
        cand_descs = _compute_soap_descriptors(
            candidate_atoms, species, **soap_params
        )

    # Pre-compute existing dataset descriptors if provided
    if exist_descs is None:
        if existing_dataset is not None and len(existing_dataset) > 0:
            exist_descs = _compute_soap_descriptors(
                existing_dataset, species, **soap_params
            )
        else:
            exist_descs = None

    # Normalize uncertainties to [0, 1]
    unc = uncertainties.copy()
    if unc.max() > unc.min():
        unc = (unc - unc.min()) / (unc.max() - unc.min())
    else:
        unc = np.ones_like(unc)

    # Greedy farthest-point selection
    selected_local = [0]  # start with highest-uncertainty candidate (already sorted)

    for _ in range(n_select - 1):
        # Build reference set: selected candidates + existing dataset
        ref = cand_descs[selected_local]
        if exist_descs is not None:
            ref = np.vstack([ref, exist_descs])

        # Compute min distance from each unselected candidate to reference
        all_dists = euclidean_distances(cand_descs, ref)
        min_dists = all_dists.min(axis=1)

        # Zero out already-selected
        for s in selected_local:
            min_dists[s] = -np.inf

        # Normalize diversity to [0, 1]
        valid_mask = min_dists > -np.inf
        if valid_mask.any() and min_dists[valid_mask].max() > 0:
            div = np.where(valid_mask, min_dists / min_dists[valid_mask].max(), 0)
        else:
            div = np.zeros_like(min_dists)

        # Combined score
        combined = alpha * unc + (1 - alpha) * div
        for s in selected_local:
            combined[s] = -np.inf

        selected_local.append(int(np.argmax(combined)))

    return [candidate_indices[i] for i in selected_local]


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
    dataset_subdir: str = 'dataset',
    dataset_filename: str = 'dataset.xyz',
    forces_metric: str = 'mean',
    stress_metric: str = 'mean',
    npt_forces_metric: Optional[str] = None,
    strained_forces_metric: Optional[str] = None,
    strain_stratified_config: Optional[Dict] = None,
    diversity_config: Optional[Dict] = None,
    source_quota: Optional[Dict] = None,
    strain_category_quota: Optional[Dict] = None,
    random_fraction: float = 0.0,
    random_seed: Optional[int] = None,
    source_name_max: Optional[Dict[str, int]] = None,
    balance_config: Optional[Dict] = None,
) -> bool:
    """
    Select high-uncertainty structures for DFT.

    Supports two selection modes:
    1. Pure uncertainty-based: Top N by forces uncertainty
    2. Hybrid: Combines uncertainty-based with strain-stratified selection,
       per-source quotas, per-strain-category quotas, and SOAP diversity.

    The hybrid mode addresses the AL blind spot where all ensemble models make
    the same systematic error (e.g., a directional elastic-constant
    underestimation). By ensuring coverage of strain bins regardless of
    uncertainty, we can correct such biases.

    All material-specific behaviour is supplied via config (quota categories,
    fractions, SOAP parameters) or derived from the structures themselves (SOAP
    species, per-row reference volumes). Nothing is hard-coded.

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
        dataset_subdir: Subdirectory name for the dataset (used by diversity filter
            to load the existing training set for distance comparison)
        dataset_filename: Filename of the combined dataset within dataset_subdir
        forces_metric: Default ranking metric. One of:
            'mean'    - forces_std (mean per-atom std-norm, eV/Å)
            'max'     - forces_max_std (max per-atom std-norm, eV/Å)
            'mean_cv' - forces_mean_cv (mean std relative to structure's max |F|)
            'max_cv'  - forces_max_cv  (max std relative to structure's max |F|)
            CV variants are structure-relative coefficient of variation. They
            give better source/compound balance for NPT ranking (lower-magnitude
            sources aren't under-weighted) but are noisier for ranking strained
            frames. CV columns only exist on newer DBs; selection falls back to
            the absolute-std equivalent automatically if a CV value is missing.
        stress_metric: 'mean' for stress_std, 'max' for stress_max_std.
            Use 'max' for elastic constants to catch directional uncertainties.
        npt_forces_metric: Optional override for NPT-side ranking.
            If given, used instead of forces_metric inside the NPT sub-pool.
        strained_forces_metric: Optional override for strained-side ranking.
            CV variants can over-concentrate on whichever source has the
            smallest predicted stress magnitudes, so a plain 'max'/'mean' is
            often preferable here.
        strain_stratified_config: Configuration for hybrid selection (optional)
            {
                'enabled': True,
                'fraction': 0.4,  # 40% of n_candidates for strain-stratified
                'c_axis_bins': [[-0.15, -0.05], [-0.05, -0.02], [0.02, 0.05], [0.05, 0.15]]
            }
        diversity_config: Configuration for SOAP-based diversity filtering (optional)
            {
                'enabled': True,
                'alpha': 0.5,                # 0=pure diversity, 1=pure uncertainty
                'min_soap_distance': 0.1,    # reject if closer than this to training set
                'soap_r_cut': 5.0,
                'soap_n_max': 4,
                'soap_l_max': 4,
            }
        source_quota: Minimum fractions per source to prevent one source from starving (optional)
            {
                'npt_min_fraction': 0.5,       # at least 50% from NPT
                'strained_min_fraction': 0.2,  # at least 20% from strained
            }
        strain_category_quota: Per-category minimums to ensure off-diagonal
            elastic-regime strains aren't starved by large-strain (random,
            tensile_*) uncertainty winners. Each fraction is of n_initial.
            Categories are derived from the strain_type kvp on strained DB
            rows (NPT rows have no category and don't compete for these
            slots). `min_per_compound` reserves at least that many frames per
            distinct source_name within each bucket before topping up by raw
            uncertainty. Unfilled slots roll over to general uncertainty.
            {
                'enabled': True,
                'fractions': {
                    'shear': 0.30,        # shear_xy + shear_xz + shear_yz
                    'biaxial': 0.10,      # biaxial_xy
                    'hydrostatic': 0.03,
                },
                'min_per_compound': 1,
            }

    Returns True when selection is complete.
    """
    print(f"\n{'='*60}")
    print(f"PHASE: SELECT (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    npt_dir = base_dir / npt_subdir / str(iteration)
    strained_dir = base_dir / strained_subdir / str(iteration)

    # Output files live under npt_subdir/{iter}/ regardless of whether NPT
    # sampling actually ran this iteration. When NPT is disabled
    # (sampling.enabled=false) the directory may not exist yet — create it so
    # the JSON writes at the end of this function work.
    npt_dir.mkdir(parents=True, exist_ok=True)

    selection_file = npt_dir / 'selected_ids.json'
    data_file = npt_dir / 'uncertainty_data.json'

    # Check if already done
    if selection_file.exists():
        with open(selection_file) as f:
            existing = json.load(f)
        print(f"Selection already exists ({len(existing)} structures), skipping...")
        return True

    # Reference volume / c-axis for the physicality filter.
    # In multi-structure runs, each DB row carries its own ref_volume_per_atom
    # (tagged by the sampler), which overrides the values computed here. These
    # values act as a fallback for rows from legacy DBs that predate source tagging.
    ref_c = None
    if ref_volume_per_atom is None and relaxed_structure_path is not None:
        ref_atoms = read(relaxed_structure_path)
        ref_volume_per_atom = ref_atoms.get_volume() / len(ref_atoms)
        ref_c = np.linalg.norm(ref_atoms.get_cell()[2])
    elif relaxed_structure_path is not None:
        # ref_volume_per_atom was passed directly; still derive ref_c
        ref_atoms = read(relaxed_structure_path)
        ref_c = np.linalg.norm(ref_atoms.get_cell()[2])

    if ref_volume_per_atom is None:
        # Multi-structure mode without a global reference.
        # Use a permissive default; per-row overrides handle the real filter.
        ref_volume_per_atom = 10.0
        print("  NOTE: No global ref_volume_per_atom set; using per-row values "
              "from DB (fallback 10.0 Å³/atom for legacy rows).")

    # Check if strain-stratified selection is enabled
    use_strain_stratified = (
        strain_stratified_config is not None
        and strain_stratified_config.get('enabled', False)
        and ref_c is not None
    )

    # Check if diversity filtering is enabled
    use_diversity = (
        diversity_config is not None
        and diversity_config.get('enabled', False)
    )

    print(f"\nPhysicality filters:")
    print(f"  Reference volume: {ref_volume_per_atom:.3f} Å³/atom")
    print(f"  Volume range: {ref_volume_per_atom*(1-max_volume_deviation):.3f} - {ref_volume_per_atom*(1+max_volume_deviation):.3f} Å³/atom")
    print(f"  Min nearest-neighbor: {min_nearest_neighbor:.2f} Å")
    if ref_c is not None:
        print(f"  Reference c-axis: {ref_c:.3f} Å")

    if use_strain_stratified:
        fraction = strain_stratified_config.get('fraction', 0.3)
        c_bins = strain_stratified_config.get('c_axis_bins', [])
        print(f"\nHybrid selection enabled:")
        print(f"  Strain-stratified fraction: {fraction*100:.0f}%")
        print(f"  C-axis bins: {c_bins}")

    # Collect from NPT sampling (optional — when NPT sampling is disabled in
    # config, the NPT DB may be absent or empty; selector falls back to
    # strained-only mode in that case).
    npt_db = npt_dir / 'uncertainty.db'
    data_npt = defaultdict(list)
    rejected_npt = 0
    reasons_npt = {}
    if npt_db.exists():
        data_npt, rejected_npt, reasons_npt = _collect_from_db(
            npt_db, ref_volume_per_atom, max_volume_deviation, min_nearest_neighbor, "npt", ref_c
        )
        print(f"\nNPT sampling:")
        print(f"  Accepted: {len(data_npt['row_id'])}, Rejected: {rejected_npt}")
    else:
        print(f"\nNPT sampling: no database at {npt_db} (NPT disabled?)")

    # Collect from strained sampling (if exists and enabled)
    data_strained = defaultdict(list)
    rejected_strained = 0
    reasons_strained = {}

    strained_db = strained_dir / 'uncertainty.db'
    if include_strained and strained_db.exists():
        data_strained, rejected_strained, reasons_strained = _collect_from_db(
            strained_db, ref_volume_per_atom, max_volume_deviation, min_nearest_neighbor, "strained", ref_c
        )
        print(f"\nStrained sampling:")
        print(f"  Accepted: {len(data_strained['row_id'])}, Rejected: {rejected_strained}")
    elif include_strained:
        print(f"\nStrained sampling: not available (no database found)")

    # --- Combine data ---
    # COLUMN MERGE DISCIPLINE (known footgun): every per-row column produced by
    # _collect_from_db MUST be listed in `all_keys`. Any column missing here is
    # silently dropped during the npt+strained merge below, which previously
    # caused a single source to dominate selection (the dropped per-row
    # source_name / k-grid columns broke quota + grouping). When you add a
    # column to _collect_from_db, add it here too.
    data = defaultdict(list)
    all_keys = ['energy_std', 'forces_std', 'forces_max_std', 'stress_std', 'stress_max_std',
                # CV (structure-relative coefficient of variation) — newer DBs only.
                # None for older DBs; selector falls back to abs std when these are None.
                'forces_max_cv', 'forces_mean_cv', 'stress_max_cv', 'stress_mean_cv',
                'row_id', 'volume_per_atom', 'source', 'db_path', 'c_strain',
                # multi-structure AL columns (per-row source + k-grid + ecutwfc tags)
                'source_name', 'kpts_str', 'koffset_str', 'ecutwfc', 'dft_params',
                # strain-category provenance (None for NPT and untagged strained rows)
                'strain_type',
                # sampling conditions (balanced selection)
                'temperature', 'pressure']
    for key in all_keys:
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

    # Determine which metric to use for sorting.
    # forces_metric: 'mean', 'max', 'mean_cv', 'max_cv'.
    # 'cv' variants use structure-relative coefficient of variation and are
    # preferred for NPT ranking — they balance source representation better by
    # not under-weighting low-magnitude (small-force) frames. CV columns only
    # exist on newer DBs; selector falls back to absolute std automatically if
    # a CV value is None or missing.
    _METRIC_KEYS = {
        'mean': 'forces_std',
        'max': 'forces_max_std',
        'mean_cv': 'forces_mean_cv',
        'max_cv': 'forces_max_cv',
    }

    def _resolve_sort_key(metric: str) -> str:
        key = _METRIC_KEYS.get(metric)
        if key is None:
            print(f"  Warning: unknown forces_metric={metric!r}, defaulting to forces_std")
            return 'forces_std'
        # Defensive fallback: if first row is None, the column is missing in
        # this DB (older sampling run). Use the absolute-std equivalent to keep
        # selection working.
        if len(data[key]) == 0 or data[key][0] is None:
            fallback = _METRIC_KEYS.get(metric.replace('_cv', '')) or 'forces_std'
            print(f"  Warning: {key} not available in DB, falling back to {fallback}")
            return fallback
        return key

    sort_key = _resolve_sort_key(forces_metric)
    npt_sort_key = _resolve_sort_key(npt_forces_metric) if npt_forces_metric else sort_key
    strained_sort_key = _resolve_sort_key(strained_forces_metric) if strained_forces_metric else sort_key

    print(f"\nUsing {sort_key} for global selection (forces_metric='{forces_metric}')")
    if npt_sort_key != sort_key or strained_sort_key != sort_key:
        print(f"  Per-source overrides: npt={npt_sort_key} (npt_forces_metric={npt_forces_metric!r}), "
              f"strained={strained_sort_key} (strained_forces_metric={strained_forces_metric!r})")
    if stress_metric == 'max':
        print(f"  Note: stress_metric='max' - structures with high uncertainty in ANY stress component will rank higher")

    # Determine selection strategy.
    # When diversity filtering is enabled, over-select by 2x so that
    # near-duplicate filtering and diversity re-ranking have enough pool.
    n_initial = n_candidates * 2 if use_diversity else n_candidates
    n_initial = min(n_initial, len(data['row_id']))

    selected_indices = set()
    selection_reasons = {}  # idx -> reason

    # Source indices for quota enforcement
    sources = data['source']
    npt_mask = np.array([s == 'npt' for s in sources])
    strained_mask = np.array([s == 'strained' for s in sources])

    # --- Balanced (stratified) selection ---
    # Replaces the source / strain-category quotas and the global uncertainty ranking:
    # the batch is apportioned over strata (e.g. structure x channel x temperature band)
    # so that the DATASET (all previous selections + this batch) moves toward a target
    # composition, and frames are ranked by uncertainty only WITHIN their stratum.
    # A global ranking always favours the hottest / most distorted frames (largest
    # absolute committee spread), which starves the near-equilibrium regime.
    use_balance = bool(balance_config) and balance_config.get('enabled', False)
    if use_balance:
        def _row_key(i):
            return npt_sort_key if data['source'][i] == 'npt' else strained_sort_key
        hist = _balance_history(base_dir, npt_subdir, iteration, balance_config)
        picks = _balanced_select(data, n_initial, balance_config, hist,
                                 dict(source_name_max or {}), _row_key)
        for i in picks:
            selected_indices.add(int(i))
            selection_reasons[int(i)] = 'balanced'
        source_quota = None
        strain_category_quota = None
        use_strain_stratified = False
        if len(selected_indices) < n_initial:
            print(f"  Balanced selection filled {len(selected_indices)}/{n_initial} "
                  f"(strata exhausted or converged); the rest falls back to global uncertainty")

    # --- Source quota: guarantee minimum per source ---
    use_quota = source_quota is not None
    if use_quota:
        npt_min_frac = source_quota.get('npt_min_fraction', 0.0)
        strained_min_frac = source_quota.get('strained_min_fraction', 0.0)
        n_npt_min = int(n_initial * npt_min_frac)
        n_strained_min = int(n_initial * strained_min_frac)

        # Clamp to available
        n_npt_available = npt_mask.sum()
        n_strained_available = strained_mask.sum()
        n_npt_min = min(n_npt_min, n_npt_available)
        n_strained_min = min(n_strained_min, n_strained_available)

        print(f"\n--- Source Quota ---")
        print(f"  NPT: min {n_npt_min} of {n_npt_available} available "
              f"({npt_min_frac*100:.0f}% of {n_initial})")
        print(f"  Strained: min {n_strained_min} of {n_strained_available} available "
              f"({strained_min_frac*100:.0f}% of {n_initial})")

        # Select top-uncertainty from each source to meet quota.
        # Per-source ranking key may differ (e.g. NPT uses a CV metric while
        # strained uses absolute std).
        npt_idxs = np.where(npt_mask)[0]
        strained_idxs = np.where(strained_mask)[0]

        # NPT quota — sort within npt sub-pool by npt_sort_key
        if len(npt_idxs):
            npt_scores = data[npt_sort_key][npt_idxs]
            order = np.argsort(npt_scores)[::-1]
            npt_sorted = npt_idxs[order]
            for idx in npt_sorted[:n_npt_min]:
                selected_indices.add(int(idx))
                selection_reasons[int(idx)] = "quota_npt"

        # Strained quota — sort within strained sub-pool by strained_sort_key
        if len(strained_idxs):
            strained_scores = data[strained_sort_key][strained_idxs]
            order = np.argsort(strained_scores)[::-1]
            strained_sorted = strained_idxs[order]
            for idx in strained_sorted[:n_strained_min]:
                if int(idx) not in selected_indices:
                    selected_indices.add(int(idx))
                    selection_reasons[int(idx)] = "quota_strained"

        print(f"  Selected: {sum(1 for r in selection_reasons.values() if r == 'quota_npt')} NPT, "
              f"{sum(1 for r in selection_reasons.values() if r == 'quota_strained')} strained")

    # --- Strain-category quota: prevent off-diagonal elastic strains (shear,
    #     biaxial) from being starved by large-strain (random, tensile_*)
    #     uncertainty winners. Each fraction is of n_initial. A per-source
    #     minimum inside each bucket prevents one source from sweeping the
    #     whole bucket while others stay at zero coverage. ---
    use_cat_quota = (
        strain_category_quota is not None
        and strain_category_quota.get('enabled', False)
    )
    if use_cat_quota:
        cat_fractions = strain_category_quota.get('fractions', {}) or {}
        # Per-source minimum reservation INSIDE each category bucket. Without
        # this, the hardest-to-model source can sweep the bucket quota while
        # other sources stay at 0 cumulative coverage.
        cat_min_per_compound = int(strain_category_quota.get('min_per_compound', 0))

        if cat_fractions:
            print(f"\n--- Strain-Category Quota ---")
            if cat_min_per_compound > 0:
                print(f"  Per-source minimum (inside each category): "
                      f"{cat_min_per_compound} frame(s) per source_name")
            # Resolve each candidate's bucket once.
            cats = np.array([
                _resolve_strain_category(s) for s in data['strain_type']
            ], dtype=object)
            # Strain-category quota uses the strained_sort_key (this category
            # only matters within the strained pool).
            sorted_by_unc = np.argsort(data[strained_sort_key])[::-1]

            # Discover the sources present in the strained candidate pool, so
            # the per-source minimum can be applied uniformly. Sources are
            # pulled from the same `source_name` column that the strained DB
            # tagged on each row.
            source_names = np.array(
                [str(s) if s is not None else None for s in data['source_name']],
                dtype=object,
            )

            for bucket, frac in cat_fractions.items():
                if frac <= 0:
                    continue
                bucket_mask = (cats == bucket)
                n_available = int(bucket_mask.sum())
                n_target = int(n_initial * frac)
                n_to_take = min(n_target, n_available)

                if n_target > 0 and n_available < n_target:
                    print(f"  {bucket}: {n_target} requested, only "
                          f"{n_available} candidates available — "
                          f"{n_target - n_available} slots roll over to general pool")
                else:
                    print(f"  {bucket}: {n_to_take} of {n_available} available "
                          f"({frac*100:.0f}% of {n_initial})")

                bucket_picked: List[int] = []

                # Phase 1 — per-source minimum: pick top-uncertainty frame
                # per source until either every source has its minimum or the
                # bucket budget is exhausted. Sources with no candidates in
                # this bucket are silently skipped.
                if cat_min_per_compound > 0 and n_to_take > 0:
                    sources_in_bucket = sorted({
                        source_names[i] for i in range(len(source_names))
                        if bucket_mask[i] and source_names[i] is not None
                    })
                    per_source_used = {c: 0 for c in sources_in_bucket}
                    # Walk by descending uncertainty; for each frame, accept
                    # only if its source hasn't hit min_per_compound yet.
                    for idx in sorted_by_unc:
                        if len(bucket_picked) >= n_to_take:
                            break
                        if not bucket_mask[idx]:
                            continue
                        cname = source_names[idx]
                        if cname is None:
                            continue
                        if per_source_used.get(cname, 0) >= cat_min_per_compound:
                            continue
                        # Mark as bucket pick (de-dup against selected_indices below)
                        bucket_picked.append(int(idx))
                        per_source_used[cname] = per_source_used.get(cname, 0) + 1
                        # Stop walking once every source met its minimum
                        if all(v >= cat_min_per_compound for v in per_source_used.values()):
                            break
                    if sources_in_bucket:
                        source_str = ", ".join(
                            f"{c}={per_source_used.get(c, 0)}"
                            for c in sources_in_bucket
                        )
                        print(f"    per-source floor filled: {source_str}")

                # Phase 2 — top-up by raw uncertainty until bucket budget is
                # met. Skip frames already picked in phase 1.
                phase1_set = set(bucket_picked)
                added = len(bucket_picked)
                for idx in sorted_by_unc:
                    if added >= n_to_take:
                        break
                    if not bucket_mask[idx]:
                        continue
                    if int(idx) in phase1_set:
                        continue
                    bucket_picked.append(int(idx))
                    added += 1

                # Apply the bucket picks to selection state. Same dedup against
                # source_quota picks as before.
                for idx in bucket_picked:
                    if idx in selected_indices:
                        selection_reasons[idx] = f"quota_{bucket}"
                        continue
                    selected_indices.add(idx)
                    selection_reasons[idx] = f"quota_{bucket}"

            cat_filled = sum(
                1 for r in selection_reasons.values()
                if r.startswith("quota_") and r not in ("quota_npt", "quota_strained")
            )
            print(f"  Total category-quota slots filled: {cat_filled}")

    # --- Strain-stratified selection (fills from remaining pool) ---
    if use_strain_stratified:
        fraction = strain_stratified_config.get('fraction', 0.3)
        c_bins = strain_stratified_config.get('c_axis_bins', [])

        # Adjust target: account for already-selected quota structures
        n_strain_target = int(n_initial * fraction)
        n_strain_remaining = max(0, n_strain_target - len(selected_indices))

        if n_strain_remaining > 0:
            print(f"\n--- Strain-Stratified Selection ({n_strain_remaining} additional) ---")

            c_strains = np.array([s if s is not None else 0.0 for s in data['c_strain']])
            structures_per_bin = max(1, n_strain_remaining // len(c_bins)) if c_bins else 0

            n_strain_added = 0
            for bin_low, bin_high in c_bins:
                bin_mask = (c_strains >= bin_low) & (c_strains < bin_high)
                bin_indices = np.where(bin_mask)[0]

                if len(bin_indices) == 0:
                    print(f"  Bin [{bin_low:+.2f}, {bin_high:+.2f}): no structures available")
                    continue

                bin_uncertainties = data[sort_key][bin_indices]
                sorted_in_bin = bin_indices[np.argsort(bin_uncertainties)[::-1]]

                n_from_bin = min(structures_per_bin, len(sorted_in_bin))
                added = 0
                for idx in sorted_in_bin:
                    if added >= n_from_bin:
                        break
                    if idx not in selected_indices:
                        selected_indices.add(idx)
                        selection_reasons[idx] = f"strain_bin_{bin_low:+.2f}_{bin_high:+.2f}"
                        added += 1
                        n_strain_added += 1

                print(f"  Bin [{bin_low:+.2f}, {bin_high:+.2f}): "
                      f"{len(bin_indices)} available, added {added}")

            print(f"  Total from strain bins: {n_strain_added}")

    # --- Fill remaining with uncertainty-based selection (from any source) ---
    n_remaining = n_initial - len(selected_indices)
    if n_remaining > 0:
        print(f"\n--- Uncertainty-Based Selection ({n_remaining} remaining) ---")

        sorted_indices = np.argsort(data[sort_key])[::-1]
        for idx in sorted_indices:
            if len(selected_indices) >= n_initial:
                break
            if idx not in selected_indices:
                selected_indices.add(idx)
                selection_reasons[idx] = "uncertainty"

    elif not use_strain_stratified and not use_balance:
        # Pure uncertainty-based selection (original behavior, no quota/stratified)
        sorted_indices = np.argsort(data[sort_key])[::-1]
        n_to_select = min(n_initial, len(sorted_indices))

        for idx in sorted_indices[:n_to_select]:
            selected_indices.add(idx)
            selection_reasons[idx] = "uncertainty"

    # --- SOAP-based diversity filtering (optional) ---
    n_before_diversity = len(selected_indices)

    if use_diversity:
        print(f"\n--- SOAP Diversity Filtering ---")

        alpha = diversity_config.get('alpha', 0.5)
        min_soap_dist = diversity_config.get('min_soap_distance', 0.1)
        soap_kw = {
            'r_cut': diversity_config.get('soap_r_cut', 5.0),
            'n_max': diversity_config.get('soap_n_max', 4),
            'l_max': diversity_config.get('soap_l_max', 4),
        }

        # Load candidate atoms from databases
        candidate_indices_list = sorted(selected_indices)
        candidate_atoms = []
        for idx in candidate_indices_list:
            db_path_str = str(data['db_path'][idx])
            row_id = int(data['row_id'][idx])
            db = connect(db_path_str)
            candidate_atoms.append(db.get(row_id).toatoms())

        # Load existing training set for distance comparison
        dataset_path = base_dir / dataset_subdir / str(iteration) / dataset_filename
        existing_dataset = None
        if dataset_path.exists():
            print(f"  Loading training set for distance comparison: {dataset_path}")
            existing_dataset = read(str(dataset_path), index=':')
            print(f"  Training set: {len(existing_dataset)} structures")

        # Species list must be the UNION across candidates AND the existing
        # dataset — otherwise SOAP raises ValueError for atoms from the dataset
        # whose species don't appear in the first candidate (common in
        # multi-structure AL: a single-compound candidate's species can't encode
        # frames containing additional elements). Derived from the structures,
        # never a hard-coded element list.
        species_set = set()
        for a in candidate_atoms:
            species_set.update(a.get_chemical_symbols())
        if existing_dataset is not None:
            for a in existing_dataset:
                species_set.update(a.get_chemical_symbols())
        species = sorted(species_set)
        print(f"  SOAP species: {species}")

        # Pre-compute SOAP descriptors ONCE for both candidates and dataset.
        # Recomputing them inside filter_near_duplicates and each
        # diversity_select call dominates the SELECT phase for large training
        # sets. Compute once, pass through.
        import time
        _t0 = time.monotonic()
        soap_params = dict(
            r_cut=soap_kw.get('r_cut', 5.5),
            n_max=soap_kw.get('n_max', 4),
            l_max=soap_kw.get('l_max', 4),
        )
        cand_descs_full = _compute_soap_descriptors(candidate_atoms, species, **soap_params)
        if existing_dataset is not None and len(existing_dataset) > 0:
            exist_descs = _compute_soap_descriptors(existing_dataset, species, **soap_params)
        else:
            exist_descs = None
        print(f"  SOAP descriptors computed in {time.monotonic() - _t0:.1f}s "
              f"(candidates: {cand_descs_full.shape[0]}, "
              f"dataset: {0 if exist_descs is None else exist_descs.shape[0]})")

        # Step 1: Filter near-duplicates of training set — but ONLY for
        # candidates that aren't already strain-category-quota'd.
        #
        # Why: as the dataset grows, off-diagonal elastic strain frames
        # (shear/biaxial/hydrostatic) develop a tight cluster in SOAP space —
        # any new MD snapshot at the same (source, strain, T) looks like a
        # near-duplicate to existing training frames. The generic filter then
        # drops most quota'd candidates. The quota's whole purpose is to
        # over-sample these categories — filtering them against training
        # defeats the intent.
        #
        # Quota frames still get diversified later in Step 2 via internal
        # farthest-point selection within their bucket (mutual diversity, not
        # vs-training), which addresses the original "N consecutive MD frames at
        # the same uncertainty" concern.
        if existing_dataset is not None and min_soap_dist > 0:
            # Identify which candidate_indices_list entries are quota-protected.
            # A candidate is quota-protected iff its strain_type maps to a
            # bucket present in strain_category_quota.fractions.
            quota_buckets = set()
            if use_cat_quota:
                quota_buckets = set(
                    (strain_category_quota.get('fractions') or {}).keys()
                )
            protected_mask = np.array([
                _resolve_strain_category(data['strain_type'][idx]) in quota_buckets
                for idx in candidate_indices_list
            ], dtype=bool)
            n_protected = int(protected_mask.sum())

            # Run the near-duplicate filter only on non-protected candidates.
            non_protected_idxs = [
                candidate_indices_list[i]
                for i, p in enumerate(protected_mask) if not p
            ]
            non_protected_atoms = [
                candidate_atoms[i]
                for i, p in enumerate(protected_mask) if not p
            ]
            non_protected_descs = cand_descs_full[~protected_mask]

            if non_protected_idxs:
                kept_non_protected = filter_near_duplicates(
                    non_protected_atoms, non_protected_idxs, existing_dataset,
                    species, min_distance=min_soap_dist, soap_kwargs=soap_kw,
                    cand_descs=non_protected_descs, exist_descs=exist_descs,
                )
            else:
                kept_non_protected = []

            # New candidate list = all protected + non-protected survivors.
            keep_set = set(kept_non_protected) | {
                candidate_indices_list[i]
                for i, p in enumerate(protected_mask) if p
            }
            removed = set(candidate_indices_list) - keep_set

            if removed:
                keep_mask = np.array(
                    [idx in keep_set for idx in candidate_indices_list],
                    dtype=bool,
                )
                candidate_atoms = [a for a, keep in zip(candidate_atoms, keep_mask) if keep]
                cand_descs_full = cand_descs_full[keep_mask]
                candidate_indices_list = [
                    idx for idx in candidate_indices_list if idx in keep_set
                ]
                for idx in removed:
                    selected_indices.discard(idx)
                    selection_reasons.pop(idx, None)
                print(f"  Diversity filter (near-duplicate vs training): "
                      f"protected {n_protected} quota frames, "
                      f"removed {len(removed)} non-quota near-duplicates")

        # Step 2: Diversity-aware re-ranking via farthest-point selection
        if len(candidate_indices_list) > n_candidates:
            print(f"  Re-ranking {len(candidate_indices_list)} candidates with "
                  f"alpha={alpha} (0=diversity, 1=uncertainty)")

            uncertainties = np.array([
                float(data[sort_key][idx]) if data[sort_key][idx] is not None else 0.0
                for idx in candidate_indices_list
            ])

            if use_quota:
                # Quota-aware diversity selection.
                #
                # A flat (npt | strained) partition is insufficient when a
                # strain-category quota is also active: the "strained" pool
                # contains many large-strain (random, tensile_*) frames whose
                # SOAP novelty beats the small shear/biaxial/hydrostatic frames
                # during re-ranking, so the category quota survives 0 slots.
                #
                # Fix: when a strain-category quota is active, partition the
                # strained pool further by category and run diversity_select per
                # partition so each category survives independently.

                npt_min_frac = source_quota.get('npt_min_fraction', 0.0)
                strained_min_frac = source_quota.get('strained_min_fraction', 0.0)
                n_npt_target = int(n_candidates * npt_min_frac)
                n_strained_target = int(n_candidates * strained_min_frac)

                # Partition by source.
                sources_arr = np.array([str(data['source'][idx]) for idx in candidate_indices_list])
                npt_local = [i for i, s in enumerate(sources_arr) if s == 'npt']
                strained_local = [i for i, s in enumerate(sources_arr) if s == 'strained']

                # Optional category sub-quotas (apply only inside strained pool).
                cat_fractions: Dict[str, float] = {}
                if use_cat_quota:
                    cat_fractions = strain_category_quota.get('fractions', {}) or {}

                # Resolve category for each local strained index.
                strained_cats = {}
                for i in strained_local:
                    orig_idx = candidate_indices_list[i]
                    strained_cats[i] = _resolve_strain_category(data['strain_type'][orig_idx])

                # Compute per-category targets and the residual "strained_other".
                cat_buckets = {}  # bucket -> list of local indices
                for bucket in cat_fractions:
                    cat_buckets[bucket] = [
                        i for i in strained_local if strained_cats.get(i) == bucket
                    ]
                cat_targets = {
                    bucket: min(int(n_candidates * frac), len(cat_buckets[bucket]))
                    for bucket, frac in cat_fractions.items()
                }

                # Strained "other" = strained candidates outside any quota'd category.
                strained_other_local = [
                    i for i in strained_local
                    if strained_cats.get(i) not in cat_fractions
                ]

                # Total strained slots = max(source_quota strained, sum of
                # category quotas). This way the user can keep
                # `strained_min_fraction` low while still guaranteeing the
                # catch-up via category quotas.
                cat_total = sum(cat_targets.values())
                n_strained_total = max(min(n_strained_target, len(strained_local)), cat_total)
                n_strained_other = max(0, n_strained_total - cat_total)
                n_strained_other = min(n_strained_other, len(strained_other_local))

                # NPT target clamped to availability.
                n_npt_target = min(n_npt_target, len(npt_local))

                # Free slots = whatever is left after npt + strained_total.
                n_free = max(
                    0,
                    n_candidates - n_npt_target - cat_total - n_strained_other,
                )

                # Pretty-print the plan.
                print(f"  Quota-aware: NPT={n_npt_target}/{len(npt_local)}, "
                      f"strained_total={cat_total + n_strained_other}/{len(strained_local)} "
                      f"(of which categories={cat_total}, other={n_strained_other}), "
                      f"free={n_free}")
                if cat_targets:
                    cat_str = ", ".join(
                        f"{b}={cat_targets[b]}/{len(cat_buckets[b])}"
                        for b in cat_fractions
                    )
                    print(f"    strain categories: {cat_str}")

                # Helper: pick top-K from a sub-pool via diversity_select.
                # `repulse_from_training` flag:
                #   - True  (default, for NPT and strained_other): diversity score
                #     uses BOTH "distance from already-selected" and "distance
                #     from existing training set." Standard farthest-point.
                #   - False (for quota buckets): diversity score uses ONLY
                #     "distance from already-selected." Quota frames are allowed
                #     to be near training (that's expected — we're filling a
                #     known-dense category) but must be mutually diverse so we
                #     don't pick N consecutive MD frames from the same trajectory.
                def _pick(local_idxs, k, label, repulse_from_training=True):
                    if k <= 0 or not local_idxs:
                        return []
                    sub_atoms = [candidate_atoms[i] for i in local_idxs]
                    sub_original = [candidate_indices_list[i] for i in local_idxs]
                    sub_unc = uncertainties[local_idxs]
                    sub_descs = cand_descs_full[local_idxs]
                    if len(local_idxs) > k:
                        return diversity_select(
                            sub_atoms, sub_original, sub_unc,
                            n_select=k, species=species,
                            alpha=alpha,
                            existing_dataset=existing_dataset if repulse_from_training else None,
                            soap_kwargs=soap_kw,
                            cand_descs=sub_descs,
                            exist_descs=exist_descs if repulse_from_training else None,
                        )
                    return sub_original

                diverse_indices: List[int] = []

                # NPT first — diversify against training set as usual.
                diverse_indices.extend(_pick(npt_local, n_npt_target, "npt"))

                # Each strain-category sub-pool independently. Quota buckets do
                # NOT repulse from training — they're intentionally
                # over-sampling categories the training set is already dense in.
                # Internal FPS still gives mutual diversity within the bucket so
                # we don't pick e.g. 10 consecutive trajectory snapshots at the
                # same (source, strain, T).
                category_picked: Dict[str, List[int]] = {}
                for bucket in cat_fractions:
                    picked = _pick(
                        cat_buckets[bucket], cat_targets[bucket], bucket,
                        repulse_from_training=False,
                    )
                    category_picked[bucket] = picked
                    diverse_indices.extend(picked)

                # Strained "other" pool (random/tensile/uniaxial/no-tag) for
                # whatever remains of the strained quota beyond category total.
                # These DO repulse from training (no quota intent overriding).
                diverse_indices.extend(
                    _pick(strained_other_local, n_strained_other, "strained_other")
                )

                # Free slots — pulled from anything not yet selected.
                if n_free > 0:
                    selected_so_far = set(diverse_indices)
                    remaining_local = [
                        i for i in range(len(candidate_indices_list))
                        if candidate_indices_list[i] not in selected_so_far
                    ]
                    diverse_indices.extend(_pick(remaining_local, n_free, "free"))

                # Re-tag selection_reasons for category picks so the breakdown
                # block reports them correctly. The pre-diversity quota loop
                # already set quota_<bucket>; re-tag here ensures any frame that
                # was *first* picked by NPT/strained source quota and then
                # survived under the category bucket gets attributed to the more
                # specific category reason.
                for bucket, picks in category_picked.items():
                    for orig_idx in picks:
                        selection_reasons[orig_idx] = f"quota_{bucket}"

            else:
                # No quota: single diversity selection over entire pool
                diverse_indices = diversity_select(
                    candidate_atoms, candidate_indices_list, uncertainties,
                    n_select=n_candidates, species=species,
                    alpha=alpha, existing_dataset=existing_dataset,
                    soap_kwargs=soap_kw,
                    cand_descs=cand_descs_full, exist_descs=exist_descs,
                )

            # Update selection
            selected_indices = set(diverse_indices)
            # Preserve original selection reasons
            for idx in diverse_indices:
                if idx not in selection_reasons:
                    selection_reasons[idx] = "diversity"

            print(f"  After diversity selection: {len(selected_indices)} structures")
        elif len(candidate_indices_list) < n_candidates:
            print(f"  Warning: only {len(candidate_indices_list)} candidates remain "
                  f"after near-duplicate filtering (requested {n_candidates})")

    # Per-structure caps (source_name -> max frames per iteration), e.g. to keep expensive
    # large-cell frames to a handful. Excess picks of a capped source are dropped (lowest
    # uncertainty first) and the freed slots are refilled, by uncertainty, from sources
    # that are still under their cap. Applies to random picks as well.
    names = data.get('source_name')
    caps = dict(source_name_max or {})
    if caps and names is not None:
        def _unc(i):
            for k in ('forces_max_std', 'forces_std'):
                v = data.get(k, [None] * (i + 1))[i]
                if v is not None:
                    return float(v)
            return 0.0
        selected_indices = set(selected_indices)
        n_target = len(selected_indices)
        dropped = 0
        for name, mx in caps.items():
            mine = sorted([i for i in selected_indices if names[i] == name], key=_unc, reverse=True)
            for i in mine[int(mx):]:
                selected_indices.discard(i); selection_reasons.pop(i, None); dropped += 1
        if dropped:
            count = {}
            for i in selected_indices:
                count[names[i]] = count.get(names[i], 0) + 1
            pool = sorted((i for i in range(len(data['row_id'])) if i not in selected_indices), key=_unc, reverse=True)
            for i in pool:
                if len(selected_indices) >= n_target:
                    break
                n = names[i]
                if n in caps and count.get(n, 0) >= int(caps[n]):
                    continue
                selected_indices.add(i); selection_reasons[i] = 'cap_refill'
                count[n] = count.get(n, 0) + 1
        print(f"  Source caps {caps}: dropped {dropped}, refilled to {len(selected_indices)}")

    # Random picks on top of the uncertainty/diversity selection.
    # They are drawn uniformly from the physical pool (all sources) that was not
    # selected, and serve two purposes: (i) a guard against blind spots shared by
    # all committee members (a committee trained on biased data agrees with itself
    # where it is wrong), (ii) an unbiased error estimate for calibration / stopping.
    # The batch therefore holds n_candidates + round(n_candidates * random_fraction).
    if random_fraction and random_fraction > 0:
        n_rand = int(round(n_candidates * random_fraction))
        selected_indices = set(selected_indices)
        pool = [i for i in range(len(data['row_id'])) if i not in selected_indices]
        if caps and names is not None:
            used = {}
            for i in selected_indices:
                used[names[i]] = used.get(names[i], 0) + 1
            pool = [i for i in pool if not (names[i] in caps and used.get(names[i], 0) >= int(caps[names[i]]))]
        rng = np.random.default_rng(random_seed if random_seed is not None else 1000 + int(iteration))
        picks = rng.choice(pool, size=min(n_rand, len(pool)), replace=False) if pool else []
        for idx in picks:
            selected_indices.add(int(idx))
            selection_reasons[int(idx)] = 'random'
        print(f"  Random picks: {len(picks)} (random_fraction={random_fraction}) from a pool of {len(pool)}")

    # Build selection info
    selected = []
    for idx in selected_indices:
        c_strain_val = data['c_strain'][idx]
        # source_name column may be absent for legacy runs
        source_name_arr = data.get('source_name')
        if source_name_arr is not None and len(source_name_arr) > idx:
            source_name_val = source_name_arr[idx]
        else:
            source_name_val = None
        kpts_str_arr = data.get('kpts_str')
        koffset_str_arr = data.get('koffset_str')
        ecutwfc_arr = data.get('ecutwfc')
        selected.append({
            'row_id': int(data['row_id'][idx]),
            'source': str(data['source'][idx]),
            # per-source label (compound/material) — None for legacy data
            'source_name': str(source_name_val) if source_name_val else None,
            'db_path': str(data['db_path'][idx]),
            'forces_std': float(data['forces_std'][idx]) if data['forces_std'][idx] is not None else None,
            'forces_max_std': float(data['forces_max_std'][idx]) if data['forces_max_std'][idx] is not None else None,
            'c_strain': float(c_strain_val) if c_strain_val is not None else None,
            'selection_reason': selection_reasons[idx],
            # sampling conditions (for balanced-selection history and reporting)
            'temperature': _opt_float(data['temperature'][idx]) if 'temperature' in data else None,
            'pressure': _opt_float(data['pressure'][idx]) if 'pressure' in data else None,
            # k-grid info for the DFT runner's grouping. Stored as string in DB.
            'kpts_str': (str(kpts_str_arr[idx]) if kpts_str_arr is not None
                         and len(kpts_str_arr) > idx
                         and kpts_str_arr[idx] is not None else None),
            'koffset_str': (str(koffset_str_arr[idx]) if koffset_str_arr is not None
                            and len(koffset_str_arr) > idx
                            and koffset_str_arr[idx] is not None else None),
            # Per-row ecutwfc; None means "use the global ecutwfc fallback".
            'ecutwfc': (float(ecutwfc_arr[idx]) if ecutwfc_arr is not None
                        and len(ecutwfc_arr) > idx
                        and ecutwfc_arr[idx] is not None else None),
            # Backend-specific per-structure settings, passed through untouched.
            'dft_params': (json.loads(data['dft_params'][idx])
                           if data.get('dft_params') is not None
                           and len(data['dft_params']) > idx
                           and data['dft_params'][idx] else None),
        })

    # Sort by uncertainty for display (but selection order doesn't matter for DFT)
    selected.sort(key=lambda x: x['forces_std'] or 0, reverse=True)

    metric_label = 'F_max_std' if sort_key == 'forces_max_std' else 'F_std'
    print(f"\nSelected {len(selected)} structures:")
    print(f"{'Rank':<6}{'Source':<10}{'Row ID':<10}{f'{metric_label} (meV/Å)':<16}{'ε_c (%)':<10}{'Reason':<20}")
    print("-" * 78)

    for rank, s in enumerate(selected, 1):
        metric_val = s.get(sort_key.replace('_std', '_std'), s.get('forces_std'))
        c_strain_pct = s['c_strain'] * 100 if s['c_strain'] is not None else 0
        print(f"{rank:<6}{s['source']:<10}{s['row_id']:<10}"
              f"{metric_val*1000 if metric_val else 0:<16.2f}"
              f"{c_strain_pct:<+10.1f}"
              f"{s['selection_reason']:<20}")

    # Count by source and reason
    npt_count = sum(1 for s in selected if s['source'] == 'npt')
    strained_count = sum(1 for s in selected if s['source'] == 'strained')
    uncertainty_count = sum(1 for s in selected if s['selection_reason'] == 'uncertainty')
    strain_bin_count = sum(1 for s in selected if 'strain_bin' in s['selection_reason'])
    diversity_count = sum(1 for s in selected if s['selection_reason'] == 'diversity')
    quota_npt_count = sum(1 for s in selected if s['selection_reason'] == 'quota_npt')
    quota_strained_count = sum(1 for s in selected if s['selection_reason'] == 'quota_strained')
    quota_shear_count = sum(1 for s in selected if s['selection_reason'] == 'quota_shear')
    quota_biaxial_count = sum(1 for s in selected if s['selection_reason'] == 'quota_biaxial')
    quota_hydro_count = sum(1 for s in selected if s['selection_reason'] == 'quota_hydrostatic')
    quota_uniax_count = sum(1 for s in selected if s['selection_reason'] == 'quota_uniaxial')

    print(f"\nSelection breakdown:")
    print(f"  By source: {npt_count} NPT, {strained_count} strained")
    reason_parts = []
    if quota_npt_count or quota_strained_count:
        reason_parts.append(f"{quota_npt_count} quota_npt, {quota_strained_count} quota_strained")
    cat_parts = []
    if quota_shear_count:
        cat_parts.append(f"{quota_shear_count} shear")
    if quota_biaxial_count:
        cat_parts.append(f"{quota_biaxial_count} biaxial")
    if quota_hydro_count:
        cat_parts.append(f"{quota_hydro_count} hydrostatic")
    if quota_uniax_count:
        cat_parts.append(f"{quota_uniax_count} uniaxial")
    if cat_parts:
        reason_parts.append("strain-cat: " + ", ".join(cat_parts))
    if strain_bin_count:
        reason_parts.append(f"{strain_bin_count} strain-stratified")
    if uncertainty_count:
        reason_parts.append(f"{uncertainty_count} uncertainty")
    if diversity_count:
        reason_parts.append(f"{diversity_count} diversity")
    print(f"  By reason: {', '.join(reason_parts)}")
    if use_diversity:
        print(f"  Diversity filter: {n_before_diversity} → {len(selected)} candidates")

    # Save selection (now includes source info and strain data)
    with open(selection_file, 'w') as f:
        json.dump(selected, f, indent=2)

    # Save full data dict for later analysis
    data_serializable = {k: [x if x is not None else None for x in v.tolist()] for k, v in data.items()}
    data_serializable['_filter_stats'] = {
        'total_accepted': len(data['row_id']),
        'total_rejected': total_rejected,
        'rejection_reasons': dict(all_reasons),
        'ref_volume_per_atom': ref_volume_per_atom,
        'ref_c': ref_c,
        'max_volume_deviation': max_volume_deviation,
        'min_nearest_neighbor': min_nearest_neighbor,
        'npt_accepted': len(data_npt['row_id']),
        'strained_accepted': len(data_strained['row_id']),
    }
    data_serializable['_selection_stats'] = {
        'n_candidates': n_candidates,
        'n_selected': len(selected),
        'n_before_diversity': n_before_diversity,
        'n_uncertainty': uncertainty_count,
        'n_strain_stratified': strain_bin_count,
        'n_diversity': diversity_count,
        'strain_stratified_enabled': use_strain_stratified,
        'strain_stratified_config': strain_stratified_config if use_strain_stratified else None,
        'diversity_enabled': use_diversity,
        'diversity_config': diversity_config if use_diversity else None,
    }
    with open(data_file, 'w') as f:
        json.dump(data_serializable, f, indent=2)

    print(f"\nSelection saved to: {selection_file}")
    print(f"Data saved to: {data_file}")

    return True


# =============================================================================
# Balanced (stratified) selection
# =============================================================================
#
# Config (selection.balance):
#   enabled: true
#   dims: [source_name, source, temperature]   # stratum = tuple of these per-row values
#   temperature_edges: [800, 1300, 1700]       # K; bands  T<800 | 800-1300 | 1300-1700 | >=1700
#   weights:                                   # optional per-dimension multipliers (default 1)
#     source: {npt: 1.0, strained: 1.0}
#     source_name: {b12_120: 0.5}
#   min_uncertainty: 0.04                      # eV/A; a stratum whose max forces_max_std is below
#                                              # this is treated as converged and gets no frames
#
# Target composition: stratum share = product of its dimension weights, normalised over the
# strata present in this iteration's pool. History = all frames selected in earlier iterations
# (selected_ids.json), so the allocation fills the strata that are furthest below target.
# Per-structure caps (selection.source_name_max) are honoured.

def _opt_float(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _temperature_band(T, edges):
    if T is None:
        return 'T?'
    T = float(T)
    lo = None
    for e in edges:
        if T < e:
            return f"T<{e:g}" if lo is None else f"T{lo:g}-{e:g}"
        lo = e
    return f"T>={lo:g}" if lo is not None else "T"


def _balance_dims(cfg):
    return list(cfg.get('dims', ['source_name', 'source', 'temperature']))


def _stratum_of(rec, cfg):
    edges = cfg.get('temperature_edges', [800, 1300, 1700])
    key = []
    for d in _balance_dims(cfg):
        v = rec.get(d)
        if d == 'temperature':
            v = _temperature_band(v, edges)
        elif d == 'pressure':
            v = 'P?' if v is None else f"{float(v):g}GPa"
        key.append(str(v))
    return tuple(key)


def _stratum_weight(stratum, cfg):
    w = 1.0
    weights = cfg.get('weights') or {}
    for d, v in zip(_balance_dims(cfg), stratum):
        w *= float((weights.get(d) or {}).get(v, 1.0))
    return w


def _balance_history(base_dir, npt_subdir, iteration, cfg):
    """Stratum counts of everything selected in iterations 1..iteration-1."""
    counts = Counter()
    dbs = {}
    for it in range(1, int(iteration)):
        f = Path(base_dir) / npt_subdir / str(it) / 'selected_ids.json'
        if not f.exists():
            continue
        with open(f) as fh:
            sel = json.load(fh)
        for e in sel:
            if not isinstance(e, dict):
                continue
            rec = {'source': e.get('source'), 'source_name': e.get('source_name'),
                   'temperature': e.get('temperature'), 'pressure': e.get('pressure')}
            if rec['temperature'] is None and e.get('db_path') and e.get('row_id') is not None:
                try:   # older selections did not store the conditions: read them back
                    db = dbs.setdefault(e['db_path'], connect(e['db_path']))
                    kv = db.get(id=int(e['row_id'])).key_value_pairs
                    rec['temperature'] = kv.get('temperature')
                    rec['pressure'] = kv.get('pressure')
                except Exception:
                    pass
            counts[_stratum_of(rec, cfg)] += 1
    return counts


def _balanced_select(data, n, cfg, hist, caps, key_for_row):
    """Sequential apportionment: each slot goes to the stratum furthest below its target
    share of (history + slots handed out so far); within a stratum, highest uncertainty first."""
    N = len(data['row_id'])
    strata = [_stratum_of({'source': data['source'][i], 'source_name': data['source_name'][i],
                           'temperature': data['temperature'][i], 'pressure': data['pressure'][i]}, cfg)
              for i in range(N)]

    def _num(v):
        try:
            return float(v) if v is not None else -np.inf
        except (TypeError, ValueError):
            return -np.inf

    rank = np.array([_num(data[key_for_row(i)][i]) for i in range(N)])
    absu = np.array([_num(data['forces_max_std'][i]) for i in range(N)])
    pool = defaultdict(list)
    for i, st in enumerate(strata):
        pool[st].append(i)
    for st in pool:
        pool[st].sort(key=lambda i: -rank[i])

    thr = cfg.get('min_uncertainty')
    converged = {st for st in pool if thr is not None and absu[pool[st]].max() < float(thr)}
    active = [st for st in pool if st not in converged]
    w = {st: _stratum_weight(st, cfg) for st in active}
    W = sum(w.values()) or 1.0
    H = sum(hist.get(st, 0) for st in active)
    names = data['source_name']
    name_of = {st: names[pool[st][0]] for st in active}
    given, used, ptr, chosen = Counter(), Counter(), Counter(), []
    for k in range(int(n)):
        best, best_score = None, -np.inf
        for st in active:
            if ptr[st] >= len(pool[st]) or w[st] <= 0:
                continue
            nm = name_of[st]
            if nm in caps and used[nm] >= int(caps[nm]):
                continue
            score = w[st] / W * (H + k + 1) - (hist.get(st, 0) + given[st])
            if score > best_score:
                best, best_score = st, score
        if best is None:
            break
        i = pool[best][ptr[best]]
        ptr[best] += 1
        given[best] += 1
        used[name_of[best]] += 1
        chosen.append(i)

    dims = _balance_dims(cfg)
    print(f"\n--- Balanced selection over {dims} ---")
    print(f"  {'stratum':42s} {'hist':>5s} {'pool':>5s} {'target':>7s} {'picked':>6s} {'max F_std':>9s}")
    for st in sorted(pool, key=lambda t: tuple(map(str, t))):
        tgt = f"{100 * w[st] / W:5.1f}%" if st in w else "  conv" if st in converged else "    -"
        print(f"  {' | '.join(st):42s} {hist.get(st, 0):5d} {len(pool[st]):5d} {tgt:>7s} "
              f"{given[st]:6d} {1000 * absu[pool[st]].max():7.0f}meV")
    if converged:
        print(f"  converged strata (max forces_max_std < {thr}): {len(converged)}")
    return chosen
