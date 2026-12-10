"""
NPT/NVT MD Sampling Module

Runs molecular dynamics with ensemble uncertainty estimation.
Collects high-uncertainty structures for DFT calculations.

Supports:
- NPT sampling with Nosé-Hoover thermostat + Parrinello-Rahman barostat
- NVT strained structure sampling for elastic constants training
- Multi-structure sampling: a list of structure entries (name, path, supercell,
  k-grid, ecutwfc, strained, enabled), each sampled through the full grid and
  tagged per-row with provenance for the selector / DFT runner.
- Parallel per-structure workers: when ``parallel_workers > 1`` each enabled
  structure is sampled in its own subprocess (``sample_single`` /
  ``sample_single_strained``) writing a per-structure DB, merged afterwards.
- NPT cell-drift / pathological-slowdown guards around every ``dyn.run`` segment.
- Adaptive (T, P) weighting from the previous iteration's uncertainty.
"""

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from ase import Atoms, units
from ase.build import make_supercell
from ase.db import connect
from ase.io import read, write
from ase.md.npt import NPT
from ase.md.langevin import Langevin
from ase.md.nptberendsen import Inhomogeneous_NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution


# =============================================================================
# STRUCTURE-LIST NORMALIZATION
# =============================================================================

def _normalize_structures(
    structures: Optional[List[Dict]],
    legacy_path: Optional[str],
    default_kpts: Tuple[int, int, int] = (4, 4, 4),
    default_koffset: Tuple[int, int, int] = (0, 0, 0),
    default_ecutwfc: Optional[float] = None,
    legacy_name: str = 'structure',
) -> List[Dict]:
    """
    Build a normalized list of enabled structure entries.

    Accepts either the new multi-structure list from config or a single legacy
    path. Filters disabled entries and applies defaults. Each entry in the
    returned list has keys:
      name, path, supercell (tuple), kpts (tuple), koffset (tuple),
      ecutwfc (float or None), strained (bool).

    When ``ecutwfc`` is None on an entry, downstream DFT runners fall back to the
    global plane-wave cutoff.

    Args:
        structures: New multi-structure spec (list of dicts) or None.
        legacy_path: Single-structure fallback path (used when structures is None).
        default_kpts: Default k-grid for entries that omit it.
        default_koffset: Default grid shift for entries that omit it.
        default_ecutwfc: Default plane-wave cutoff for entries that omit it.
        legacy_name: source_name tag for the single legacy structure.

    Returns:
        List of normalized, enabled structure entries.
    """
    if structures:
        enabled = [s for s in structures if s.get('enabled', True)]
        if not enabled:
            raise ValueError("sampling.structures has no enabled entries")
        normalized = []
        for s in enabled:
            normalized.append({
                'name': s['name'],
                'path': s['path'],
                'supercell': tuple(s.get('supercell', [1, 1, 1])),
                'kpts': tuple(s.get('kpts', default_kpts)),
                'koffset': tuple(s.get('koffset', default_koffset)),
                'ecutwfc': (
                    float(s['ecutwfc']) if s.get('ecutwfc') is not None
                    else default_ecutwfc
                ),
                'strained': bool(s.get('strained', False)),
                'dft_params': dict(s.get('dft_params') or {}),
            })
        return normalized

    if legacy_path is None:
        raise ValueError(
            "No structures provided: pass sampling.structures or legacy "
            "relaxed_structure_path"
        )
    # Legacy single-structure mode
    return [{
        'name': legacy_name,
        'path': legacy_path,
        'supercell': (1, 1, 1),
        'kpts': tuple(default_kpts),
        'koffset': tuple(default_koffset),
        'ecutwfc': default_ecutwfc,
        'strained': True,
        'dft_params': {},
    }]


# =============================================================================
# MD STABILITY GUARDS
# =============================================================================

class _NonFiniteStateError(RuntimeError):
    """Raised when MD produced NaN/Inf in positions/cell/momenta — silent ASE
    NPT drift at extreme conditions that ASE itself does not catch."""


class _StepTooSlowError(RuntimeError):
    """Raised when a single dyn.run segment took >K× the running median.
    Indicates NPT integrator pathology that doesn't produce NaN but cripples
    per-step throughput. Caught by the same except clause as NaN/Inf."""


class _StepTimeMonitor:
    """Tracks wall time per dyn.run segment within ONE process.

    First ``bootstrap_n`` segments are recorded but not checked. After that,
    any segment exceeding ``k * median(prior durations)`` raises
    _StepTooSlowError. Median (not mean) — robust to occasional slow segments.

    Tuning via env vars:
      - AL_STEPTIME_K (float, default 5.0): slowdown factor.
      - AL_STEPTIME_BOOTSTRAP (int, default 5): segments before check engages.
    """

    def __init__(self, k: Optional[float] = None, bootstrap_n: Optional[int] = None):
        self.k = k if k is not None else float(os.environ.get('AL_STEPTIME_K', 5.0))
        self.bootstrap_n = bootstrap_n if bootstrap_n is not None else int(
            os.environ.get('AL_STEPTIME_BOOTSTRAP', 5)
        )
        self.durations: List[float] = []

    def observe(self, duration_s: float) -> None:
        """Record a segment duration without raising."""
        if duration_s > 0 and np.isfinite(duration_s):
            self.durations.append(duration_s)

    def check(self, duration_s: float, where: str = '') -> None:
        """Record + check. Raises _StepTooSlowError when threshold exceeded."""
        if not (duration_s > 0 and np.isfinite(duration_s)):
            return
        if len(self.durations) >= self.bootstrap_n:
            med = float(np.median(self.durations))
            limit = self.k * med
            if duration_s > limit:
                raise _StepTooSlowError(
                    f'segment took {duration_s:.1f}s > {self.k}x median '
                    f'({med:.1f}s) at {where}'
                )
        self.durations.append(duration_s)


def _check_atoms_finite(atoms: Atoms, where: str) -> None:
    """Raise if any position/cell/momenta element is not finite. Cheap
    (microseconds); call after every MD segment to detect silent blowup."""
    if (not np.all(np.isfinite(atoms.get_positions()))
            or not np.all(np.isfinite(atoms.get_cell()[:]))
            or not np.all(np.isfinite(atoms.get_momenta()))):
        raise _NonFiniteStateError(f'NaN/Inf detected after {where}')


def _build_initial_atoms(entry: Dict) -> Atoms:
    """Read structure, build supercell, and put in NPT-compatible cell shape."""
    atoms = read(entry['path'])
    sx, sy, sz = entry['supercell']
    if (sx, sy, sz) != (1, 1, 1):
        atoms = make_supercell(atoms, np.diag([sx, sy, sz]))
    atoms = ensure_standard_cell(atoms)
    return atoms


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


# =============================================================================
# PER-STRUCTURE DB MERGE + PARALLEL DISPATCH
# =============================================================================

def _merge_per_structure_dbs(canonical_db: Path, worker_dbs: List[Path],
                             delete_source: bool = True) -> int:
    """
    Merge per-worker DBs into the canonical uncertainty.db.

    Preserves all key_value_pairs including source_name/kpts_str etc.
    Returns the number of rows merged.
    """
    total = 0
    with connect(str(canonical_db)) as target:
        for src_path in worker_dbs:
            if not src_path.exists():
                print(f"  WARN: worker DB {src_path} missing, skipping.")
                continue
            with connect(str(src_path)) as src:
                for row in src.select():
                    kvps = dict(row.key_value_pairs)
                    target.write(row.toatoms(), **kvps)
                    total += 1
            if delete_source:
                src_path.unlink()
    return total


def _run_parallel_sampling(
    entries: List[Dict],
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    conditions: List[Tuple[int, int]],
    convergence: Dict[str, float],
    timestep_fs: float,
    equilibration_steps: int,
    production_steps: int,
    sample_interval: int,
    condition_weights: np.ndarray,
    parallel_workers: int,
    npt_subdir: str = 'npt_active_learning',
    poll_interval: int = 10,
    calculator_kwargs: Optional[Dict] = None,
) -> Path:
    """
    Launch one subprocess per structure (up to ``parallel_workers`` concurrent)
    via the ``sample_single`` worker CLI, then merge per-structure DBs into the
    canonical uncertainty.db.

    Returns path to the canonical uncertainty.db.
    """
    output_dir = base_dir / npt_subdir / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_db = output_dir / 'uncertainty.db'

    # Clamp worker count to number of structures
    n_workers = min(parallel_workers, len(entries))
    print(f"\nParallel sampling: {n_workers} concurrent worker(s) for "
          f"{len(entries)} structure(s)")

    # Write one job file per structure
    jobs_dir = output_dir / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=True)

    worker_dbs: List[Path] = []
    pending: List[Dict] = []   # queue of jobs not yet launched
    for entry in entries:
        job = {
            'base_dir': str(base_dir),
            'iteration': iteration,
            'seeds': list(seeds),
            'calculator_kwargs': dict(calculator_kwargs or {}),
            'npt_subdir': npt_subdir,
            'entry': {
                'name': entry['name'],
                'path': entry['path'],
                'supercell': list(entry['supercell']),
                'kpts': list(entry['kpts']),
                'koffset': list(entry['koffset']),
                'dft_params': dict(entry.get('dft_params') or {}),
                'ecutwfc': (
                    float(entry['ecutwfc']) if entry.get('ecutwfc') is not None
                    else None
                ),
            },
            'conditions': [list(c) for c in conditions],
            'convergence': dict(convergence),
            'timestep_fs': timestep_fs,
            'equilibration_steps': equilibration_steps,
            'production_steps': production_steps,
            'sample_interval': sample_interval,
            'condition_weights': [float(w) for w in condition_weights],
        }
        job_path = jobs_dir / f"job_{entry['name']}.json"
        job_path.write_text(json.dumps(job, indent=2))
        pending.append({'entry': entry, 'job_path': job_path})
        worker_dbs.append(output_dir / f"uncertainty_{entry['name']}.db")

    # Launch workers up to n_workers concurrency
    active = {}  # pid -> dict(proc, entry, log_file)
    completed = []
    failed = []

    def _launch(job_info):
        entry = job_info['entry']
        log_path = output_dir / f"sample_{entry['name']}.log"
        log_file = open(log_path, 'w')
        cmd = [
            sys.executable, '-m', 'kvorum.sample_single',
            str(job_info['job_path']),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(base_dir),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        active[proc.pid] = {'proc': proc, 'entry': entry, 'log_file': log_file}
        print(f"  Launched [{entry['name']}] (PID: {proc.pid}, log: {log_path.name})")

    # Fill initial slots
    while pending and len(active) < n_workers:
        _launch(pending.pop(0))

    # Poll until all done
    print(f"\nPolling workers every {poll_interval}s...")
    while active or pending:
        time.sleep(poll_interval)
        done_pids = []
        for pid, info in active.items():
            rc = info['proc'].poll()
            if rc is None:
                continue
            info['log_file'].close()
            if rc == 0:
                completed.append(info['entry']['name'])
                print(f"  [{info['entry']['name']}] finished OK (pid {pid})")
            else:
                failed.append(info['entry']['name'])
                print(f"  [{info['entry']['name']}] FAILED (pid {pid}, rc {rc}) "
                      f"— see sample_{info['entry']['name']}.log")
            done_pids.append(pid)
        for pid in done_pids:
            del active[pid]
        # Launch replacements
        while pending and len(active) < n_workers:
            _launch(pending.pop(0))

        if active:
            names = [info['entry']['name'] for info in active.values()]
            print(f"  ...still running: {names} "
                  f"({len(completed)} done, {len(pending)} queued)")

    print(f"\nAll workers finished. Completed: {completed}, failed: {failed}")

    # Merge per-structure DBs into canonical
    if canonical_db.exists():
        # Starting from scratch: remove stale canonical (merge would double)
        canonical_db.unlink()
    print(f"\nMerging {len(worker_dbs)} per-structure DB(s) into {canonical_db.name}...")
    total = _merge_per_structure_dbs(canonical_db, worker_dbs, delete_source=True)
    print(f"  Merged {total} rows.")

    return canonical_db


def _run_parallel_strained_sampling(
    entries: List[Dict],
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    temperatures: List[int],
    convergence: Dict[str, float],
    timestep_fs: float,
    equilibration_steps: int,
    samples_per_strain: int,
    sample_interval: int,
    parallel_workers: int,
    strained_subdir: str = 'strained_sampling',
    poll_interval: int = 10,
    strain_magnitudes: Optional[List[float]] = None,
    include_random_strains: bool = True,
    include_tensile_strains: bool = True,
    calculator_kwargs: Optional[Dict] = None,
) -> Path:
    """
    Strained-sampling twin of ``_run_parallel_sampling``. Launches one subprocess
    per strain-eligible structure (up to ``parallel_workers`` concurrent) via the
    ``sample_single_strained`` worker CLI, then merges per-structure DBs into the
    canonical ``{strained_subdir}/{iter}/uncertainty.db``.

    Returns path to the canonical uncertainty.db.
    """
    output_dir = base_dir / strained_subdir / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_db = output_dir / 'uncertainty.db'

    n_workers = min(parallel_workers, len(entries))
    print(f"\nParallel strained sampling: {n_workers} concurrent worker(s) "
          f"for {len(entries)} structure(s)")

    jobs_dir = output_dir / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=True)

    worker_dbs: List[Path] = []
    pending: List[Dict] = []
    for entry in entries:
        job = {
            'base_dir': str(base_dir),
            'iteration': iteration,
            'seeds': list(seeds),
            'calculator_kwargs': dict(calculator_kwargs or {}),
            'strained_subdir': strained_subdir,
            'entry': {
                'name': entry['name'],
                'path': entry['path'],
                'supercell': list(entry['supercell']),
                'kpts': list(entry['kpts']),
                'koffset': list(entry['koffset']),
                'dft_params': dict(entry.get('dft_params') or {}),
                'ecutwfc': (
                    float(entry['ecutwfc']) if entry.get('ecutwfc') is not None
                    else None
                ),
            },
            'temperatures': [int(t) for t in temperatures],
            'convergence': dict(convergence),
            'timestep_fs': timestep_fs,
            'equilibration_steps': equilibration_steps,
            'samples_per_strain': samples_per_strain,
            'sample_interval': sample_interval,
            'strain_magnitudes': strain_magnitudes,
            'include_random': include_random_strains,
            'include_tensile': include_tensile_strains,
        }
        job_path = jobs_dir / f"job_{entry['name']}.json"
        job_path.write_text(json.dumps(job, indent=2))
        pending.append({'entry': entry, 'job_path': job_path})
        worker_dbs.append(output_dir / f"uncertainty_{entry['name']}.db")

    active = {}
    completed = []
    failed = []

    def _launch(job_info):
        entry = job_info['entry']
        log_path = output_dir / f"strained_{entry['name']}.log"
        log_file = open(log_path, 'w')
        cmd = [
            sys.executable, '-m', 'kvorum.sample_single_strained',
            str(job_info['job_path']),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(base_dir),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        active[proc.pid] = {'proc': proc, 'entry': entry, 'log_file': log_file}
        print(f"  Launched [{entry['name']}] (PID: {proc.pid}, "
              f"log: {log_path.name})")

    while pending and len(active) < n_workers:
        _launch(pending.pop(0))

    print(f"\nPolling strained workers every {poll_interval}s...")
    while active or pending:
        time.sleep(poll_interval)
        done_pids = []
        for pid, info in active.items():
            rc = info['proc'].poll()
            if rc is None:
                continue
            info['log_file'].close()
            if rc == 0:
                completed.append(info['entry']['name'])
                print(f"  [{info['entry']['name']}] finished OK (pid {pid})")
            else:
                failed.append(info['entry']['name'])
                print(f"  [{info['entry']['name']}] FAILED (pid {pid}, rc {rc}) "
                      f"— see strained_{info['entry']['name']}.log")
            done_pids.append(pid)
        for pid in done_pids:
            del active[pid]
        while pending and len(active) < n_workers:
            _launch(pending.pop(0))
        if active:
            names = [info['entry']['name'] for info in active.values()]
            print(f"  ...still running: {names} "
                  f"({len(completed)} done, {len(pending)} queued)")

    print(f"\nAll strained workers finished. "
          f"Completed: {completed}, failed: {failed}")

    if canonical_db.exists():
        canonical_db.unlink()
    print(f"\nMerging {len(worker_dbs)} per-structure DB(s) into "
          f"{canonical_db.name}...")
    total = _merge_per_structure_dbs(canonical_db, worker_dbs, delete_source=True)
    print(f"  Merged {total} rows.")

    return canonical_db


# =============================================================================
# ADAPTIVE T-P WEIGHTING
# =============================================================================

def _get_adaptive_weights(
    base_dir: Path,
    iteration: int,
    conditions: List[Tuple[int, int]],
    convergence: Dict[str, float],
    npt_subdir: str = 'npt_active_learning',
) -> np.ndarray:
    """
    Weight P-T conditions by previous iteration's uncertainty.

    High-uncertainty conditions get more production steps (up to 3x),
    well-converged conditions get fewer (down to 0.25x).
    Conditions where ALL metrics were below 50% threshold are heavily reduced.

    Returns array of weights (one per condition), mean-normalized.
    """
    if iteration < 2:
        return np.ones(len(conditions))

    # Try to load previous iteration's uncertainty data
    prev_data_path = (base_dir / npt_subdir / str(iteration - 1)
                      / 'uncertainty_data.json')
    if not prev_data_path.exists():
        print("  Adaptive sampling: no previous uncertainty data, using uniform weights")
        return np.ones(len(conditions))

    with open(prev_data_path) as f:
        prev_data = json.load(f)

    # Skip metadata keys
    if not isinstance(prev_data, list):
        # Data is stored as dict with array values + metadata keys
        # Reconstruct per-sample records from the arrays
        n_samples = len(prev_data.get('forces_std', []))
        if n_samples == 0:
            return np.ones(len(conditions))

        # We don't have per-condition labels in the data file,
        # so fall back to using the uncertainty.db directly
        prev_db_path = (base_dir / npt_subdir / str(iteration - 1)
                        / 'uncertainty.db')
        if not prev_db_path.exists():
            return np.ones(len(conditions))

        db = connect(str(prev_db_path))

        # Group uncertainty by (T, P) condition
        condition_forces_std = defaultdict(list)
        for row in db.select():
            T = row.get('temperature')
            P = row.get('pressure')
            f_std = row.get('forces_max_std', row.get('forces_std', 0))
            if T is not None and P is not None:
                condition_forces_std[(int(T), int(P))].append(f_std)

        if not condition_forces_std:
            return np.ones(len(conditions))

        forces_thr = convergence.get('forces_std', 0.04)

        weights = []
        for T, P in conditions:
            key = (int(T), int(P))
            if key in condition_forces_std:
                mean_unc = np.mean(condition_forces_std[key])
                # Ratio to threshold: >1 means not converged, <0.5 means well converged
                ratio = mean_unc / forces_thr
                weights.append(ratio)
            else:
                # Never sampled = high priority
                weights.append(3.0)

        weights = np.array(weights, dtype=float)
        # Normalize so mean=1, then clip to [0.25, 3.0]
        weights = weights / weights.mean() if weights.mean() > 0 else weights
        weights = np.clip(weights, 0.25, 3.0)

        n_reduced = (weights < 0.5).sum()
        n_boosted = (weights > 1.5).sum()
        print(f"  Adaptive sampling: {n_reduced} conditions reduced, "
              f"{n_boosted} boosted, {len(conditions) - n_reduced - n_boosted} unchanged")

        return weights

    return np.ones(len(conditions))


# =============================================================================
# NPT SAMPLING
# =============================================================================

def run_sampling(
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    conditions: List[Tuple[int, int]],
    convergence: Dict[str, float],
    relaxed_structure_path: Optional[str] = None,
    structures: Optional[List[Dict]] = None,
    timestep_fs: float = 1.0,
    equilibration_steps: int = 500,
    production_steps: int = 2000,
    sample_interval: int = 50,
    adaptive_sampling: bool = False,
    parallel_workers: int = 1,
    npt_subdir: str = 'npt_active_learning',
    built_subdir: str = 'built_models',
    legacy_name: str = 'structure',
    calculator_factory: Optional[Callable[[Path, int, str], 'Calculator']] = None,
    assessor_class: Optional[type] = None,
    calculator_kwargs: Optional[Dict] = None,
) -> bool:
    """
    Run NPT MD and collect ensemble uncertainties.

    Accepts either a list of structure dicts (``structures``) or a single legacy
    path (``relaxed_structure_path``). When multiple structures are provided, each
    one is run through the full (T, P) grid; all samples land in the same
    uncertainty.db with a ``source_name`` tag on the row.

    Args:
        base_dir: Base directory for active learning output
        iteration: Current iteration number
        seeds: List of model seeds (for ensemble)
        conditions: List of (temperature_K, pressure_GPa) tuples
        convergence: Dict with 'energy_std', 'forces_std', 'stress_std' thresholds
        relaxed_structure_path: Legacy single-structure starting path
        structures: New multi-structure spec (list of entry dicts). Each entry:
            {name, path, supercell, kpts, koffset, ecutwfc, strained, enabled}
        timestep_fs: MD timestep in femtoseconds
        equilibration_steps: Number of equilibration steps per condition
        production_steps: Number of production steps per condition
        sample_interval: Steps between samples
        adaptive_sampling: Reweight production steps per (T, P) from the previous
            iteration's uncertainty (uniform fallback for iters 0-1)
        parallel_workers: Max concurrent per-structure subprocesses; 1 (default)
            runs the sequential in-process path
        npt_subdir: Output subdirectory for NPT sampling
        built_subdir: Subdirectory holding compiled ensemble models
        legacy_name: source_name tag used in single-structure legacy mode
        calculator_factory: Optional factory(model_path, seed, device) -> Calculator.
            If None, uses NequIP compiled models. Sequential path only.
        assessor_class: Optional uncertainty assessor class. If None, uses
            MLPUncertainityAssessor. Sequential path only.

    Returns:
        True when sampling is complete

    Note:
        The parallel path (``parallel_workers > 1`` with multiple structures)
        always uses NequIP compiled models + MLPUncertainityAssessor in the
        worker subprocesses; ``calculator_factory`` / ``assessor_class`` apply to
        the sequential path only (callables cannot be serialized into job JSONs).
    """
    print(f"\n{'='*60}")
    print(f"PHASE: SAMPLE (Iteration {iteration})")
    print(f"{'='*60}")

    entries = _normalize_structures(
        structures, relaxed_structure_path, legacy_name=legacy_name
    )
    print(f"\nStructures to sample ({len(entries)}):")
    for e in entries:
        print(f"  - {e['name']}: supercell={e['supercell']}, "
              f"kpts={e['kpts']}, koffset={e['koffset']}")

    output_dir = Path(base_dir) / npt_subdir / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = output_dir / 'uncertainty.db'
    candidates_path = output_dir / 'dft_candidates.xyz'

    # Check if already done
    if db_path.exists() and candidates_path.exists():
        db = connect(str(db_path))
        if len(db) > 0:
            print(f"Sampling already complete ({len(db)} samples), skipping...")
            return True

    # Pre-compute adaptive weights in parent (workers need these passed down)
    if adaptive_sampling:
        condition_weights_np = _get_adaptive_weights(
            base_dir, iteration, conditions, convergence, npt_subdir=npt_subdir
        )
    else:
        condition_weights_np = np.ones(len(conditions))

    # ------------------------------------------------------------------
    # PARALLEL PATH: spawn one subprocess per structure via sample_single
    # ------------------------------------------------------------------
    if parallel_workers > 1 and len(entries) > 1:
        _run_parallel_sampling(
            entries=entries,
            base_dir=Path(base_dir),
            iteration=iteration,
            seeds=seeds,
            conditions=conditions,
            convergence=convergence,
            timestep_fs=timestep_fs,
            equilibration_steps=equilibration_steps,
            production_steps=production_steps,
            sample_interval=sample_interval,
            condition_weights=condition_weights_np,
            parallel_workers=parallel_workers,
            calculator_kwargs=calculator_kwargs,
            npt_subdir=npt_subdir,
        )
        # Canonical DB is now populated; fall through to candidate-export block.
        # Load it to count samples and grade.
        with connect(str(db_path)) as db:
            total_samples = len(db)

        # Grade all entries so is_uncertain flag is set (matches sequential path).
        # Workers already wrote uncertainty_std values to each row's key_value_pairs
        # via assessor.run; we just need to threshold them and set is_uncertain.
        # Skip the assessor entirely here — it requires >=2 calculators in
        # __init__ even though grade() itself doesn't use any model.
        print("\nGrading merged DB...")
        energy_thr = convergence['energy_std']
        forces_thr = convergence['forces_std']
        stress_thr = convergence['stress_std']
        graded = 0
        with connect(str(db_path)) as db:
            for row in db.select():
                e_std = row.get('energy_std')
                f_std = row.get('forces_std')
                s_std = row.get('stress_std')
                is_uncertain = (
                    (e_std is not None and e_std > energy_thr) or
                    (f_std is not None and f_std > forces_thr) or
                    (s_std is not None and s_std > stress_thr)
                )
                db.update(row.id, is_uncertain=is_uncertain)
                graded += 1
        print(f"  Graded {graded} rows.")

        # Export uncertain candidates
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
        if total_samples > 0:
            print(f"\nTotal: {total_samples} samples, {total_uncertain} uncertain "
                  f"({100*total_uncertain/total_samples:.1f}%)")
        else:
            print(f"\nTotal: 0 samples")
        print(f"Candidates saved to: {candidates_path}")
        return True

    # ------------------------------------------------------------------
    # SEQUENTIAL PATH (parallel_workers <= 1 or single structure)
    # ------------------------------------------------------------------
    # Lazy imports for GPU modules
    import torch
    from kvorum.assessor import MLPUncertainityAssessor

    if assessor_class is None:
        assessor_class = MLPUncertainityAssessor

    # Load models
    built_dir = Path(base_dir) / built_subdir / str(iteration)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\nLoading {len(seeds)} ensemble models on {device}...")
    calculators = []

    if calculator_factory is None:
        # Default: NequIP compiled models
        from .nequip_backend import load_calculator
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = load_calculator(model_path, device, **(calculator_kwargs or {}))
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

    # Thresholds
    energy_thr = convergence['energy_std']
    forces_thr = convergence['forces_std']
    stress_thr = convergence['stress_std']

    print(f"Thresholds: E<{energy_thr*1000:.1f}meV, F<{forces_thr*1000:.1f}meV/Å, S<{stress_thr*1000:.2f}meV/Å³")

    timestep = timestep_fs * units.fs
    total_samples = 0

    # Use the weights pre-computed above (single source of truth for both paths)
    condition_weights = condition_weights_np

    md_calculator = calculators[0]

    # Per-structure outer loop
    for entry_idx, entry in enumerate(entries):
        struct_name = entry['name']
        atoms_initial = _build_initial_atoms(entry)
        ref_volume_per_atom = atoms_initial.get_volume() / len(atoms_initial)

        # Per-structure step-time monitor (catches NPT pathological slowdowns
        # that don't trigger NaN/Inf but cripple per-step throughput).
        # Reset between structures because per-segment baseline differs by cell size.
        step_monitor = _StepTimeMonitor()

        print(f"\n{'-'*60}")
        print(f"Structure [{entry_idx+1}/{len(entries)}]: {struct_name}")
        print(f"  {len(atoms_initial)} atoms, ref V/atom={ref_volume_per_atom:.3f} Å³")
        print(f"  Step-time monitor: K={step_monitor.k:.1f}, "
              f"bootstrap_n={step_monitor.bootstrap_n}")
        print(f"{'-'*60}")

        for i, (temperature, pressure) in enumerate(conditions):
            # Scale production steps by adaptive weight
            cond_production_steps = max(
                sample_interval,  # at least one sample
                int(production_steps * condition_weights[i])
            )
            weight_str = f" (weight={condition_weights[i]:.2f})" if adaptive_sampling else ""
            print(f"\n[{struct_name} {i+1}/{len(conditions)}] T={temperature}K, P={pressure}GPa, "
                  f"steps={cond_production_steps}{weight_str}")

            atoms = atoms_initial.copy()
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
            try:
                dyn.run(equilibration_steps)
                _check_atoms_finite(atoms, 'equilibration')
            except (TypeError, RuntimeError, np.linalg.LinAlgError,
                    _NonFiniteStateError) as err:
                print(f"  !! NPT equilibration failed: {type(err).__name__}: {err}")
                print(f"  !! Skipping this (T,P) entirely.")
                continue

            # Production
            print(f"  Sampling ({cond_production_steps} steps)...")
            condition_samples = 0
            aborted = False

            for step in range(0, cond_production_steps, sample_interval):
                # Three failure modes we guard against:
                # 1. Explicit TypeError/RuntimeError/LinAlgError — ASE NPT can
                #    drift to a non-triangular cell at extreme (T,P) conditions,
                #    causing _maketriangular to return None and raising
                #    TypeError in dyn.step().
                # 2. Silent NaN/Inf — ASE NPT emits RuntimeWarning and keeps
                #    spinning indefinitely on degenerate math. We explicitly
                #    check after each run.
                # 3. Pathological slowdown — segment time grows >K× the median
                #    without producing NaN. Step-time monitor raises
                #    _StepTooSlowError after bootstrap.
                try:
                    t0 = time.monotonic()
                    dyn.run(sample_interval)
                    _check_atoms_finite(atoms, f'production@{step}')
                    step_monitor.check(
                        time.monotonic() - t0,
                        where=f'T={temperature}K P={pressure}GPa step={step+sample_interval}',
                    )
                except (TypeError, RuntimeError, np.linalg.LinAlgError,
                        _NonFiniteStateError, _StepTooSlowError) as err:
                    aborted = True
                    print(f"  !! NPT failed at step {step+sample_interval}: "
                          f"{type(err).__name__}: {err}")
                    print(f"  !! Aborting (T={temperature}K, P={pressure}GPa) "
                          f"after {condition_samples} samples; continuing.")
                    break

                current_atoms = atoms.copy()
                current_atoms.info['temperature'] = temperature
                current_atoms.info['pressure'] = pressure
                current_atoms.info['md_step'] = step + sample_interval
                current_atoms.info['volume_per_atom'] = atoms.get_volume() / len(atoms)

                result = assessor.run(
                    current_atoms, energy=True, forces=True, stress=True
                )
                # Augment DB row with metadata not carried through assessor.
                # assessor.run stores only uncertainty kvps; we update with
                # source tagging and physical metadata for selector/dft_runner.
                kvps = dict(
                    source_name=struct_name,
                    ref_volume_per_atom=ref_volume_per_atom,
                    kpts_str=str(entry['kpts']),
                    koffset_str=str(entry['koffset']),
                    temperature=int(temperature),
                    pressure=int(pressure),
                )
                if entry.get('dft_params'):
                    # opaque per-structure settings for the DFT backend
                    kvps['dft_params'] = json.dumps(entry['dft_params'], sort_keys=True)
                if entry.get('ecutwfc') is not None:
                    # Stored as float in kvp; dft_runner reads it back per-row
                    # so candidates with different cutoffs get separate QE groups.
                    kvps['ecutwfc'] = float(entry['ecutwfc'])
                with connect(str(db_path)) as db:
                    db.update(result['row_id'], **kvps)

                condition_samples += 1
                total_samples += 1

            vol = atoms.get_volume() / len(atoms)
            status = " [ABORTED]" if aborted else ""
            print(f"  Vol: {vol:.3f} Å³/atom, Samples: {condition_samples}{status}")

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

    if total_samples > 0:
        print(f"\nTotal: {total_samples} samples, {total_uncertain} uncertain "
              f"({100*total_uncertain/total_samples:.1f}%)")
    else:
        print(f"\nTotal: 0 samples (no enabled structures)")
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
        strain_magnitudes: List of strain magnitudes. Default is the
            comprehensive set [-0.05, -0.025, -0.01, -0.005, 0.005, 0.01,
            0.025, 0.05] used for elastic-constant training.
        include_random: Include random combined strains for generalization
        include_tensile: Include progressive uniaxial tension (failure path)
        random_seed: Seed for random strain generation

    Returns:
        Tuple of (strain_matrices, descriptions)
    """
    strains = []
    descriptions = []

    if strain_magnitudes is None:
        # Comprehensive magnitudes covering the elastic-constants range
        strain_magnitudes = [-0.05, -0.025, -0.01, -0.005, 0.005, 0.01, 0.025, 0.05]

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
    for mag in strain_magnitudes:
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
) -> Tuple[List[Atoms], List[int]]:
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
        Tuple of (uncertain_structures, all_row_ids):
          uncertain_structures: list of uncertain Atoms (with uncertainty metadata)
          all_row_ids: list of every DB row_id written during this call (in order).
            Callers use these to augment rows with source / strain tags.

    Note:
        The return type changed from a bare list (pre-sync) to a
        (uncertain_structures, all_row_ids) tuple so callers can tag every row,
        not just the uncertain ones. External callers that only need the
        uncertain structures should unpack the first element.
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
    all_row_ids = []

    for _ in range(n_samples):
        dyn.run(sample_interval)

        current_atoms = atoms_run.copy()
        result = assessor.run(current_atoms, energy=True, forces=True, stress=True)
        all_row_ids.append(result['row_id'])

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

    return uncertain_structures, all_row_ids


def run_strained_sampling(
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    temperatures: List[int],
    convergence: Dict[str, float],
    relaxed_structure_path: Optional[str] = None,
    structures: Optional[List[Dict]] = None,
    timestep_fs: float = 1.0,
    equilibration_steps: int = 300,
    samples_per_strain: int = 5,
    sample_interval: int = 20,
    parallel_workers: int = 1,
    strain_magnitudes: Optional[List[float]] = None,
    include_random_strains: bool = True,
    include_tensile_strains: bool = True,
    strained_subdir: str = 'strained_sampling',
    built_subdir: str = 'built_models',
    legacy_name: str = 'structure',
    calculator_factory: Optional[Callable[[Path, int, str], 'Calculator']] = None,
    assessor_class: Optional[type] = None,
    calculator_kwargs: Optional[Dict] = None,
) -> bool:
    """
    Run strained structure sampling for elastic constants training.

    Iterates over strain-eligible structures (those with ``strained=True`` in
    their config entry) and applies the full strain grid at each temperature for
    each. All samples accumulate into the same uncertainty.db with ``source_name``
    tagging on the row.

    When ``parallel_workers > 1`` and there are multiple strain-eligible
    structures, dispatches one subprocess per structure
    (``sample_single_strained``) and merges per-worker DBs at the end — same shape
    as ``run_sampling``.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        seeds: Model seeds to use
        temperatures: Temperatures to sample at (K)
        convergence: Uncertainty thresholds (energy_std, forces_std, stress_std)
        relaxed_structure_path: Legacy single-structure fallback path
        structures: New multi-structure spec (only entries with strained=True used)
        timestep_fs: MD timestep in fs
        equilibration_steps: Steps for NPT equilibration before strained sampling
        samples_per_strain: Number of samples to collect per strain configuration
        sample_interval: MD steps between samples
        parallel_workers: Max concurrent per-structure subprocesses; 1 (default)
            runs sequentially
        strain_magnitudes: Custom strain magnitudes (default: comprehensive set)
        include_random_strains: Include random combined strains
        include_tensile_strains: Include progressive tensile strains
        strained_subdir: Output subdirectory for strained sampling
        built_subdir: Subdirectory holding compiled ensemble models
        legacy_name: source_name tag used in single-structure legacy mode
        calculator_factory: Optional factory for creating calculators (sequential
            path only)
        assessor_class: Optional uncertainty assessor class (sequential path only)

    Returns:
        True when sampling is complete

    Note:
        Like ``run_sampling``, the parallel path always uses NequIP compiled
        models + MLPUncertainityAssessor in the worker subprocesses; the
        ``calculator_factory`` / ``assessor_class`` hooks apply to the sequential
        path only.
    """
    print(f"\n{'='*60}")
    print(f"PHASE: STRAINED SAMPLING (Iteration {iteration})")
    print(f"{'='*60}")

    # Filter to strain-eligible structures only
    all_entries = _normalize_structures(
        structures, relaxed_structure_path, legacy_name=legacy_name
    )
    entries = [e for e in all_entries if e.get('strained', False)]

    if not entries:
        print("No structures flagged strained=True; skipping strained sampling.")
        return True

    print(f"\nStructures to strain-sample ({len(entries)}):")
    for e in entries:
        print(f"  - {e['name']}: supercell={e['supercell']}, "
              f"kpts={e['kpts']}, koffset={e['koffset']}")

    output_dir = Path(base_dir) / strained_subdir / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = output_dir / 'uncertainty.db'
    candidates_path = output_dir / 'dft_candidates.xyz'

    # Check if already done
    if db_path.exists() and candidates_path.exists():
        db = connect(str(db_path))
        if len(db) > 0:
            print(f"Strained sampling already complete ({len(db)} samples), skipping...")
            return True

    # ------------------------------------------------------------------
    # PARALLEL PATH: spawn one subprocess per structure via
    # `sample_single_strained`. Mirrors `run_sampling`'s parallel branch.
    # ------------------------------------------------------------------
    if parallel_workers > 1 and len(entries) > 1:
        _run_parallel_strained_sampling(
            entries=entries,
            base_dir=Path(base_dir),
            iteration=iteration,
            seeds=seeds,
            temperatures=temperatures,
            convergence=convergence,
            timestep_fs=timestep_fs,
            equilibration_steps=equilibration_steps,
            samples_per_strain=samples_per_strain,
            sample_interval=sample_interval,
            parallel_workers=parallel_workers,
            calculator_kwargs=calculator_kwargs,
            strained_subdir=strained_subdir,
            strain_magnitudes=strain_magnitudes,
            include_random_strains=include_random_strains,
            include_tensile_strains=include_tensile_strains,
        )
        # Per-worker DBs are already graded individually. The canonical merged
        # DB is now in place; just (re-)threshold is_uncertain for consistency
        # and export the candidate xyz. Skip the assessor entirely — it requires
        # >=2 calculators in __init__ even for grade(), and we don't need to load
        # any model here. Same approach as `run_sampling`.
        print("\nGrading merged strained DB...")
        energy_thr = convergence['energy_std']
        forces_thr = convergence['forces_std']
        stress_thr = convergence['stress_std']
        graded = 0
        with connect(str(db_path)) as db:
            for row in db.select():
                e_std = row.get('energy_std')
                f_std = row.get('forces_std')
                s_std = row.get('stress_std')
                is_uncertain = (
                    (e_std is not None and e_std > energy_thr) or
                    (f_std is not None and f_std > forces_thr) or
                    (s_std is not None and s_std > stress_thr)
                )
                db.update(row.id, is_uncertain=is_uncertain)
                graded += 1
        print(f"  Graded {graded} rows.")

        # Export uncertain candidates to the canonical xyz
        candidates = []
        with connect(str(db_path)) as db:
            for row in db.select(is_uncertain=True):
                atoms = row.toatoms()
                atoms.info.update(row.key_value_pairs)
                candidates.append(atoms)
        if candidates:
            candidates.sort(key=lambda a: a.info.get('forces_std', 0), reverse=True)
            write(str(candidates_path), candidates)
        if graded > 0:
            print(f"\nTotal: {graded} samples, {len(candidates)} uncertain "
                  f"({100*len(candidates)/graded:.1f}%)")
        else:
            print("\nTotal: 0 samples")
        print(f"Candidates saved to: {candidates_path}")
        return True

    # ------------------------------------------------------------------
    # SEQUENTIAL PATH (parallel_workers <= 1 or single structure)
    # ------------------------------------------------------------------
    # Lazy imports for GPU modules
    import torch
    from kvorum.assessor import MLPUncertainityAssessor

    if assessor_class is None:
        assessor_class = MLPUncertainityAssessor

    # Load models
    built_dir = Path(base_dir) / built_subdir / str(iteration)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\nLoading {len(seeds)} ensemble models on {device}...")
    calculators = []

    if calculator_factory is None:
        from .nequip_backend import load_calculator
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = load_calculator(model_path, device, **(calculator_kwargs or {}))
            calculators.append(calc)
            print(f"  Loaded: seed{seed}")
    else:
        for seed in seeds:
            model_path = built_dir / f'seed{seed}.nequip.pt2'
            calc = calculator_factory(model_path, seed, device)
            calculators.append(calc)
            print(f"  Loaded: seed{seed}")

    # Initialize assessor (single DB, all structures)
    assessor = assessor_class(calculators, str(db_path))

    # Generate strains (shared across structures)
    strain_matrices, strain_descriptions = generate_strain_matrices_for_sampling(
        strain_magnitudes=strain_magnitudes,
        include_random=include_random_strains,
        include_tensile=include_tensile_strains,
    )
    print(f"Generated {len(strain_matrices)} strain configurations")
    print(f"Temperatures: {temperatures} K")
    print(f"Total per-structure configs: {len(strain_matrices) * len(temperatures)}")

    print(f"\nThresholds: E<{convergence['energy_std']*1000:.1f}meV, "
          f"F<{convergence['forces_std']*1000:.1f}meV/Å, "
          f"S<{convergence['stress_std']*1000:.2f}meV/Å³")

    md_calculator = calculators[0]
    all_candidates = []
    total_samples = 0
    total_uncertain = 0

    for entry_idx, entry in enumerate(entries):
        struct_name = entry['name']
        atoms_initial = _build_initial_atoms(entry)
        ref_volume_per_atom = atoms_initial.get_volume() / len(atoms_initial)

        print(f"\n{'-'*60}")
        print(f"Structure [{entry_idx+1}/{len(entries)}]: {struct_name}")
        print(f"  {len(atoms_initial)} atoms, ref V/atom={ref_volume_per_atom:.3f} Å³")
        print(f"{'-'*60}")

        for temp in temperatures:
            print(f"\n--- {struct_name} @ {temp} K ---")

            # Equilibrate this structure's reference at current temperature.
            # Same NPT vulnerabilities apply at high T (NaN drift, triangular
            # cell failure). Skip this whole temperature if equilibration blows up.
            print(f"  Equilibrating reference structure...")
            atoms_ref = atoms_initial.copy()
            atoms_ref.calc = md_calculator
            try:
                atoms_ref = equilibrate_strained_structure(
                    atoms_ref, md_calculator, temp,
                    n_steps=equilibration_steps, dt=timestep_fs
                )
                _check_atoms_finite(atoms_ref, f'strained equilibration T={temp}')
            except (TypeError, RuntimeError, np.linalg.LinAlgError,
                    _NonFiniteStateError) as err:
                print(f"  !! Strained equilibration failed at T={temp}K: "
                      f"{type(err).__name__}: {err}")
                print(f"  !! Skipping T={temp}K entirely for {struct_name}.")
                continue

            for strain_idx, (strain_matrix, desc) in enumerate(
                    zip(strain_matrices, strain_descriptions)):
                # Apply strain to equilibrated structure
                atoms_strained = apply_strain(atoms_ref, strain_matrix)
                atoms_strained.calc = md_calculator

                # Sample at fixed strained cell (NVT). Langevin NVT is less
                # vulnerable than NPT (no cell dynamics), but guard anyway.
                try:
                    uncertain, row_ids = sample_strained_nvt(
                        atoms_strained, md_calculator, temp, assessor, convergence,
                        n_samples=samples_per_strain,
                        sample_interval=sample_interval,
                        dt=timestep_fs
                    )
                except (TypeError, RuntimeError, np.linalg.LinAlgError,
                        _NonFiniteStateError) as err:
                    print(f"  !! Strained NVT failed at T={temp}K strain={desc}: "
                          f"{type(err).__name__}: {err}")
                    continue

                # Augment every DB row written during this strain config with
                # source tags + strain metadata (for selector/dft_runner).
                kvps = dict(
                    source_name=struct_name,
                    ref_volume_per_atom=ref_volume_per_atom,
                    kpts_str=str(entry['kpts']),
                    koffset_str=str(entry['koffset']),
                    temperature=int(temp),
                    strain_type=desc,
                )
                if entry.get('dft_params'):
                    # opaque per-structure settings for the DFT backend
                    kvps['dft_params'] = json.dumps(entry['dft_params'], sort_keys=True)
                if entry.get('ecutwfc') is not None:
                    kvps['ecutwfc'] = float(entry['ecutwfc'])
                with connect(str(db_path)) as db:
                    for rid in row_ids:
                        db.update(rid, **kvps)

                # Add metadata to returned uncertain atoms (for xyz candidates file)
                for atoms in uncertain:
                    atoms.info['temperature'] = temp
                    atoms.info['strain_type'] = desc
                    atoms.info['strain_matrix'] = strain_matrix.tolist()
                    atoms.info['source_name'] = struct_name
                    atoms.info['ref_volume_per_atom'] = ref_volume_per_atom
                    atoms.info['kpts'] = str(entry['kpts'])
                    atoms.info['koffset'] = str(entry['koffset'])

                all_candidates.extend(uncertain)
                total_samples += samples_per_strain
                total_uncertain += len(uncertain)

                if strain_idx % 12 == 0:
                    print(f"  [{strain_idx+1}/{len(strain_matrices)}] {desc}: "
                          f"{len(uncertain)}/{samples_per_strain} uncertain")

            print(f"  {struct_name} T={temp}K complete: "
                  f"{total_uncertain} uncertain so far")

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
