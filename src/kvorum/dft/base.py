"""
Reference-calculation ("DFT") phase: the backend interface and the generic driver.

The active-learning core never looks inside a backend. It hands over the
selected structures plus an opaque per-structure ``metadata`` dict and later
reads the labelled frames back. Backends shipped with kvorum live next to this
module (``qe``, ``qe_distributed``, ``ase_calculator``); anything else can be
plugged in with ``dft.code: custom``.
"""

import ast
import json
import subprocess
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ase import Atoms
from ase.db import connect


def _parse_grid_tuple(val, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Parse a stringified tuple (from DB or selection JSON) back to tuple.

    Accepts already-parsed tuples/lists, space-joined strings (``"4 4 4"``),
    or ``str(tuple)`` output (``"(4, 4, 4)"``). Returns ``fallback`` on any
    parse failure or when ``val`` is ``None``.
    """
    if val is None:
        return tuple(fallback)
    if isinstance(val, (tuple, list)):
        return tuple(int(x) for x in val)
    # Strings like "4 4 4" (sampler space-joined form)
    try:
        return tuple(int(x) for x in str(val).split())
    except (ValueError, TypeError):
        pass
    # Strings like "(4, 4, 4)" produced by str(tuple)
    try:
        return tuple(int(x) for x in ast.literal_eval(val))
    except (ValueError, SyntaxError, TypeError):
        return tuple(fallback)


class DFTRunnerBase(ABC):
    """
    Abstract base class for DFT runners.

    Implement this class to add support for your DFT code.
    """

    @abstractmethod
    def generate_inputs(
        self,
        structures: List[Atoms],
        structure_ids: List[str],
        output_dir: Path,
        metadata: Optional[List[Dict]] = None,
        **kwargs,
    ) -> bool:
        """
        Generate DFT input files for the given structures.

        Args:
            structures: List of ASE Atoms to calculate
            structure_ids: Unique identifiers for each structure
            output_dir: Directory to write input files
            metadata: Optional per-structure metadata, one dict per structure,
                aligned with ``structures``. It carries whatever was set for
                the structure under ``sampling.structures[].dft_params`` in the
                config, untouched, plus the shorthand keys ``kpts`` (tuple),
                ``koffset`` (tuple) and ``ecutwfc`` (float|None). A runner uses
                the keys it understands and ignores the rest. When ``None``,
                runners fall back to their global/instance parameters.
            **kwargs: DFT-code-specific parameters

        Returns:
            True if inputs were generated successfully
        """
        pass

    @abstractmethod
    def run_calculations(
        self,
        output_dir: Path,
        **kwargs,
    ) -> List[subprocess.Popen]:
        """
        Start DFT calculations.

        Args:
            output_dir: Directory containing input files
            **kwargs: Code-specific run parameters

        Returns:
            List of Popen process handles
        """
        pass

    @abstractmethod
    def check_completion(
        self,
        output_dir: Path,
        n_expected: int,
    ) -> Tuple[int, int]:
        """
        Check how many calculations completed.

        Args:
            output_dir: Directory containing outputs
            n_expected: Expected number of outputs

        Returns:
            (n_completed, n_failed) tuple
        """
        pass

    @abstractmethod
    def get_output_pattern(self) -> str:
        """Return glob pattern for output files (e.g., '*.pwo' for QE)."""
        pass


def run_dft_calculations(
    base_dir: Path,
    iteration: int,
    dft_runner: DFTRunnerBase,
    npt_subdir: str = 'npt_active_learning',
    dft_subdir: str = 'dft',
    poll_interval: int = 60,
    timeout: int = 2 * 86400,
    min_success_rate: float = 0.5,
    global_kpts: Optional[Tuple[int, int, int]] = None,
    global_koffset: Optional[Tuple[int, int, int]] = None,
    global_ecutwfc: Optional[float] = None,
) -> bool:
    """
    Run DFT calculations using the provided runner.

    Builds per-structure ``metadata`` from the selection dicts
    (``kpts_str``/``koffset_str``/``ecutwfc``) and forwards it to the runner's
    ``generate_inputs``. Selection entries that omit a field fall back to the
    ``global_*`` arguments (themselves defaulting to the runner's instance
    attributes when available). Legacy plain-int ``selected_ids.json`` files are
    still accepted; in that case all structures inherit the global parameters.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        dft_runner: DFTRunnerBase implementation
        npt_subdir: Subdirectory containing selection results
        dft_subdir: Subdirectory for DFT outputs
        poll_interval: Seconds between completion checks
        timeout: Maximum wait time in seconds (production default: 48 h)
        min_success_rate: Minimum fraction of successful calculations required
        global_kpts: Fallback k-grid for selection entries without ``kpts_str``
        global_koffset: Fallback grid shift for entries without ``koffset_str``
        global_ecutwfc: Fallback plane-wave cutoff (Ry) for entries without
            ``ecutwfc``

    Returns:
        True when DFT calculations complete (with sufficient success rate)
    """
    print(f"\n{'='*60}")
    print(f"PHASE: DFT (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    output_dir = base_dir / npt_subdir / str(iteration)
    selection_file = output_dir / 'selected_ids.json'
    dft_dir = base_dir / dft_subdir / str(iteration)

    # Resolve global fallbacks, preferring explicit args, then runner attrs.
    if global_kpts is None:
        global_kpts = tuple(getattr(dft_runner, 'kpts', (4, 4, 4)))
    if global_koffset is None:
        global_koffset = tuple(getattr(dft_runner, 'koffset', (0, 0, 0)))
    if global_ecutwfc is None:
        global_ecutwfc = getattr(dft_runner, 'ecutwfc', None)

    # Check if already done
    if dft_dir.exists():
        pattern = dft_runner.get_output_pattern()
        output_files = list(dft_dir.glob(pattern))
        with open(selection_file) as f:
            selected = json.load(f)
        if len(output_files) >= len(selected) * min_success_rate:
            print(f"DFT calculations already complete ({len(output_files)} outputs), skipping...")
            return True

    # Load selected structures
    with open(selection_file) as f:
        selected_raw = json.load(f)

    # Handle both old format (list of ints) and new format (list of dicts)
    npt_db_path = output_dir / 'uncertainty.db'

    if selected_raw and isinstance(selected_raw[0], dict):
        selection_info = selected_raw
    else:
        selection_info = [
            {'row_id': row_id, 'source': 'npt', 'db_path': str(npt_db_path)}
            for row_id in selected_raw
        ]

    # Get structures from databases
    structures = []
    structure_ids = []
    metadata = []
    db_cache = {}

    for info in selection_info:
        db_path_str = info['db_path']
        if db_path_str not in db_cache:
            db_cache[db_path_str] = connect(db_path_str)

        atoms = db_cache[db_path_str].get_atoms(id=info['row_id'])
        structures.append(atoms)
        structure_ids.append(f"{info['source']}_{info['row_id']}")

        ecut = info.get('ecutwfc')
        meta = {
            'kpts': _parse_grid_tuple(info.get('kpts_str'), global_kpts),
            'koffset': _parse_grid_tuple(info.get('koffset_str'), global_koffset),
            'ecutwfc': float(ecut) if ecut is not None else global_ecutwfc,
        }
        # Backend-specific per-structure settings pass through untouched.
        meta.update(info.get('dft_params') or {})
        metadata.append(meta)

    print(f"\nPreparing DFT for {len(structures)} structures...")

    # Generate inputs (forward per-structure metadata for grouping).
    dft_dir.mkdir(parents=True, exist_ok=True)
    success = dft_runner.generate_inputs(
        structures, structure_ids, dft_dir, metadata=metadata,
    )
    if not success:
        print("ERROR: Failed to generate DFT inputs")
        return False

    # Run calculations
    processes = dft_runner.run_calculations(dft_dir)

    if not processes:
        print("ERROR: No DFT processes started")
        return False

    # Wait for completion
    print(f"\nWaiting for DFT calculations (checking every {poll_interval}s)...")
    start_time = time.time()

    while time.time() - start_time < timeout:
        # Check if all processes finished
        all_done = all(proc.poll() is not None for proc in processes)

        n_completed, n_failed = dft_runner.check_completion(dft_dir, len(structures))
        elapsed = (time.time() - start_time) / 60
        print(f"  [{elapsed:.0f}m] Completed: {n_completed}/{len(structures)}, Failed: {n_failed}")

        if all_done or n_completed + n_failed >= len(structures):
            break

        time.sleep(poll_interval)

    # Final check
    n_completed, n_failed = dft_runner.check_completion(dft_dir, len(structures))
    print(f"\nDFT complete: {n_completed}/{len(structures)} succeeded, {n_failed} failed")

    success_rate = n_completed / len(structures) if structures else 0
    if success_rate >= min_success_rate:
        return True
    else:
        print(f"ERROR: Success rate {success_rate:.1%} below threshold {min_success_rate:.1%}")
        return False
