"""
DFT Runner Module

Base class and implementations for running DFT calculations.
Supports Quantum ESPRESSO (QE) out of the box.
Users can extend DFTRunnerBase for VASP, CP2K, etc.
"""

import json
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ase import Atoms
from ase.db import connect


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
        **kwargs,
    ) -> bool:
        """
        Generate DFT input files for the given structures.

        Args:
            structures: List of ASE Atoms to calculate
            structure_ids: Unique identifiers for each structure
            output_dir: Directory to write input files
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


class QuantumEspressoRunner(DFTRunnerBase):
    """
    Quantum ESPRESSO DFT runner.

    Generates pw.x input files and runs calculations.
    """

    def __init__(
        self,
        pseudopotentials: Dict[str, str],
        pseudo_dir: str,
        ecutwfc: float = 60.0,
        kpts: Tuple[int, int, int] = (4, 4, 4),
        calculation: str = 'scf',
        np: int = 4,
        npool: int = 1,
        parallel_runs: int = 1,
        system_params: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize QE runner.

        Args:
            pseudopotentials: Dict mapping element -> pseudopotential filename
            pseudo_dir: Directory containing pseudopotentials
            ecutwfc: Plane-wave cutoff in Ry
            kpts: K-point grid
            calculation: 'scf', 'relax', or 'vc-relax'
            np: Number of MPI processes
            npool: Number of k-point pools
            parallel_runs: Number of parallel job scripts
            system_params: Extra SYSTEM namelist parameters (e.g., nspin, magnetization)
        """
        self.pseudopotentials = pseudopotentials
        self.pseudo_dir = pseudo_dir
        self.ecutwfc = ecutwfc
        self.kpts = kpts
        self.calculation = calculation
        self.np = np
        self.npool = npool
        self.parallel_runs = parallel_runs
        self.system_params = system_params or {}

    def generate_inputs(
        self,
        structures: List[Atoms],
        structure_ids: List[str],
        output_dir: Path,
        tmp_base_dir: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Generate QE input files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if tmp_base_dir is None:
            tmp_base_dir = str(output_dir / 'tmp')

        print(f"\nGenerating QE inputs for {len(structures)} structures...")

        # Build QE parameters
        first_struct = structures[0]
        ntyp = len(set(first_struct.get_chemical_symbols()))

        qe_params = {
            'control': {
                'title': 'al_dft',
                'restart_mode': 'from_scratch',
                'calculation': self.calculation,
                'outdir': '/tmp',  # Will be overridden per structure
                'disk_io': 'nowf',
                'etot_conv_thr': 1e-5,
                'tprnfor': True,
                'tstress': True,
            },
            'system': {
                'ibrav': 0,
                'nat': len(first_struct),
                'ntyp': ntyp,
                'ecutwfc': self.ecutwfc,
                'occupations': 'smearing',
                'smearing': 'cold',
                'degauss': 0.01,
                **self.system_params,
            },
            'electrons': {
                'conv_thr': 1e-6,
                'mixing_beta': 0.5,
                'mixing_mode': 'TF',
                'diagonalization': 'david',
                'electron_maxstep': 200,
            },
        }

        if self.calculation in ('relax', 'vc-relax'):
            qe_params['ions'] = {
                'ion_dynamics': 'bfgs',
                'upscale': 2,
                'bfgs_ndim': 4,
            }

        # Generate inputs using myhelper if available, else write manually
        try:
            from myhelper.qe.scf import rlx_multi_inp

            # Split into parallel runs
            for run_id in range(self.parallel_runs):
                struct_ids_batch = structure_ids[run_id::self.parallel_runs]
                structs_batch = structures[run_id::self.parallel_runs]
                tmp_dirs = [
                    f'{tmp_base_dir}/{struct_id}'
                    for struct_id in struct_ids_batch
                ]

                # Create tmp directories
                for tmp_dir in tmp_dirs:
                    Path(tmp_dir).mkdir(parents=True, exist_ok=True)

                rlx_multi_inp(
                    f'{run_id + 1}',
                    struct_ids_batch,
                    structs_batch,
                    tmp_dirs,
                    self.pseudopotentials,
                    qe_params,
                    self.ecutwfc,
                    tuple(self.kpts),
                    np=self.np,
                    npool=self.npool,
                    wkdir=f'{output_dir}/',
                    pseudo_dir=self.pseudo_dir,
                    tstress=True,
                    tprnfor=True,
                )

            print(f"  Generated {self.parallel_runs} run scripts")
            return True

        except ImportError:
            # Fallback: write inputs manually
            return self._generate_inputs_manual(
                structures, structure_ids, output_dir, qe_params, tmp_base_dir
            )

    def _generate_inputs_manual(
        self,
        structures: List[Atoms],
        structure_ids: List[str],
        output_dir: Path,
        qe_params: Dict,
        tmp_base_dir: str,
    ) -> bool:
        """Manual QE input generation (fallback if myhelper.qe not available)."""
        from ase.io.espresso import write_espresso_in

        for struct_id, atoms in zip(structure_ids, structures):
            input_file = output_dir / f'{struct_id}.pwi'
            tmp_dir = f'{tmp_base_dir}/{struct_id}'
            Path(tmp_dir).mkdir(parents=True, exist_ok=True)

            # Update outdir for this structure
            params = qe_params.copy()
            params['control'] = params['control'].copy()
            params['control']['outdir'] = tmp_dir

            # Write input
            with open(input_file, 'w') as f:
                write_espresso_in(
                    f,
                    atoms,
                    input_data=params,
                    pseudopotentials=self.pseudopotentials,
                    kpts=self.kpts,
                )

        # Generate run script
        script_content = f"""#!/bin/bash
for pwi in {output_dir}/*.pwi; do
    pwo="${{pwi%.pwi}}.pwo"
    if [ ! -f "$pwo" ]; then
        mpirun -np {self.np} pw.x -npool {self.npool} -i "$pwi" > "$pwo" 2>&1
    fi
done
"""
        script_path = output_dir / 'run1.sh'
        with open(script_path, 'w') as f:
            f.write(script_content)
        script_path.chmod(0o755)

        print(f"  Generated {len(structures)} input files")
        return True

    def run_calculations(
        self,
        output_dir: Path,
        **kwargs,
    ) -> List[subprocess.Popen]:
        """Start QE calculations."""
        output_dir = Path(output_dir)
        processes = []

        print(f"\nStarting QE calculations ({self.parallel_runs} parallel jobs)...")

        for run_id in range(self.parallel_runs):
            script = output_dir / f'run{run_id + 1}.sh'
            if not script.exists():
                continue

            log_file = open(output_dir / f'run{run_id + 1}.log', 'w')
            proc = subprocess.Popen(
                ['bash', str(script)],
                cwd=output_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            processes.append(proc)
            print(f"  Started run{run_id + 1}.sh (PID: {proc.pid})")

        return processes

    def check_completion(
        self,
        output_dir: Path,
        n_expected: int,
    ) -> Tuple[int, int]:
        """Check QE calculation completion."""
        output_dir = Path(output_dir)
        pwo_files = list(output_dir.glob('*.pwo'))

        n_completed = 0
        n_failed = 0

        for pwo in pwo_files:
            with open(pwo, 'r') as f:
                content = f.read()
                if 'JOB DONE' in content:
                    n_completed += 1
                elif 'Error' in content or 'CRASH' in content:
                    n_failed += 1

        return n_completed, n_failed

    def get_output_pattern(self) -> str:
        return '*.pwo'


def run_dft_calculations(
    base_dir: Path,
    iteration: int,
    dft_runner: DFTRunnerBase,
    npt_subdir: str = 'npt_active_learning',
    dft_subdir: str = 'qe',
    poll_interval: int = 60,
    timeout: int = 86400,
    min_success_rate: float = 0.5,
) -> bool:
    """
    Run DFT calculations using the provided runner.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        dft_runner: DFTRunnerBase implementation
        npt_subdir: Subdirectory containing selection results
        dft_subdir: Subdirectory for DFT outputs
        poll_interval: Seconds between completion checks
        timeout: Maximum wait time in seconds
        min_success_rate: Minimum fraction of successful calculations required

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
    db_cache = {}

    for info in selection_info:
        db_path_str = info['db_path']
        if db_path_str not in db_cache:
            db_cache[db_path_str] = connect(db_path_str)

        atoms = db_cache[db_path_str].get_atoms(id=info['row_id'])
        structures.append(atoms)
        structure_ids.append(f"{info['source']}_{info['row_id']}")

    print(f"\nPreparing DFT for {len(structures)} structures...")

    # Generate inputs
    dft_dir.mkdir(parents=True, exist_ok=True)
    success = dft_runner.generate_inputs(structures, structure_ids, dft_dir)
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
