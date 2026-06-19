"""
DFT Runner Module

Base class and implementations for running DFT calculations.
Supports Quantum ESPRESSO (QE) out of the box.
Users can extend DFTRunnerBase for VASP, CP2K, etc.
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
                aligned with ``structures``. Recognized keys (all optional):
                ``kpts`` (tuple), ``koffset`` (tuple), ``ecutwfc`` (float|None).
                Runners that don't need per-structure parameters (e.g. a simple
                VASP runner) may ignore this argument. When ``None``, runners
                fall back to their global/instance parameters.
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

    Supports two input-generation modes:

    - **Global** (``metadata=None``): every structure shares the instance's
      ``ecutwfc``/``kpts``/``koffset``; structures are round-robin split across
      ``parallel_runs`` scripts. This reproduces the pre-sync behaviour.
    - **Per-structure** (``metadata`` provided): structures are grouped by
      ``(ecutwfc, kpts, koffset)``; each group is emitted with its own QE
      parameters and the groups are round-robin distributed across
      ``parallel_runs`` so each script stays balanced in length.
    """

    def __init__(
        self,
        pseudopotentials: Dict[str, str],
        pseudo_dir: str,
        ecutwfc: float = 60.0,
        kpts: Tuple[int, int, int] = (4, 4, 4),
        koffset: Tuple[int, int, int] = (0, 0, 0),
        calculation: str = 'scf',
        np: int = 4,
        npool: int = 1,
        parallel_runs: int = 1,
        system_params: Optional[Dict[str, Any]] = None,
        cpu_pin_lists: Optional[List[str]] = None,
    ):
        """
        Initialize QE runner.

        Args:
            pseudopotentials: Dict mapping element -> pseudopotential filename
            pseudo_dir: Directory containing pseudopotentials
            ecutwfc: Plane-wave cutoff in Ry (global fallback)
            kpts: K-point grid (global fallback)
            koffset: K-point grid shift (global fallback)
            calculation: 'scf', 'relax', or 'vc-relax'
            np: Number of MPI processes
            npool: Number of k-point pools
            parallel_runs: Number of parallel job scripts
            system_params: Extra SYSTEM namelist parameters (e.g., nspin, magnetization)
            cpu_pin_lists: Optional list of processor-list strings, one per
                parallel run (e.g. ``['0-21', '22-43']``). When set, each
                ``run{id}.sh`` exports ``I_MPI_PIN=1`` and
                ``I_MPI_PIN_PROCESSOR_LIST=<cpu_pin_lists[id % len]>``. Default
                ``None`` means no CPU pinning (portable).
        """
        self.pseudopotentials = pseudopotentials
        self.pseudo_dir = pseudo_dir
        self.ecutwfc = ecutwfc
        self.kpts = kpts
        self.koffset = koffset
        self.calculation = calculation
        self.np = np
        self.npool = npool
        self.parallel_runs = parallel_runs
        self.system_params = system_params or {}
        self.cpu_pin_lists = cpu_pin_lists

    def _build_qe_params(self, first_struct: Atoms, ecutwfc: float) -> Dict:
        """Assemble the QE parameter dict for a (sub)batch of structures.

        ``ntyp``/``nat`` are taken from ``first_struct`` (ASE overrides these
        during ``write_espresso_in`` anyway, but downstream code may peek at
        them). ``ecutwfc`` is supplied explicitly so per-group cutoffs work.
        """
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
                'ecutwfc': float(ecutwfc),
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

        return qe_params

    def _pin_preamble(self, run_id: int) -> List[str]:
        """Return the run-script env-var preamble lines for a given run.

        Emits ``I_MPI_PIN``/``I_MPI_PIN_PROCESSOR_LIST`` only when
        ``cpu_pin_lists`` was provided; otherwise returns no pinning lines so
        the generated scripts stay portable.
        """
        body = ['#! /bin/bash', '']
        if self.cpu_pin_lists:
            processor_list = self.cpu_pin_lists[run_id % len(self.cpu_pin_lists)]
            body.append('export I_MPI_PIN=1')
            body.append(f'export I_MPI_PIN_PROCESSOR_LIST={processor_list}')
            body.append('')
        return body

    def generate_inputs(
        self,
        structures: List[Atoms],
        structure_ids: List[str],
        output_dir: Path,
        metadata: Optional[List[Dict]] = None,
        tmp_base_dir: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Generate QE input files.

        When ``metadata`` is given (one dict per structure with optional
        ``kpts``/``koffset``/``ecutwfc``), structures are grouped by
        ``(ecutwfc, kpts, koffset)`` and a separate ``rlx_multi_inp`` call is
        made per group; the per-group shells are then consolidated into
        canonical ``run{id}.sh`` scripts. When ``metadata`` is ``None``, the
        instance-global ``ecutwfc``/``kpts``/``koffset`` are used for every
        structure (legacy path).
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if tmp_base_dir is None:
            tmp_base_dir = str(output_dir / 'tmp')

        print(f"\nGenerating QE inputs for {len(structures)} structures...")

        try:
            from myhelper.qe.scf import rlx_multi_inp
        except ImportError:
            # Fallback: write inputs manually (global params only).
            qe_params = self._build_qe_params(structures[0], self.ecutwfc)
            return self._generate_inputs_manual(
                structures, structure_ids, output_dir, qe_params, tmp_base_dir
            )

        if metadata is not None:
            return self._generate_inputs_grouped(
                structures, structure_ids, output_dir, metadata,
                tmp_base_dir, rlx_multi_inp,
            )

        # Legacy global path: one cutoff/kpts/koffset for all structures.
        qe_params = self._build_qe_params(structures[0], self.ecutwfc)
        for run_id in range(self.parallel_runs):
            struct_ids_batch = structure_ids[run_id::self.parallel_runs]
            structs_batch = structures[run_id::self.parallel_runs]
            if not structs_batch:
                continue
            tmp_dirs = [
                f'{tmp_base_dir}/{struct_id}'
                for struct_id in struct_ids_batch
            ]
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
                koffset=tuple(self.koffset),
                np=self.np,
                npool=self.npool,
                wkdir=f'{output_dir}/',
                pseudo_dir=self.pseudo_dir,
                tstress=True,
                tprnfor=True,
            )
            # Re-stamp the env-var preamble according to cpu_pin_lists so
            # rlx_multi_inp's own default pinning doesn't leak through.
            self._restamp_run_script(output_dir, run_id)

        print(f"  Generated {self.parallel_runs} run scripts")
        return True

    def _generate_inputs_grouped(
        self,
        structures: List[Atoms],
        structure_ids: List[str],
        output_dir: Path,
        metadata: List[Dict],
        tmp_base_dir: str,
        rlx_multi_inp,
    ) -> bool:
        """Per-structure grouped input generation.

        Groups structures by ``(ecutwfc, kpts, koffset)``, emits one
        ``rlx_multi_inp`` call per (group, run) sub-batch into a staging shell,
        reads back the ``mpirun`` lines, and consolidates them into canonical
        ``run{id}.sh`` scripts. Different cutoffs cannot share QE inputs because
        ``ecutwfc`` is set at the &SYSTEM-namelist level.
        """
        # Build per-candidate (ecutwfc, kpts, koffset), falling back to the
        # instance globals for any field a metadata dict omits.
        candidate_params = []
        for meta in metadata:
            meta = meta or {}
            ec = meta.get('ecutwfc')
            ec = float(ec) if ec is not None else float(self.ecutwfc)
            kg = _parse_grid_tuple(meta.get('kpts'), tuple(self.kpts))
            ko = _parse_grid_tuple(meta.get('koffset'), tuple(self.koffset))
            candidate_params.append((ec, kg, ko))

        # Group candidate indices by (ecutwfc, kpts, koffset).
        groups = defaultdict(list)  # (ec, kg, ko) -> list of indices
        for idx, key in enumerate(candidate_params):
            groups[key].append(idx)

        print(f"  Input groups (ecutwfc, kpts, koffset): {len(groups)}")
        for (ec, kg, ko), idxs in groups.items():
            print(f"    ecut={ec} Ry, k={kg}, offset={ko}: {len(idxs)} structures")

        total_runs = self.parallel_runs

        # Round-robin assignment: each run gets every Nth structure in each
        # group, so per-run shell scripts stay balanced across k-groups.
        batch_assignment = {}  # candidate_idx -> run_id
        for (ec, kg, ko), idxs in groups.items():
            for local_pos, cand_idx in enumerate(idxs):
                batch_assignment[cand_idx] = local_pos % total_runs

        shell_lines = defaultdict(list)  # run_id -> list of mpirun command lines

        for (ec, kg, ko), group_idxs in groups.items():
            for run_id in range(total_runs):
                sub_idxs = [i for i in group_idxs
                            if batch_assignment[i] == run_id]
                if not sub_idxs:
                    continue

                sub_struct_ids = [structure_ids[i] for i in sub_idxs]
                sub_structs = [structures[i] for i in sub_idxs]
                sub_tmp_dirs = [
                    f'{tmp_base_dir}/{sid}' for sid in sub_struct_ids
                ]
                for tmp_dir in sub_tmp_dirs:
                    Path(tmp_dir).mkdir(parents=True, exist_ok=True)

                qe_params = self._build_qe_params(sub_structs[0], ec)

                # Stage this subgroup's .in + shell via rlx_multi_inp with a
                # unique suffix encoding ecutwfc + k-grid so groups with
                # different params don't clobber each other's staged shell.
                ec_tag = f"e{int(round(ec))}"
                kg_tag = f"k{kg[0]}{kg[1]}{kg[2]}_o{ko[0]}{ko[1]}{ko[2]}"
                stage_suffix = f"{run_id + 1}_{ec_tag}_{kg_tag}"
                rlx_multi_inp(
                    stage_suffix,
                    sub_struct_ids,
                    sub_structs,
                    sub_tmp_dirs,
                    self.pseudopotentials,
                    qe_params,
                    float(ec),
                    tuple(kg),
                    koffset=tuple(ko),
                    np=self.np,
                    npool=self.npool,
                    wkdir=f'{output_dir}/',
                    pseudo_dir=self.pseudo_dir,
                    tstress=True,
                    tprnfor=True,
                )

                # Capture the mpirun lines from the staged shell, then drop it.
                stage_sh = output_dir / f'run{stage_suffix}.sh'
                for line in stage_sh.read_text().splitlines():
                    if line.strip().startswith('mpirun'):
                        shell_lines[run_id].append(line)
                stage_sh.unlink()

        # Write canonical run{id}.sh scripts combining all groups per run.
        for run_id in range(total_runs):
            script = output_dir / f'run{run_id + 1}.sh'
            body = self._pin_preamble(run_id)
            body.extend(shell_lines[run_id])
            script.write_text('\n'.join(body) + '\n')
            script.chmod(script.stat().st_mode | 0o111)

        print(f"  Generated {total_runs} run scripts")
        return True

    def _restamp_run_script(self, output_dir: Path, run_id: int) -> None:
        """Rewrite ``run{id}.sh`` preamble to honour ``cpu_pin_lists``.

        ``rlx_multi_inp`` always writes its own ``I_MPI_PIN`` preamble keyed on
        the run suffix. After a legacy-path call we strip that and re-emit the
        preamble from ``_pin_preamble`` (empty when pinning is disabled, so the
        scripts stay portable).
        """
        script = output_dir / f'run{run_id + 1}.sh'
        if not script.exists():
            return
        mpirun_lines = [
            line for line in script.read_text().splitlines()
            if line.strip().startswith('mpirun')
        ]
        body = self._pin_preamble(run_id)
        body.extend(mpirun_lines)
        script.write_text('\n'.join(body) + '\n')
        script.chmod(script.stat().st_mode | 0o111)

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
                    koffset=self.koffset,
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
        metadata.append({
            'kpts': _parse_grid_tuple(info.get('kpts_str'), global_kpts),
            'koffset': _parse_grid_tuple(info.get('koffset_str'), global_koffset),
            'ecutwfc': float(ecut) if ecut is not None else global_ecutwfc,
        })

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
