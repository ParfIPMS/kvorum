"""
Quantum ESPRESSO backend: writes pw.x inputs, runs them through shell scripts
(``parallel_runs`` scripts side by side), and reports completion.
"""

import functools
import os
import stat
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ase import Atoms
from ase.io.espresso import write_espresso_in

from .base import DFTRunnerBase, _parse_grid_tuple

DEFAULT_COMMAND = 'mpirun -np {np} pw.x -nk {npool}'


def write_pw_batch(
        run_suffix,
        prefixes,
        structures,
        tmp_dirs,
        pseudos,
        qe_params_c,
        ecut,
        kpts, koffset=(0, 0, 0),
        np=4,
        npool=1,
        wkdir='job/str/',
        pseudo_dir='./pseudos',
        tstress=True,
        tprnfor=True,
        command=DEFAULT_COMMAND,
        **qe_params_v):
    """Write one pw.x input per structure and a ``run{run_suffix}.sh`` that runs them in turn."""
    if not os.path.exists(wkdir):
        os.makedirs(wkdir)

    shell_inc = '#! /bin/bash\n\n'
    launch = command.format(np=np, npool=npool)

    # An explicit ecutrho in the &SYSTEM parameters wins; dual 4 is only the default.
    # (Keyword arguments override input_data in ASE's writer, so it must be resolved here.)
    ecutrho = qe_params_c.get('system', {}).get('ecutrho', ecut * 4)

    for prefix, structure, tmp_dir in zip(prefixes, structures, tmp_dirs):
        qe_params_c['control']['outdir'] = tmp_dir
        with open('{}{}.rlx.in'.format(wkdir, prefix), 'w+') as f:
            write_espresso_in(f,
                              structure,
                              input_data=qe_params_c,
                              pseudopotentials=pseudos,
                              kpts=kpts,
                              koffset=koffset,
                              prefix=prefix + '_rlx',
                              ecutwfc=ecut,
                              ecutrho=ecutrho,
                              tstress=tstress,
                              tprnfor=tprnfor,
                              pseudo_dir=pseudo_dir,
                              **qe_params_v
                              )

        shell_inc += f'{launch} -i {prefix}.rlx.in |& tee {prefix}.rlx.pwo\n'

    sh_script_path = f'{wkdir}/run{run_suffix}.sh'
    with open(sh_script_path, 'w+') as r:
        r.write(shell_inc)

    st = os.stat(sh_script_path)
    os.chmod(sh_script_path, st.st_mode | stat.S_IEXEC)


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
        command: str = DEFAULT_COMMAND,
        env: Optional[List[str]] = None,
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
            command: How pw.x is launched, without the input file. ``{np}`` and
                ``{npool}`` are filled in, e.g.
                ``"mpirun -np {np} --bind-to none pw.x -nk {npool}"`` or
                ``"srun pw.x -nk {npool}"``.
            env: Extra shell lines put at the top of every run script (module
                loads, exports, ...).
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
        self.command = command
        self.env = list(env or [])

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
        if self.env:
            body.extend(self.env)
            body.append('')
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

        rlx_multi_inp = functools.partial(write_pw_batch, command=self.command)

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

        shell_lines = defaultdict(list)  # run_id -> list of pw.x command lines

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
                    if line.rstrip().endswith('.rlx.pwo'):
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
            if line.rstrip().endswith('.rlx.pwo')
        ]
        body = self._pin_preamble(run_id)
        body.extend(mpirun_lines)
        script.write_text('\n'.join(body) + '\n')
        script.chmod(script.stat().st_mode | 0o111)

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
