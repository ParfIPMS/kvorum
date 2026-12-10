"""
Generic backend: label structures with any ASE calculator.

Covers every code ASE can drive (VASP, CP2K, GPAW, ABINIT, ...) and cheap
stand-ins for tests. In ``al_config.yaml``::

    dft:
      code: ase
      ase:
        calculator: ase.calculators.emt.EMT     # dotted path to the class
        calculator_kwargs: {}                   # passed to its constructor
        parallel_runs: 1                        # worker processes

A structure's ``dft_params.calculator_kwargs`` (if set under
``sampling.structures``) is merged over the global ``calculator_kwargs``.
Each labelled frame is written to ``<id>.extxyz``; a failed one leaves
``<id>.failed`` with the error text.
"""
import argparse
import importlib
import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from .base import DFTRunnerBase

JOB_FILE = '_ase_job.json'


def _load_class(dotted: str):
    module_name, class_name = dotted.rsplit('.', 1)
    return getattr(importlib.import_module(module_name), class_name)


class ASECalculatorRunner(DFTRunnerBase):
    """Single-point energy, forces and stress from an ASE calculator."""

    def __init__(self, calculator: str, calculator_kwargs: Optional[Dict[str, Any]] = None,
                 parallel_runs: int = 1, **_):
        self.calculator = calculator
        self.calculator_kwargs = dict(calculator_kwargs or {})
        self.parallel_runs = int(parallel_runs)

    def generate_inputs(self, structures: List[Atoms], structure_ids: List[str], output_dir: Path,
                        metadata: Optional[List[Dict]] = None, **kwargs) -> bool:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for i, (atoms, sid) in enumerate(zip(structures, structure_ids)):
            a = atoms.copy()
            a.calc = None
            write(output_dir / f'{sid}.in.traj', a)
            meta = (metadata[i] if metadata else None) or {}
            frames.append({'id': sid, 'calculator_kwargs': meta.get('calculator_kwargs') or {}})
        job = {'calculator': self.calculator, 'calculator_kwargs': self.calculator_kwargs, 'frames': frames}
        (output_dir / JOB_FILE).write_text(json.dumps(job, indent=1, default=str))
        return True

    def run_calculations(self, output_dir: Path, **kwargs) -> List[subprocess.Popen]:
        output_dir = Path(output_dir)
        procs = []
        for part in range(self.parallel_runs):
            log = open(output_dir / f'_worker{part + 1}.log', 'w')
            procs.append(subprocess.Popen(
                [sys.executable, '-m', 'kvorum.dft.ase_calculator', str(output_dir),
                 '--part', str(part), '--of', str(self.parallel_runs)],
                stdout=log, stderr=subprocess.STDOUT))
        return procs

    def check_completion(self, output_dir: Path, n_expected: int) -> Tuple[int, int]:
        output_dir = Path(output_dir)
        return len(list(output_dir.glob('*.extxyz'))), len(list(output_dir.glob('*.failed')))

    def get_output_pattern(self) -> str:
        return '*.extxyz'


def _work(output_dir: Path, part: int, of: int) -> None:
    job = json.loads((output_dir / JOB_FILE).read_text())
    cls = _load_class(job['calculator'])
    for frame in job['frames'][part::of]:
        sid = frame['id']
        out = output_dir / f'{sid}.extxyz'
        if out.exists():
            continue
        try:
            atoms = read(output_dir / f'{sid}.in.traj')
            atoms.calc = cls(**{**job['calculator_kwargs'], **frame['calculator_kwargs']})
            results = {'energy': atoms.get_potential_energy(), 'forces': atoms.get_forces()}
            try:
                results['stress'] = atoms.get_stress()
            except Exception:           # calculators without stress
                pass
            labelled = atoms.copy()
            labelled.calc = SinglePointCalculator(labelled, **results)
            tmp = output_dir / f'{sid}.extxyz.part'
            write(tmp, labelled, format='extxyz')
            tmp.rename(out)
            print(f'{sid}: done', flush=True)
        except Exception:
            (output_dir / f'{sid}.failed').write_text(traceback.format_exc())
            print(f'{sid}: FAILED', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='kvorum ASE-calculator labelling worker')
    ap.add_argument('output_dir')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--of', type=int, default=1)
    args = ap.parse_args()
    _work(Path(args.output_dir), args.part, args.of)


if __name__ == '__main__':
    main()
