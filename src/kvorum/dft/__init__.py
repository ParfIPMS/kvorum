"""
Reference-calculation backends.

``build_runner(config)`` turns the ``dft`` section of ``al_config.yaml`` into
a runner. ``dft.code`` picks the backend and the section named after it holds
that backend's settings::

    dft:
      code: qe                # qe | qe_distributed | ase | custom
      qe: {...}               # QuantumEspressoRunner arguments
"""
import importlib
from typing import Any, Dict

from .base import DFTRunnerBase, run_dft_calculations

__all__ = ['DFTRunnerBase', 'run_dft_calculations', 'build_runner', 'dft_section', 'default_subdir']


def dft_section(config: Dict[str, Any]) -> Dict[str, Any]:
    """The ``dft`` section (``qe`` is accepted as a legacy name for it)."""
    return config.get('dft', config.get('qe', {})) or {}


def default_subdir(config: Dict[str, Any]) -> str:
    """Directory (under base_dir) holding the labelling runs of each iteration."""
    dft = dft_section(config)
    if 'subdir' in dft:
        return dft['subdir']
    return 'qe' if dft.get('code', 'qe') in ('qe', 'quantum_espresso', 'qe_distributed') else 'dft'


def _build_qe(config: Dict[str, Any], dft: Dict[str, Any]) -> DFTRunnerBase:
    from .qe import DEFAULT_COMMAND, QuantumEspressoRunner

    qe = dft.get('qe') or {}
    paths = config.get('paths', {})

    def opt(key, default=None):
        # dft.qe.<key> first; flat dft.<key> is the legacy layout
        return qe.get(key, dft.get(key, default))

    pseudopotentials = qe.get('pseudopotentials', config.get('pseudopotentials'))
    if not pseudopotentials:
        raise ValueError("Quantum ESPRESSO needs dft.qe.pseudopotentials ({element: UPF file})")

    # &SYSTEM extras: an explicit system_params block plus the shorthand keys.
    system_params = dict(opt('system_params', {}) or {})
    for key in ('nspin', 'degauss'):
        if opt(key) is not None:
            system_params[key] = opt(key)

    return QuantumEspressoRunner(
        pseudopotentials=pseudopotentials,
        pseudo_dir=qe.get('pseudo_dir', paths.get('pseudo_dir', './pseudos')),
        ecutwfc=opt('ecutwfc', 60.0),
        kpts=tuple(opt('kpts', [4, 4, 4])),
        koffset=tuple(opt('koffset', [0, 0, 0])),
        calculation=opt('calculation', 'scf'),
        np=opt('np', 4),
        npool=opt('npool', 1),
        parallel_runs=opt('parallel_runs', 1),
        system_params=system_params,
        cpu_pin_lists=opt('cpu_pin_lists'),
        command=opt('command', DEFAULT_COMMAND),
        env=opt('env'),
    )


def build_runner(config: Dict[str, Any]) -> DFTRunnerBase:
    """Create the reference-calculation runner described by ``config['dft']``."""
    dft = dft_section(config)
    code = dft.get('code', 'qe')

    if code in ('qe', 'quantum_espresso'):
        return _build_qe(config, dft)
    if code == 'qe_distributed':
        from .qe_distributed import DistributedQERunner
        return DistributedQERunner(**(dft.get('qe_distributed') or dft.get('custom_params') or {}))
    if code == 'ase':
        from .ase_calculator import ASECalculatorRunner
        return ASECalculatorRunner(**(dft.get('ase') or {}))
    if code == 'custom':
        module_name, class_name = dft['custom_runner'].rsplit('.', 1)
        runner_class = getattr(importlib.import_module(module_name), class_name)
        return runner_class(**(dft.get('custom_params') or {}))
    raise ValueError(f"Unknown dft.code: {code!r} (expected qe, qe_distributed, ase or custom)")
