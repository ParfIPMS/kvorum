"""
Worker CLI for parallel per-structure NPT sampling.

Spawned by ``sampler.run_sampling`` when ``sampling.parallel_workers > 1``.
Runs the full (T, P) grid for exactly ONE structure and writes to its own DB file:
    {npt_subdir}/{iter}/uncertainty_{structure_name}.db

Invoked as:
    python -m kvorum.sample_single <job_file.json>

The job file (created by the parent ``sampler``) contains:
    base_dir, iteration, seeds, entry, conditions, convergence,
    timestep_fs, equilibration_steps, production_steps, sample_interval,
    condition_weights (pre-computed; None if adaptive disabled),
    npt_subdir, built_subdir (optional; defaults match the parent)

Exit code 0 on success (including when some conditions were aborted due to
NPT cell drift — partial data is preserved in the DB), non-zero on fatal error.

The MD-stability guards (_StepTimeMonitor, _NonFiniteStateError, _StepTooSlowError,
_check_atoms_finite) and _build_initial_atoms are imported from ``sampler`` so the
worker stays in lockstep with the sequential path (single source of truth).
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
from ase import units
from ase.db import connect
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from kvorum.sampler import (
    _NonFiniteStateError,
    _StepTooSlowError,
    _StepTimeMonitor,
    _build_initial_atoms,
    _check_atoms_finite,
)


def sample_one_structure(job: Dict) -> int:
    """
    Run NPT sampling for one structure, writing to a per-structure DB.

    Returns the total sample count on success.
    """
    # Lazy GPU imports — only this process loads CUDA
    import torch
    from kvorum.nequip_backend import load_calculator
    from kvorum.assessor import MLPUncertainityAssessor

    base_dir = Path(job['base_dir'])
    iteration = int(job['iteration'])
    seeds = job['seeds']
    entry = job['entry']
    conditions = [tuple(c) for c in job['conditions']]
    convergence = job['convergence']
    timestep_fs = job['timestep_fs']
    equilibration_steps = job['equilibration_steps']
    production_steps = job['production_steps']
    sample_interval = job['sample_interval']
    condition_weights = job.get('condition_weights')
    if condition_weights is None:
        condition_weights = [1.0] * len(conditions)
    npt_subdir = job.get('npt_subdir', 'npt_active_learning')
    built_subdir = job.get('built_subdir', 'built_models')

    struct_name = entry['name']

    # Per-structure DB path
    output_dir = base_dir / npt_subdir / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / f'uncertainty_{struct_name}.db'

    # If DB already has full data for this structure, skip (idempotent restart)
    if db_path.exists():
        existing = connect(str(db_path))
        if len(existing) > 0:
            print(f"[{struct_name}] DB {db_path} already has {len(existing)} samples, skipping.",
                  flush=True)
            return len(existing)

    # Load models (this process's own CUDA context)
    built_dir = base_dir / built_subdir / str(iteration)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[{struct_name}] Loading {len(seeds)} ensemble models on {device}...", flush=True)

    calculators = []
    for seed in seeds:
        model_path = built_dir / f'seed{seed}.nequip.pt2'
        calc = load_calculator(model_path, device, **job.get('calculator_kwargs', {}))
        calculators.append(calc)

    assessor = MLPUncertainityAssessor(calculators, str(db_path))

    # Initial structure
    atoms_initial = _build_initial_atoms(entry)
    ref_volume_per_atom = atoms_initial.get_volume() / len(atoms_initial)
    print(f"[{struct_name}] {len(atoms_initial)} atoms, ref V/atom={ref_volume_per_atom:.3f} Å³",
          flush=True)

    energy_thr = convergence['energy_std']
    forces_thr = convergence['forces_std']
    stress_thr = convergence['stress_std']

    timestep = timestep_fs * units.fs
    md_calculator = calculators[0]
    total_samples = 0
    aborted_conditions = []

    # Per-worker step-time monitor: catches conditions that silently degrade
    # to extremely slow per-step throughput without producing NaN/Inf.
    step_monitor = _StepTimeMonitor()
    print(f"[{struct_name}] Step-time monitor: K={step_monitor.k:.1f}, "
          f"bootstrap_n={step_monitor.bootstrap_n}", flush=True)

    for i, (temperature, pressure) in enumerate(conditions):
        cond_production_steps = max(
            sample_interval,
            int(production_steps * condition_weights[i])
        )
        weight = condition_weights[i]
        print(f"[{struct_name} {i+1}/{len(conditions)}] T={temperature}K, P={pressure}GPa, "
              f"steps={cond_production_steps} (weight={weight:.2f})", flush=True)

        atoms = atoms_initial.copy()
        atoms.calc = md_calculator
        MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)
        pressure_eV_A3 = pressure * units.GPa

        dyn = NPT(
            atoms,
            timestep=timestep,
            temperature_K=temperature,
            externalstress=pressure_eV_A3,
            ttime=25 * units.fs,
            pfactor=(75 * units.fs)**2 * 160 * units.GPa,
            mask=None,
        )

        # Equilibration — guarded against both explicit NPT errors and
        # silent NaN/Inf drift (ASE NPT issues RuntimeWarnings but keeps
        # spinning on degenerate math, wasting CPU indefinitely).
        try:
            dyn.run(equilibration_steps)
            _check_atoms_finite(atoms, 'equilibration')
        except (TypeError, RuntimeError, np.linalg.LinAlgError,
                _NonFiniteStateError) as err:
            print(f"  !! NPT equilibration failed: {type(err).__name__}: {err}", flush=True)
            print(f"  !! Skipping this (T,P) entirely.", flush=True)
            aborted_conditions.append((temperature, pressure, 'equilibration'))
            continue

        # Production
        condition_samples = 0
        aborted = False
        for step in range(0, cond_production_steps, sample_interval):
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
                print(f"  !! NPT production failed at step {step+sample_interval}: "
                      f"{type(err).__name__}: {err}", flush=True)
                aborted = True
                aborted_conditions.append((temperature, pressure, f'production@{step}'))
                break

            current_atoms = atoms.copy()
            current_atoms.info['temperature'] = temperature
            current_atoms.info['pressure'] = pressure
            current_atoms.info['md_step'] = step + sample_interval
            current_atoms.info['volume_per_atom'] = atoms.get_volume() / len(atoms)

            result = assessor.run(
                current_atoms, energy=True, forces=True, stress=True
            )
            kvps = dict(
                source_name=struct_name,
                ref_volume_per_atom=ref_volume_per_atom,
                kpts_str=str(tuple(entry['kpts'])),
                koffset_str=str(tuple(entry['koffset'])),
                temperature=int(temperature),
                pressure=int(pressure),
            )
            if entry.get('dft_params'):
                # opaque per-structure settings for the DFT backend
                kvps['dft_params'] = json.dumps(entry['dft_params'], sort_keys=True)
            if entry.get('ecutwfc') is not None:
                # Per-structure plane-wave cutoff; dft_runner reads this back
                # so candidates with different cutoffs become separate QE groups.
                kvps['ecutwfc'] = float(entry['ecutwfc'])
            with connect(str(db_path)) as db:
                db.update(result['row_id'], **kvps)

            condition_samples += 1
            total_samples += 1

        vol = atoms.get_volume() / len(atoms)
        status = " [ABORTED]" if aborted else ""
        print(f"  Vol: {vol:.3f} Å³/atom, Samples: {condition_samples}{status}", flush=True)

    # Grade all entries (structure-local; main merge happens in parent)
    assessor.grade(mode='db', ue=energy_thr, uf=forces_thr, us=stress_thr)

    print(f"[{struct_name}] Done. Total: {total_samples} samples, "
          f"{len(aborted_conditions)} aborted conditions.", flush=True)
    if aborted_conditions:
        print(f"[{struct_name}] Aborted: {aborted_conditions}", flush=True)

    return total_samples


def main():
    if len(sys.argv) != 2:
        print("usage: python -m kvorum.sample_single <job_file.json>",
              file=sys.stderr)
        sys.exit(2)
    job_file = Path(sys.argv[1])
    with open(job_file) as f:
        job = json.load(f)
    try:
        sample_one_structure(job)
    except Exception as e:
        # Re-raise after a visible message so the parent sampler sees the exit code
        print(f"FATAL in sample_single for {job.get('entry', {}).get('name')}: {e}",
              file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    main()
