"""
Worker CLI for parallel per-structure STRAINED sampling.

Mirrors ``sample_single.py`` (NPT worker) but for the strained-sampling phase.
Runs the full (temperature × strain) grid for exactly ONE structure and writes
to its own DB file:
    {strained_subdir}/{iter}/uncertainty_{structure_name}.db

Spawned by ``sampler._run_parallel_strained_sampling`` when
``sampling.parallel_workers > 1``.

Invoked as:
    python -m kvorum.sample_single_strained <job_file.json>

The job file contains:
    base_dir, iteration, seeds, entry, temperatures, convergence,
    timestep_fs, equilibration_steps, samples_per_strain, sample_interval,
    strained_subdir, built_subdir (optional; defaults match the parent)

Exit code 0 on success (including when some (T, strain) combos were aborted —
partial data is preserved in the DB), non-zero on fatal error.

The MD-stability guards and the strain helpers are imported from ``sampler`` so
the worker stays in lockstep with the sequential path (single source of truth for
what "strained sampling" means).
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from ase.db import connect

from kvorum.sampler import (
    _NonFiniteStateError,
    _StepTooSlowError,
    _StepTimeMonitor,
    _build_initial_atoms,
    _check_atoms_finite,
    apply_strain,
    equilibrate_strained_structure,
    generate_strain_matrices_for_sampling,
    sample_strained_nvt,
)


def sample_one_structure_strained(job: Dict) -> int:
    """
    Run strained NVT sampling for one structure across all temperatures + strains.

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
    temperatures = list(job['temperatures'])
    convergence = job['convergence']
    timestep_fs = job['timestep_fs']
    equilibration_steps = job['equilibration_steps']
    samples_per_strain = job['samples_per_strain']
    sample_interval = job['sample_interval']
    strained_subdir = job.get('strained_subdir', 'strained_sampling')
    built_subdir = job.get('built_subdir', 'built_models')

    struct_name = entry['name']

    # Per-structure DB path under strained_subdir
    output_dir = base_dir / strained_subdir / str(iteration)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / f'uncertainty_{struct_name}.db'

    # Idempotent restart: skip if DB already has data for this structure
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
    print(f"[{struct_name}] {len(atoms_initial)} atoms, "
          f"ref V/atom={ref_volume_per_atom:.3f} Å³", flush=True)

    # Strain grid (shared across structures, generated locally)
    strain_matrices, strain_descriptions = generate_strain_matrices_for_sampling(
        strain_magnitudes=job.get('strain_magnitudes'),
        include_random=job.get('include_random', True),
        include_tensile=job.get('include_tensile', True),
    )
    print(f"[{struct_name}] Generated {len(strain_matrices)} strain configurations, "
          f"temperatures: {temperatures} K, total: "
          f"{len(strain_matrices) * len(temperatures)} configs", flush=True)

    md_calculator = calculators[0]
    total_samples = 0
    total_uncertain = 0
    aborted: List[Tuple] = []

    # Per-worker step-time monitor (catches NVT/NPT pathological slowdowns)
    step_monitor = _StepTimeMonitor()
    print(f"[{struct_name}] Step-time monitor: K={step_monitor.k:.1f}, "
          f"bootstrap_n={step_monitor.bootstrap_n}", flush=True)

    for temp in temperatures:
        print(f"\n[{struct_name}] --- T={temp} K ---", flush=True)

        # Equilibrate the unstrained reference at this T (NPT). Same vulnerabilities
        # as the NPT phase: skip the whole T if equilibration blows up.
        atoms_ref = atoms_initial.copy()
        atoms_ref.calc = md_calculator
        try:
            t0 = time.monotonic()
            atoms_ref = equilibrate_strained_structure(
                atoms_ref, md_calculator, temp,
                n_steps=equilibration_steps, dt=timestep_fs,
            )
            _check_atoms_finite(atoms_ref, f'strained equilibration T={temp}')
            step_monitor.check(time.monotonic() - t0, where=f'eq T={temp}K')
        except (TypeError, RuntimeError, np.linalg.LinAlgError,
                _NonFiniteStateError, _StepTooSlowError) as err:
            print(f"  !! Strained equilibration failed at T={temp}K: "
                  f"{type(err).__name__}: {err}", flush=True)
            print(f"  !! Skipping T={temp}K entirely.", flush=True)
            aborted.append((temp, None, 'equilibration'))
            continue

        for strain_idx, (strain_matrix, desc) in enumerate(
                zip(strain_matrices, strain_descriptions)):
            atoms_strained = apply_strain(atoms_ref, strain_matrix)
            atoms_strained.calc = md_calculator

            # Sample at fixed strained cell (NVT). Langevin NVT is less
            # vulnerable than NPT but guard anyway.
            try:
                t0 = time.monotonic()
                uncertain, row_ids = sample_strained_nvt(
                    atoms_strained, md_calculator, temp, assessor, convergence,
                    n_samples=samples_per_strain,
                    sample_interval=sample_interval,
                    dt=timestep_fs,
                )
                step_monitor.check(time.monotonic() - t0,
                                   where=f'strain T={temp}K {desc}')
            except (TypeError, RuntimeError, np.linalg.LinAlgError,
                    _NonFiniteStateError, _StepTooSlowError) as err:
                print(f"  !! Strained NVT failed at T={temp}K strain={desc}: "
                      f"{type(err).__name__}: {err}", flush=True)
                aborted.append((temp, desc, 'nvt'))
                continue

            # Augment every DB row with source tags + strain metadata
            kvps = dict(
                source_name=struct_name,
                ref_volume_per_atom=ref_volume_per_atom,
                kpts_str=str(tuple(entry['kpts'])),
                koffset_str=str(tuple(entry['koffset'])),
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

            total_samples += samples_per_strain
            total_uncertain += len(uncertain)

            if strain_idx % 12 == 0:
                print(f"  [{strain_idx+1}/{len(strain_matrices)}] {desc}: "
                      f"{len(uncertain)}/{samples_per_strain} uncertain "
                      f"(running total: {total_uncertain})", flush=True)

        print(f"  [{struct_name} T={temp}K] complete: "
              f"{total_uncertain} uncertain so far", flush=True)

    # Grade rows so is_uncertain is set for downstream selector consumption
    energy_thr = convergence['energy_std']
    forces_thr = convergence['forces_std']
    stress_thr = convergence['stress_std']
    assessor.grade(mode='db', ue=energy_thr, uf=forces_thr, us=stress_thr)

    print(f"\n[{struct_name}] Done. Total samples: {total_samples}, "
          f"uncertain: {total_uncertain}, aborted: {len(aborted)} "
          f"(T,strain) configs.", flush=True)
    if aborted:
        print(f"[{struct_name}] Aborted configs: {aborted[:10]}"
              f"{'...' if len(aborted) > 10 else ''}", flush=True)

    return total_samples


def main():
    if len(sys.argv) != 2:
        print("usage: python -m kvorum.sample_single_strained <job_file.json>",
              file=sys.stderr)
        sys.exit(2)
    job_file = Path(sys.argv[1])
    with open(job_file) as f:
        job = json.load(f)
    try:
        sample_one_structure_strained(job)
    except Exception as e:
        print(f"FATAL in sample_single_strained for "
              f"{job.get('entry', {}).get('name')}: {e}",
              file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    main()
