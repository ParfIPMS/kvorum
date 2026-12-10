#!/usr/bin/env python3
"""
Active Learning Runner

Fully autonomous active learning workflow for MLIP training.
Run with nohup and leave - monitors and continues automatically.

Usage:
    # Start from iteration 1
    kvorum --config al_config.yaml --iter 1

    # Resume from specific phase
    kvorum --config al_config.yaml --iter 5 --phase SAMPLE

    # Run with nohup (recommended)
    nohup kvorum --config al_config.yaml --iter 1 > al.log 2>&1 &

    # Check status
    kvorum --config al_config.yaml --status
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

PHASES = ['TRAIN', 'COMPILE', 'SAMPLE', 'SAMPLE_STRAINED', 'SELECT', 'REPORT', 'DFT', 'MERGE', 'CHECK']


class ActiveLearningRunner:
    """Main orchestrator for active learning workflow."""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._config_mtime = self.config_path.stat().st_mtime

        # Get base directory from config or use config file's parent
        if 'project' in self.config and 'base_dir' in self.config['project']:
            self.base_dir = Path(self.config['project']['base_dir'])
        elif 'paths' in self.config and 'base_dir' in self.config['paths']:
            self.base_dir = Path(self.config['paths']['base_dir'])
        else:
            self.base_dir = self.config_path.parent

        self.state_file = self.base_dir / 'al_state.json'
        self.state = self._load_state()

        # Project name for wandb etc
        self.project_name = self.config.get('project', {}).get('name', 'mlip')

        # Graceful shutdown handling
        self._shutdown_requested = False
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _load_config(self) -> dict:
        """Load configuration from YAML file."""
        with open(self.config_path) as f:
            return yaml.safe_load(f)

    def _load_state(self) -> dict:
        """Load or initialize state."""
        if self.state_file.exists():
            with open(self.state_file) as f:
                return json.load(f)
        return {
            'iteration': 0,
            'phase': None,
            'phase_completed': [],
            'started_at': None,
            'history': []
        }

    def _save_state(self):
        """Save current state to file."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2, default=str)

    def _signal_handler(self, signum, frame):
        """Handle Ctrl+C gracefully."""
        if self._shutdown_requested:
            logger.warning("Force quit requested. Exiting immediately.")
            sys.exit(1)

        logger.info("Shutdown requested. Saving state...")
        self._shutdown_requested = True
        self._save_state()
        logger.info(f"State saved to {self.state_file}")
        logger.info("Run again to resume from this point.")
        sys.exit(0)

    # ------------------------------------------------------------------ control
    # Operational control is kept OUT of al_config.yaml (the record of the experiment):
    #   <base_dir>/al_control.yaml, re-read after every phase:
    #       stop_after: "8:REPORT"        # or a list; a bare phase ("REPORT") = the next one reached
    #       reload_config: true           # pick up edits to al_config.yaml at the next phase boundary
    #   <base_dir>/STOP                   # touch it: stop after the current phase (file is removed)
    # A stopped run resumes from the next phase with the same launch command.
    def _read_control(self) -> dict:
        p = self.base_dir / 'al_control.yaml'
        if not p.exists():
            return {}
        try:
            return yaml.safe_load(p.read_text()) or {}
        except Exception as e:
            logger.warning(f"Ignoring unreadable {p}: {e}")
            return {}

    def _should_stop(self, ctl: dict, iteration: int, phase: str) -> Optional[str]:
        stop_file = self.base_dir / 'STOP'
        if stop_file.exists():
            try:
                stop_file.unlink()
            except OSError:
                pass
            return f"STOP file after {iteration}:{phase}"
        targets = ctl.get('stop_after') or []
        if isinstance(targets, (str, int)):
            targets = [targets]
        for t in targets:
            t = str(t).strip().upper()
            if t == f"{iteration}:{phase}" or t == phase:
                return f"stop_after {t!r} in al_control.yaml"
        return None

    def _maybe_reload_config(self, ctl: dict) -> bool:
        if not ctl.get('reload_config'):
            return False
        try:
            mtime = self.config_path.stat().st_mtime
            if mtime == self._config_mtime:
                return False
            new = self._load_config()
        except Exception as e:
            logger.warning(f"Config reload failed, keeping the current config: {e}")
            return False
        changed = sorted(k for k in set(new) | set(self.config) if new.get(k) != self.config.get(k))
        self.config, self._config_mtime = new, mtime
        logger.info(f"Reloaded {self.config_path}; changed sections: {changed or 'none'}")
        return True

    def _resume_point(self):
        """(iteration, phase) right after the last completed phase in the state file."""
        last = self.state['phase_completed'][-1]
        it, ph = last.split(':')
        it, idx = int(it), PHASES.index(ph)
        return (it, PHASES[idx + 1]) if idx + 1 < len(PHASES) else (it + 1, PHASES[0])

    def _check_shutdown(self):
        """Check if shutdown was requested."""
        if self._shutdown_requested:
            self._save_state()
            sys.exit(0)

    def _get_starting_iteration(self) -> int:
        """Determine the starting iteration based on existing data."""
        dataset_dir = self.base_dir / 'dataset'
        if dataset_dir.exists():
            existing = sorted([
                int(d.name) for d in dataset_dir.iterdir()
                if d.is_dir() and d.name.isdigit()
            ])
            if existing:
                return max(existing)
        return 1

    def _get_dft_runner(self):
        """Create DFT runner based on config."""
        from .dft_runner import QuantumEspressoRunner

        dft_config = self.config.get('dft', self.config.get('qe', {}))
        code = dft_config.get('code', 'qe')

        if code in ('qe', 'quantum_espresso'):
            # Get paths config
            paths = self.config.get('paths', {})

            # &SYSTEM extras: merge an explicit system_params block with the
            # convenience top-level keys (nspin, degauss) the QE config exposes.
            system_params = dict(dft_config.get('system_params', {}))
            for key in ('nspin', 'degauss'):
                if key in dft_config:
                    system_params[key] = dft_config[key]

            return QuantumEspressoRunner(
                pseudopotentials=self.config['pseudopotentials'],
                pseudo_dir=paths.get('pseudo_dir', './pseudos'),
                ecutwfc=dft_config.get('ecutwfc', 60.0),
                kpts=tuple(dft_config.get('kpts', [4, 4, 4])),
                koffset=tuple(dft_config.get('koffset', [0, 0, 0])),
                calculation=dft_config.get('calculation', 'scf'),
                np=dft_config.get('np', 4),
                npool=dft_config.get('npool', 1),
                parallel_runs=dft_config.get('parallel_runs', 1),
                system_params=system_params,
                cpu_pin_lists=dft_config.get('cpu_pin_lists'),
            )
        elif code == 'custom':
            # Import custom runner from config
            import importlib
            module_path = dft_config['custom_runner']
            module_name, class_name = module_path.rsplit('.', 1)
            module = importlib.import_module(module_name)
            runner_class = getattr(module, class_name)
            return runner_class(**dft_config.get('custom_params', {}))
        else:
            raise ValueError(f"Unknown DFT code: {code}")

    def run(self, start_iteration: Optional[int] = None, start_phase: Optional[str] = None):
        """Run the active learning workflow."""
        logger.info("=" * 60)
        logger.info("MLIP Active Learning Runner")
        logger.info("=" * 60)
        logger.info(f"Project: {self.project_name}")
        logger.info(f"Config: {self.config_path}")
        logger.info(f"Base dir: {self.base_dir}")
        logger.info(f"State: {self.state_file}")
        logger.info("=" * 60)

        # Determine starting point
        if start_iteration is not None:
            iteration = start_iteration
            logger.info(f"Starting from iteration {iteration} (CLI arg)")
        elif self.state.get('phase_completed'):
            # Resume where the state file says we are (takes precedence over
            # config start_iteration, which only applies to a fresh project).
            iteration, start_phase = self._resume_point()
            start_iteration = iteration
            logger.info(f"Resuming at iteration {iteration}, phase {start_phase} (from state)")
        elif self.config.get('start_iteration'):
            iteration = self.config['start_iteration']
            logger.info(f"Starting from iteration {iteration} (from config)")
        elif self.state['iteration'] > 0:
            iteration = self.state['iteration']
            logger.info(f"Resuming from iteration {iteration} (from state)")
        else:
            iteration = self._get_starting_iteration()
            logger.info(f"Starting from iteration {iteration} (auto-detected)")

        # Import modules
        from .trainer import run_training
        from .compiler import run_compilation
        from .sampler import run_sampling, run_strained_sampling
        from .selector import run_selection
        from .reporter import run_report
        from .dft_runner import run_dft_calculations
        from .merger import run_merge
        from .checker import run_check

        # Get config shortcuts
        cfg = self.config
        paths = cfg.get('paths', {})
        training_cfg = cfg.get('training', {})
        seeds = training_cfg.get('seeds', [20, 40, 60, 80, 100])
        convergence = cfg['convergence']
        sampling_cfg = cfg.get('sampling', {})
        conditions = [tuple(c) for c in sampling_cfg.get('conditions', [(300, 0)])]

        # Main loop
        max_iterations = cfg.get('max_iterations', 100)
        while iteration <= max_iterations:
            self._check_shutdown()

            logger.info("")
            logger.info("#" * 60)
            logger.info(f"# ITERATION {iteration}")
            logger.info("#" * 60)

            self.state['iteration'] = iteration
            self.state['started_at'] = datetime.now().isoformat()
            self._save_state()

            # Determine starting phase
            if start_phase and iteration == (start_iteration or self.state['iteration']):
                phase_idx = PHASES.index(start_phase)
                start_phase = None  # Only use once
            else:
                phase_idx = 0

            # Run phases
            for phase in PHASES[phase_idx:]:
                self._check_shutdown()

                self.state['phase'] = phase
                self._save_state()

                success = False

                if phase == 'TRAIN':
                    dataset_path = self.base_dir / 'dataset' / str(iteration) / 'dataset.xyz'
                    template_config = self.base_dir / 'nequip_config.yaml'
                    if not template_config.exists() and 'nequip_config' in paths:
                        template_config = Path(paths['nequip_config'])

                    success = run_training(
                        self.base_dir, iteration, seeds, dataset_path,
                        template_config=template_config,
                        project_name=self.project_name,
                        timeout=training_cfg.get('timeout', 172800),
                        warm_start=training_cfg.get('warm_start'),
                    )

                elif phase == 'COMPILE':
                    nequip_cfg = cfg.get('nequip', {})
                    success = run_compilation(
                        self.base_dir, iteration, seeds,
                        modifiers=nequip_cfg.get('compile_modifiers'),
                        max_workers=nequip_cfg.get('compile_workers'),
                    )

                elif phase == 'SAMPLE':
                    if not sampling_cfg.get('enabled', True):
                        logger.info("NPT sampling disabled, skipping...")
                        success = True
                    else:
                        structures = sampling_cfg.get('structures')
                        relaxed_structure = paths.get('relaxed_structure')
                        if not structures and relaxed_structure is None:
                            logger.error(
                                "Set sampling.structures or paths.relaxed_structure in config")
                            return

                        success = run_sampling(
                            self.base_dir, iteration, seeds,
                            conditions, convergence,
                            structures=structures,
                            relaxed_structure_path=relaxed_structure,
                            timestep_fs=sampling_cfg.get('timestep_fs', 1.0),
                            equilibration_steps=sampling_cfg.get('equilibration_steps', 500),
                            production_steps=sampling_cfg.get('production_steps', 2000),
                            sample_interval=sampling_cfg.get('sample_interval', 50),
                            adaptive_sampling=sampling_cfg.get('adaptive', False),
                            parallel_workers=sampling_cfg.get('parallel_workers', 1),
                            legacy_name=self.project_name,
                            calculator_kwargs=cfg.get('nequip', {}).get('calculator'),
                        )

                elif phase == 'SAMPLE_STRAINED':
                    strained_cfg = cfg.get('sampling_strained', {})
                    if strained_cfg.get('enabled', False):
                        success = run_strained_sampling(
                            self.base_dir, iteration, seeds,
                            strained_cfg.get('temperatures', [300, 1200, 2400]),
                            convergence,
                            structures=sampling_cfg.get('structures'),
                            relaxed_structure_path=paths.get('relaxed_structure'),
                            timestep_fs=sampling_cfg.get('timestep_fs', 1.0),
                            equilibration_steps=strained_cfg.get('equilibration_steps', 300),
                            samples_per_strain=strained_cfg.get('samples_per_strain', 5),
                            sample_interval=strained_cfg.get('sample_interval', 20),
                            strain_magnitudes=strained_cfg.get('strain_magnitudes'),
                            include_random_strains=strained_cfg.get('include_random', True),
                            include_tensile_strains=strained_cfg.get('include_tensile', True),
                            parallel_workers=sampling_cfg.get('parallel_workers', 1),
                            legacy_name=self.project_name,
                            calculator_kwargs=cfg.get('nequip', {}).get('calculator'),
                        )
                    else:
                        logger.info("Strained sampling disabled, skipping...")
                        success = True

                elif phase == 'SELECT':
                    selection_cfg = cfg.get('selection', {})
                    uncertainty_metrics = cfg.get('uncertainty_metrics', {})
                    strained_cfg = cfg.get('sampling_strained', {})
                    success = run_selection(
                        self.base_dir, iteration,
                        n_candidates=selection_cfg.get('n_candidates', 20),
                        relaxed_structure_path=paths.get('relaxed_structure'),
                        max_volume_deviation=selection_cfg.get('max_volume_deviation', 0.5),
                        min_nearest_neighbor=selection_cfg.get('min_nearest_neighbor', 1.5),
                        include_strained=strained_cfg.get('enabled', True),
                        forces_metric=uncertainty_metrics.get('forces', 'mean'),
                        stress_metric=uncertainty_metrics.get('stress', 'mean'),
                        npt_forces_metric=uncertainty_metrics.get('npt_forces'),
                        strained_forces_metric=uncertainty_metrics.get('strained_forces'),
                        strain_stratified_config=selection_cfg.get('strain_stratified'),
                        diversity_config=selection_cfg.get('diversity_filter'),
                        source_quota=selection_cfg.get('source_quota'),
                        strain_category_quota=selection_cfg.get('strain_category_quota'),
                        random_fraction=selection_cfg.get('random_fraction', 0.0),
                        random_seed=selection_cfg.get('random_seed'),
                        source_name_max=selection_cfg.get('source_name_max'),
                        balance_config=selection_cfg.get('balance'),
                    )

                elif phase == 'REPORT':
                    metrics = run_report(self.base_dir, iteration, convergence)
                    if metrics:
                        self.state['history'].append(metrics)
                        self._save_state()
                    success = True

                elif phase == 'DFT':
                    dft_runner = self._get_dft_runner()
                    dft_cfg = cfg.get('dft', cfg.get('qe', {}))
                    success = run_dft_calculations(
                        self.base_dir, iteration, dft_runner,
                        dft_subdir=dft_cfg.get('subdir', 'qe'),
                        poll_interval=dft_cfg.get('poll_interval', 60),
                        timeout=dft_cfg.get('timeout', 2 * 86400),
                        min_success_rate=dft_cfg.get('min_success_rate', 0.5),
                        global_kpts=tuple(dft_cfg['kpts']) if 'kpts' in dft_cfg else None,
                        global_koffset=tuple(dft_cfg['koffset']) if 'koffset' in dft_cfg else None,
                        global_ecutwfc=dft_cfg.get('ecutwfc'),
                    )

                elif phase == 'MERGE':
                    dft_cfg = cfg.get('dft', cfg.get('qe', {}))
                    success = run_merge(
                        self.base_dir, iteration,
                        dft_subdir=dft_cfg.get('subdir', 'qe'),
                        dft_pattern=dft_cfg.get('output_pattern', '*.pwo'),
                        split_fractions=training_cfg.get('split'),
                    )

                elif phase == 'CHECK':
                    converged = run_check(self.base_dir, iteration, convergence)
                    if converged:
                        logger.info("")
                        logger.info("=" * 60)
                        logger.info("ACTIVE LEARNING COMPLETE")
                        logger.info("=" * 60)
                        self._save_state()
                        return
                    success = True

                if not success:
                    logger.error(f"Phase {phase} failed.")
                    logger.error("Check logs and fix the issue, then resume.")
                    self._save_state()
                    return

                self.state['phase_completed'].append(f"{iteration}:{phase}")
                self._save_state()

                # Runtime control: stop at a phase boundary / pick up config edits.
                ctl = self._read_control()
                why = self._should_stop(ctl, iteration, phase)
                if why:
                    logger.info(f"Stopping after {iteration}:{phase} ({why}). "
                                f"Relaunch with the same command to resume.")
                    self._save_state()
                    return
                if self._maybe_reload_config(ctl):
                    cfg = self.config
                    paths = cfg.get('paths', {})
                    training_cfg = cfg.get('training', {})
                    seeds = training_cfg.get('seeds', [20, 40, 60, 80, 100])
                    convergence = cfg['convergence']
                    sampling_cfg = cfg.get('sampling', {})
                    conditions = [tuple(c) for c in sampling_cfg.get('conditions', [(300, 0)])]
                    max_iterations = cfg.get('max_iterations', 100)

            # Next iteration
            iteration += 1

    def status(self):
        """Print current status."""
        print("=" * 60)
        print("Active Learning Status")
        print("=" * 60)
        print(f"Project: {self.project_name}")
        print(f"State file: {self.state_file}")
        print(f"Current iteration: {self.state['iteration']}")
        print(f"Current phase: {self.state['phase']}")
        print(f"Started at: {self.state['started_at']}")

        if self.state['history']:
            print("\nHistory:")
            for h in self.state['history']:
                print(f"  Iter {h['iteration']}: "
                      f"E_max={h['energy_std_max']*1000:.1f}meV, "
                      f"F_max={h['forces_std_max']*1000:.1f}meV/Å, "
                      f"S_max={h['stress_std_max']*1000:.2f}meV/Å³")


def main():
    parser = argparse.ArgumentParser(
        description='MLIP Active Learning Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start from iteration 1
  kvorum --config al_config.yaml --iter 1

  # Resume from specific phase
  kvorum --config al_config.yaml --iter 5 --phase SAMPLE

  # Run with nohup (recommended)
  nohup kvorum --config al_config.yaml --iter 1 > al.log 2>&1 &

  # Check status
  kvorum --config al_config.yaml --status
"""
    )
    parser.add_argument('--config', required=True, help='Config file path (YAML)')
    parser.add_argument('--iter', type=int, help='Start from specific iteration')
    parser.add_argument('--phase', choices=PHASES, help='Start from specific phase')
    parser.add_argument('--status', action='store_true', help='Show current status')

    args = parser.parse_args()

    runner = ActiveLearningRunner(args.config)

    if args.status:
        runner.status()
    else:
        runner.run(start_iteration=args.iter, start_phase=args.phase)


if __name__ == '__main__':
    main()
