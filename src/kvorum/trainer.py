"""
NequIP Training Module

Handles training of ensemble models with different seeds.
Runs all models in parallel and monitors process completion.

Two modes (driven by what the merger produced and by the ``warm_start`` arg):

- **Cold-start (default):** each iteration trains from random init. The data
  seed is fixed across the ensemble; model weight inits differ per seed.
- **Warm-start (``warm_start={'enabled': True, ...}``):** each iteration's seed-N
  model is initialized from ``{train_subdir}/{prev_iter}/seed{N}/.../best.ckpt``
  with the initial learning rate scaled down by ``warm_start['lr_scale']``.
  Per-seed lineage is preserved (seed-N → seed-N). Persistent splits
  (``train.xyz`` / ``val.xyz`` / ``test.xyz`` from the merger) are required for
  warm-start to be methodologically clean — without them, frames that were in
  seed-N-iter-(K-1)'s test set could land in seed-N-iter-K's train set, biasing
  test-RMSE measurements.

Dataset wiring is automatic: if ``{train,val,test}.xyz`` exist in the iteration's
dataset directory they are used directly (the template's ``split_dataset`` block is
dropped); otherwise the legacy single combined dataset is used and NequIP splits it
internally.
"""

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _find_latest_ckpt(seed_dir: Path) -> Optional[Path]:
    """Return the newest best.ckpt under a seed's training output tree."""
    ckpts = list(seed_dir.rglob('best.ckpt'))
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: p.stat().st_mtime)


def _deep_update(base: dict, updates: dict) -> dict:
    """Recursively update nested dict."""
    for key, value in updates.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def generate_nequip_config(
    config_file: Path,
    seed: int,
    iteration: int,
    dataset_path: Optional[Path],
    template_config: Path,
    project_name: str = "mlip",
    data_seed: int = 42,
    extra_config: Optional[Dict[str, Any]] = None,
    train_path: Optional[Path] = None,
    val_path: Optional[Path] = None,
    test_path: Optional[Path] = None,
    warm_start_ckpt: Optional[Path] = None,
    warm_start_lr_scale: float = 1.0,
) -> bool:
    """
    Generate NequIP config for a specific seed from template.

    Dataset wiring has two modes:

    - **Persistent-split mode (preferred):** pass ``train_path`` / ``val_path`` /
      ``test_path``; the resulting config sets ``train_file_path`` etc. and the
      template's ``split_dataset`` block is dropped (the model's built-in splitter
      is bypassed).
    - **Legacy mode (backward compat):** pass ``dataset_path``; the template's
      ``split_dataset.file_path`` (or flat ``file_path``) is set and NequIP splits
      internally with the template's fractions.

    Args:
        config_file: Output path for generated config
        seed: Model seed for weight initialization (varies per ensemble member)
        iteration: Current iteration number
        dataset_path: Single combined dataset (legacy mode). May be None when
            persistent-split paths are supplied.
        template_config: Path to template NequIP config YAML
        project_name: Project name for wandb logging (run name prefix)
        data_seed: Data seed for the dataloader shuffle (fixed across ensemble)
        extra_config: Additional config overrides (nested dict, deep-merged last)
        train_path / val_path / test_path: Per-split xyz files (persistent-split mode)
        warm_start_ckpt: If given, NequIP loads weights from this checkpoint into a
            freshly-built training module (fresh optimizer, scaled LR). The
            checkpoint must come from a model with the same architecture.
        warm_start_lr_scale: Multiplier applied to the optimizer's initial learning
            rate when warm-starting (typical 0.1-0.3). Ignored when
            ``warm_start_ckpt`` is None.

    Returns:
        True if config was generated successfully
    """
    if not template_config.exists():
        print(f"ERROR: Template config not found: {template_config}")
        return False

    with open(template_config) as f:
        config = yaml.safe_load(f)

    # Update model seed (weight initialization - varies per ensemble member)
    # Handle both flat and nested config structures.
    if 'training_module' in config and 'model' in config['training_module']:
        config['training_module']['model']['seed'] = seed
    elif 'model' in config:
        config['model']['seed'] = seed

    # ---- Dataset wiring: persistent splits vs legacy split_dataset ----
    using_persistent_splits = bool(train_path and val_path and test_path)
    if 'data' in config:
        config['data']['seed'] = data_seed
        if using_persistent_splits:
            # Drop the legacy `split_dataset` block and feed explicit paths.
            config['data'].pop('split_dataset', None)
            config['data'].pop('file_path', None)
            config['data']['train_file_path'] = [str(train_path)]
            config['data']['val_file_path'] = [str(val_path)]
            config['data']['test_file_path'] = [str(test_path)]
        else:
            if dataset_path is None:
                print("ERROR: must pass either dataset_path or "
                      "(train_path, val_path, test_path)")
                return False
            # Handle both nested split_dataset.file_path and flat file_path.
            if 'split_dataset' in config['data']:
                config['data']['split_dataset']['file_path'] = str(dataset_path)
            elif 'file_path' in config['data']:
                config['data']['file_path'] = str(dataset_path)
            else:
                config['data']['split_dataset'] = {'file_path': str(dataset_path)}
    elif not using_persistent_splits and dataset_path is None:
        print("ERROR: must pass either dataset_path or "
              "(train_path, val_path, test_path)")
        return False

    # ---- Warm-start: load weights via ModelFromCheckpoint, scale LR ----
    if warm_start_ckpt is not None:
        if not warm_start_ckpt.exists():
            print(f"ERROR: warm-start checkpoint not found: {warm_start_ckpt}")
            return False
        # The `nequip.model.ModelFromCheckpoint` builder loads model weights
        # from a checkpoint; the surrounding `training_module` (loss, optimizer,
        # LR scheduler) is built fresh from the current config. This is the
        # right mechanism for our use case: pretrained weights with a fresh
        # optimizer + scaled LR.
        #
        # Do NOT use `trainer.ckpt_path` or the top-level `ckpt_path` — those
        # resume the entire training state (including optimizer and LR
        # scheduler) verbatim, which would ignore lr_scale and also tie us to
        # the previous-iter LR-schedule state.
        tm_model = config.get('training_module', {}).get('model', {})
        if not tm_model:
            print("ERROR: training_module.model block not found in template")
            return False
        # Replace the from-scratch builder with ModelFromCheckpoint while
        # preserving compile_mode (default 'eager' for training).
        existing_compile_mode = tm_model.get('compile_mode', 'eager')
        config['training_module']['model'] = {
            '_target_': 'nequip.model.ModelFromCheckpoint',
            'checkpoint_path': str(warm_start_ckpt),
            'compile_mode': existing_compile_mode,
        }

        # Scale optimizer LR (located at training_module.optimizer.lr).
        opt = config.get('training_module', {}).get('optimizer', {})
        base_lr = opt.get('lr')
        if base_lr is None:
            print("WARNING: training_module.optimizer.lr not set in template; "
                  "warm_start_lr_scale has no effect.")
        else:
            new_lr = float(base_lr) * float(warm_start_lr_scale)
            opt['lr'] = new_lr
            print(f"  seed{seed}: warm-start lr {base_lr} → {new_lr} "
                  f"(scale={warm_start_lr_scale}); "
                  f"weights from {warm_start_ckpt.parent.name}/{warm_start_ckpt.name}")

    # Update wandb run name (nested under trainer.logger, or flat wandb).
    suffix = '-warmstart' if warm_start_ckpt is not None else ''
    run_name = f'{project_name}-seed{seed}-iter{iteration}{suffix}'
    if 'trainer' in config and 'logger' in config['trainer']:
        if isinstance(config['trainer']['logger'], dict):
            config['trainer']['logger']['name'] = run_name
    elif 'wandb' in config:
        config['wandb']['name'] = run_name

    # Apply extra config overrides
    if extra_config:
        config = _deep_update(config, extra_config)

    config_file.parent.mkdir(parents=True, exist_ok=True)
    with open(config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    return True


def check_training_complete(train_dir: Path, seed: int) -> bool:
    """Check if training for a specific seed completed successfully."""
    seed_dir = train_dir / f'seed{seed}'
    ckpts = list(seed_dir.glob('outputs/**/best.ckpt'))
    if not ckpts:
        return False

    # Also check for completion message in log
    log_path = seed_dir / 'train.log'
    if log_path.exists():
        with open(log_path, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 2048))
            tail = f.read().decode('utf-8', errors='ignore')
            if 'TEST RUN END' in tail or 'Training complete' in tail:
                return True
    return bool(ckpts)


def check_training_already_done(train_dir: Path, seeds: List[int]) -> bool:
    """Check if training was already completed for all seeds."""
    return all(check_training_complete(train_dir, seed) for seed in seeds)


def run_training(
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    dataset_path: Path,
    template_config: Optional[Path] = None,
    project_name: str = "mlip",
    train_subdir: str = 'nequip_train',
    poll_interval: int = 60,
    timeout: int = 172800,  # 48 hours default
    train_command: str = 'nequip-train',
    extra_config: Optional[Dict[str, Any]] = None,
    dataset_subdir: str = 'dataset',
    warm_start: Optional[Dict] = None,
) -> bool:
    """
    Run NequIP training for all seeds in parallel.

    Starts all training processes simultaneously and waits for all to complete.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        seeds: List of random seeds for ensemble
        dataset_path: Legacy single combined dataset (XYZ). Used as a fallback;
            if ``{dataset_subdir}/{iteration}/{train,val,test}.xyz`` exist, those
            persistent splits are preferred (see ``merger.py``).
        template_config: Path to NequIP config template. If None, uses
            ``base_dir/nequip_config.yaml``.
        project_name: Project name for wandb logging (run name prefix)
        train_subdir: Subdirectory for training outputs
        poll_interval: Seconds between status checks
        timeout: Maximum training time in seconds
        train_command: Command to run training (default: 'nequip-train')
        extra_config: Additional config overrides
        dataset_subdir: Subdirectory holding per-iteration datasets / splits
        warm_start: Optional dict to enable warm-starting from the previous
            iteration's checkpoints. Schema::

                {
                    'enabled': bool,
                    'lr_scale': float,  # multiplier for initial LR (e.g. 0.3)
                }

            When enabled, seed N at iter K loads
            ``{train_subdir}/{K-1}/seed{N}/.../best.ckpt`` and trains with scaled
            LR. If the previous-iter ckpt is missing for a seed, that seed
            cold-starts (with a warning).

    Returns:
        True when all training is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: TRAIN (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    train_dir = base_dir / train_subdir / str(iteration)
    train_dir.mkdir(parents=True, exist_ok=True)

    # Resolve persistent splits if present; fall back to legacy single-file.
    iter_dataset_dir = base_dir / dataset_subdir / str(iteration)
    train_xyz = iter_dataset_dir / 'train.xyz'
    val_xyz = iter_dataset_dir / 'val.xyz'
    test_xyz = iter_dataset_dir / 'test.xyz'
    have_persistent_splits = (train_xyz.exists() and val_xyz.exists()
                              and test_xyz.exists())
    if have_persistent_splits:
        print(f"Using persistent splits from {iter_dataset_dir}/")
    elif Path(dataset_path).exists():
        print(f"No persistent splits found — using legacy dataset {dataset_path}")
    else:
        print(f"ERROR: neither {iter_dataset_dir}/{{train,val,test}}.xyz "
              f"nor {dataset_path} exists.")
        return False

    # Check if already complete
    if check_training_already_done(train_dir, seeds):
        print("Training already complete (all best.ckpt exist), skipping...")
        return True

    # Find template config
    if template_config is None:
        template_config = base_dir / 'nequip_config.yaml'
    template_config = Path(template_config)

    if not template_config.exists():
        print(f"ERROR: NequIP template config not found: {template_config}")
        print("Please create a nequip_config.yaml in your base_dir or specify template_config")
        return False

    # Resolve warm-start config.
    warm_start = warm_start or {}
    warm_start_enabled = bool(warm_start.get('enabled', False))
    lr_scale = float(warm_start.get('lr_scale', 0.3))

    if warm_start_enabled:
        prev_train_dir = base_dir / train_subdir / str(iteration - 1)
        if not prev_train_dir.exists():
            print(f"WARNING: warm-start enabled but {prev_train_dir} missing; "
                  f"falling back to cold-start for all seeds.")
            warm_start_enabled = False

    # Generate configs
    print(f"Generating configs for seeds: {seeds}")
    print(f"  Template: {template_config}")
    if warm_start_enabled:
        print(f"  Warm-start mode: lr_scale={lr_scale}, "
              f"per-seed checkpoints from iter {iteration - 1}")

    for seed in seeds:
        config_file = train_dir / f'seed{seed}' / 'config.yaml'
        if config_file.exists():
            print(f"  Config exists for seed{seed}")
            continue

        # Per-seed warm-start ckpt resolution.
        ws_ckpt: Optional[Path] = None
        if warm_start_enabled:
            prev_seed_dir = base_dir / train_subdir / str(iteration - 1) / f'seed{seed}'
            ws_ckpt = _find_latest_ckpt(prev_seed_dir) if prev_seed_dir.exists() else None
            if ws_ckpt is None:
                print(f"  seed{seed}: WARN no checkpoint at "
                      f"{prev_seed_dir} — cold-starting this seed.")

        kwargs: Dict[str, Any] = {
            'config_file': config_file,
            'seed': seed,
            'iteration': iteration,
            'dataset_path': None,
            'template_config': template_config,
            'project_name': project_name,
            'extra_config': extra_config,
            'warm_start_ckpt': ws_ckpt,
            'warm_start_lr_scale': lr_scale if ws_ckpt else 1.0,
        }
        if have_persistent_splits:
            kwargs.update({
                'train_path': train_xyz,
                'val_path': val_xyz,
                'test_path': test_xyz,
            })
        else:
            kwargs['dataset_path'] = dataset_path

        success = generate_nequip_config(**kwargs)
        if not success:
            return False
        mode = 'warm-start' if ws_ckpt else 'cold-start'
        print(f"  Created config for seed{seed} ({mode})")

    # Start all training processes in parallel
    print(f"\nStarting {len(seeds)} training processes in parallel...")
    processes = {}

    for seed in seeds:
        seed_dir = train_dir / f'seed{seed}'

        # Skip if already complete
        if check_training_complete(train_dir, seed):
            print(f"  seed{seed}: Already complete, skipping")
            continue

        log_file = open(seed_dir / 'train.log', 'w')

        proc = subprocess.Popen(
            [train_command, '-cn', 'config.yaml'],
            cwd=seed_dir,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        processes[seed] = {
            'process': proc,
            'log_file': log_file,
            'pid': proc.pid,
        }

        # Save PID for reference
        with open(seed_dir / 'train.pid', 'w') as f:
            f.write(str(proc.pid))

        print(f"  Started seed{seed} (PID: {proc.pid})")

    if not processes:
        print("All training already complete!")
        return True

    # Wait for all processes to complete
    print(f"\nWaiting for training to complete (polling every {poll_interval}s)...")
    start_time = time.time()

    while time.time() - start_time < timeout:
        # Check status of all processes
        running = []
        completed = []

        for seed, info in processes.items():
            if info['process'].poll() is None:
                running.append(seed)
            else:
                completed.append(seed)

        elapsed = (time.time() - start_time) / 60
        print(f"  [{elapsed:.0f}m] Running: {running}, Completed: {completed}")

        if not running:
            break

        time.sleep(poll_interval)

    # Close log files
    for seed, info in processes.items():
        info['log_file'].close()

    # Check results
    all_success = True
    print(f"\nTraining results:")

    for seed in seeds:
        seed_dir = train_dir / f'seed{seed}'
        ckpts = list(seed_dir.glob('outputs/**/best.ckpt'))

        if seed in processes:
            return_code = processes[seed]['process'].returncode
        else:
            return_code = 0  # Was already complete

        # Check if training actually completed
        train_completed = check_training_complete(train_dir, seed)

        if return_code == 0 and ckpts:
            print(f"  seed{seed}: SUCCESS (exit code {return_code})")
        elif ckpts and train_completed:
            print(f"  seed{seed}: SUCCESS (completed, ckpt found)")
        else:
            print(f"  seed{seed}: FAILED (exit code {return_code}, ckpt: {bool(ckpts)}, complete: {train_completed})")
            all_success = False

    if all_success:
        elapsed_total = (time.time() - start_time) / 60
        print(f"\nAll training complete in {elapsed_total:.0f} minutes!")
    else:
        print("\nSome training jobs failed. Check train.log files for details.")

    return all_success
