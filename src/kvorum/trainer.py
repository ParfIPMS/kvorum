"""
NequIP Training Module

Handles training of ensemble models with different seeds.
Runs all models in parallel and monitors process completion.
"""

import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

import yaml


def generate_nequip_config(
    config_file: Path,
    seed: int,
    iteration: int,
    dataset_path: Path,
    template_config: Path,
    project_name: str = "mlip",
    data_seed: int = 42,
    extra_config: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Generate NequIP config for a specific seed from template.

    Args:
        config_file: Output path for generated config
        seed: Model seed for weight initialization (varies per ensemble member)
        iteration: Current iteration number
        dataset_path: Path to training dataset
        template_config: Path to template NequIP config YAML
        project_name: Project name for wandb logging
        data_seed: Data seed for train/val/test split (fixed across ensemble)
        extra_config: Additional config overrides (nested dict)

    Returns:
        True if config was generated successfully
    """
    if not template_config.exists():
        print(f"ERROR: Template config not found: {template_config}")
        return False

    with open(template_config) as f:
        config = yaml.safe_load(f)

    # Update model seed (weight initialization - varies per ensemble member)
    # Handle both flat and nested config structures
    if 'training_module' in config and 'model' in config['training_module']:
        config['training_module']['model']['seed'] = seed
    elif 'model' in config:
        config['model']['seed'] = seed

    # Keep data seed fixed (train/val/test split - same for all ensemble members)
    if 'data' in config:
        config['data']['seed'] = data_seed
        # Update dataset path
        if 'split_dataset' in config['data']:
            config['data']['split_dataset']['file_path'] = str(dataset_path)
        elif 'file_path' in config['data']:
            config['data']['file_path'] = str(dataset_path)

    # Update wandb run name
    run_name = f'{project_name}-seed{seed}-iter{iteration}'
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


def _deep_update(base: dict, updates: dict) -> dict:
    """Recursively update nested dict."""
    for key, value in updates.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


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
) -> bool:
    """
    Run NequIP training for all seeds in parallel.

    Starts all training processes simultaneously and waits for all to complete.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        seeds: List of random seeds for ensemble
        dataset_path: Path to training dataset (XYZ format)
        template_config: Path to NequIP config template. If None, uses base_dir/nequip_config.yaml
        project_name: Project name for wandb logging
        train_subdir: Subdirectory for training outputs
        poll_interval: Seconds between status checks
        timeout: Maximum training time in seconds
        train_command: Command to run training (default: 'nequip-train')
        extra_config: Additional config overrides

    Returns:
        True when all training is complete
    """
    print(f"\n{'='*60}")
    print(f"PHASE: TRAIN (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    train_dir = base_dir / train_subdir / str(iteration)
    train_dir.mkdir(parents=True, exist_ok=True)

    if not Path(dataset_path).exists():
        print(f"ERROR: Dataset not found: {dataset_path}")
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

    # Generate configs
    print(f"Generating configs for seeds: {seeds}")
    print(f"  Template: {template_config}")
    print(f"  Dataset: {dataset_path}")

    for seed in seeds:
        config_file = train_dir / f'seed{seed}' / 'config.yaml'
        if not config_file.exists():
            success = generate_nequip_config(
                config_file, seed, iteration, dataset_path,
                template_config, project_name, extra_config=extra_config
            )
            if not success:
                return False
            print(f"  Created config for seed{seed}")
        else:
            print(f"  Config exists for seed{seed}")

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
