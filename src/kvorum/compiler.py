"""
Model Compilation Module

Compiles trained NequIP models to optimized .pt2 format for fast inference.
This module is NequIP-specific but framework-agnostic in terms of the project.
"""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Optional, Tuple


def compile_model(
    checkpoint: Path,
    output: Path,
    device: str = 'cuda',
    mode: str = 'aotinductor',
    target: str = 'ase',
    modifiers: Optional[List[str]] = None,
) -> bool:
    """
    Compile a single NequIP checkpoint to pt2 format.

    Args:
        checkpoint: Path to the checkpoint file
        output: Path for the compiled model output
        device: Device to compile for ('cuda' or 'cpu')
        mode: Compilation mode (default: 'aotinductor')
        target: Target interface (default: 'ase')
        modifiers: Optional ``nequip-compile --modifiers`` list, e.g.
            ``['enable_OpenEquivariance']`` (NequIP >= 0.19)

    Returns:
        True if compilation succeeded
    """
    cmd = [
        'nequip-compile',
        str(checkpoint),
        str(output),
        '--device', device,
        '--mode', mode,
        '--target', target
    ]
    if modifiers:
        cmd += ['--modifiers', *modifiers]

    # Each compile gets its own Inductor cache: concurrent compiles sharing one
    # cache can corrupt each other's generated C++.
    output = Path(output)
    env = dict(os.environ)
    env['TORCHINDUCTOR_CACHE_DIR'] = str(output.parent / '.inductor_cache' / output.stem)

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        log = output.with_suffix('.compile.log')
        log.write_text(' '.join(cmd) + '\n\n' + result.stdout + '\n' + result.stderr)
        print(f"  nequip-compile failed, see {log}")
    return result.returncode == 0


def _prepare_compilation_task(
    seed: int,
    train_dir: Path,
    built_dir: Path,
    checkpoint_pattern: str = 'outputs/**/best.ckpt',
    output_pattern: str = 'seed{seed}.nequip.pt2',
) -> Optional[Tuple[int, Path, Path]]:
    """
    Prepare a compilation task for a seed.

    Args:
        seed: Model seed number
        train_dir: Directory containing training outputs
        built_dir: Directory for compiled models
        checkpoint_pattern: Glob pattern for finding checkpoints
        output_pattern: Pattern for output filename (must contain {seed})

    Returns:
        (seed, checkpoint, output) tuple if compilation needed, None otherwise
    """
    output_model = built_dir / output_pattern.format(seed=seed)

    if output_model.exists():
        print(f"  seed{seed}: Already compiled")
        return None

    ckpts = list((train_dir / f'seed{seed}').glob(checkpoint_pattern))

    if not ckpts:
        print(f"  seed{seed}: No checkpoint found, skipping")
        return None

    ckpt = max(ckpts, key=lambda p: p.stat().st_mtime)
    return (seed, ckpt, output_model)


def _compile_task(
    seed: int,
    ckpt: Path,
    output: Path,
    device: str,
    modifiers: Optional[List[str]] = None,
) -> Tuple[int, bool]:
    """
    Run compilation for a single seed.

    Args:
        seed: Model seed
        ckpt: Checkpoint path
        output: Output path
        device: Target device

    Returns:
        (seed, success) tuple
    """
    success = compile_model(ckpt, output, device, modifiers=modifiers)
    return (seed, success)


def run_compilation(
    base_dir: Path,
    iteration: int,
    seeds: List[int],
    device: str = 'cuda',
    train_subdir: str = 'nequip_train',
    built_subdir: str = 'built_models',
    checkpoint_pattern: str = 'outputs/**/best.ckpt',
    output_pattern: str = 'seed{seed}.nequip.pt2',
    max_workers: Optional[int] = None,
    modifiers: Optional[List[str]] = None,
) -> bool:
    """
    Compile all trained models for the iteration in parallel.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        seeds: List of model seeds
        device: Target device ('cuda' or 'cpu')
        train_subdir: Subdirectory containing training outputs
        built_subdir: Subdirectory for compiled models
        checkpoint_pattern: Glob pattern for finding checkpoints
        output_pattern: Pattern for output filename
        max_workers: Maximum parallel compilations (default: number of seeds)

    Returns:
        True when all models are compiled
    """
    print(f"\n{'='*60}")
    print(f"PHASE: COMPILE (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    built_dir = base_dir / built_subdir / str(iteration)
    built_dir.mkdir(parents=True, exist_ok=True)

    train_dir = base_dir / train_subdir / str(iteration)

    # Prepare tasks and count already compiled
    tasks = []
    already_compiled = 0
    for seed in seeds:
        task = _prepare_compilation_task(
            seed, train_dir, built_dir,
            checkpoint_pattern=checkpoint_pattern,
            output_pattern=output_pattern,
        )
        if task is None:
            # Check if it was already compiled (output exists)
            output_model = built_dir / output_pattern.format(seed=seed)
            if output_model.exists():
                already_compiled += 1
        else:
            tasks.append(task)

    if not tasks:
        print(f"\nCompiled {already_compiled}/{len(seeds)} models")
        return already_compiled == len(seeds)

    # Run compilations in parallel
    print(f"\n  Compiling {len(tasks)} models in parallel...")
    for seed, ckpt, _ in tasks:
        print(f"  seed{seed}: Compiling from {ckpt.parent.name}/{ckpt.name}...")

    compiled_count = already_compiled
    n_workers = max_workers if max_workers is not None else len(tasks)

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(_compile_task, seed, ckpt, output, device, modifiers): seed
            for seed, ckpt, output in tasks
        }

        for future in as_completed(futures):
            seed, success = future.result()
            if success:
                print(f"  seed{seed}: Done")
                compiled_count += 1
            else:
                print(f"  seed{seed}: FAILED")

    success = compiled_count == len(seeds)
    print(f"\nCompiled {compiled_count}/{len(seeds)} models")
    return success
