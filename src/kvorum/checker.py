"""
Convergence Check Module

Checks if all convergence criteria are met based on uncertainty statistics.
"""

import json
from pathlib import Path
from typing import Dict, Optional


def run_check(
    base_dir: Path,
    iteration: int,
    convergence: Dict[str, float],
    npt_subdir: str = 'npt_active_learning',
    data_filename: str = 'uncertainty_data.json',
) -> bool:
    """
    Check convergence and decide whether to continue.

    Compares maximum uncertainties against thresholds. Convergence is achieved
    when ALL metrics are below their respective thresholds.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        convergence: Dict with convergence thresholds:
            - 'energy_std': Energy std threshold in eV
            - 'forces_std': Forces std threshold in eV/Å
            - 'stress_std': Stress std threshold in eV/Å³
        npt_subdir: Subdirectory containing sampling results
        data_filename: Name of the uncertainty data JSON file

    Returns:
        True if converged (should stop), False to continue
    """
    print(f"\n{'='*60}")
    print(f"PHASE: CHECK (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    output_dir = base_dir / npt_subdir / str(iteration)
    data_file = output_dir / data_filename

    if not data_file.exists():
        print("No data file found, continuing...")
        return False

    with open(data_file) as f:
        data = json.load(f)

    e_max = max(data['energy_std'])
    f_max = max(data['forces_std'])
    s_max = max(data['stress_std'])

    e_converged = e_max < convergence['energy_std']
    f_converged = f_max < convergence['forces_std']
    s_converged = s_max < convergence['stress_std']

    all_converged = e_converged and f_converged and s_converged

    print(f"\nConvergence check:")
    print(f"  Energy:  max={e_max*1000:.2f} meV, thr={convergence['energy_std']*1000:.1f} meV -> {'OK' if e_converged else 'CONTINUE'}")
    print(f"  Forces:  max={f_max*1000:.2f} meV/Å, thr={convergence['forces_std']*1000:.1f} meV/Å -> {'OK' if f_converged else 'CONTINUE'}")
    print(f"  Stress:  max={s_max*1000:.3f} meV/Å³, thr={convergence['stress_std']*1000:.2f} meV/Å³ -> {'OK' if s_converged else 'CONTINUE'}")

    if all_converged:
        print("\n*** CONVERGENCE ACHIEVED ***")
        print("Active learning complete!")
    else:
        print(f"\nProceeding to iteration {iteration + 1}...")

    return all_converged


def check_improvement(
    base_dir: Path,
    iteration: int,
    min_improvement: float = 0.05,
    lookback: int = 3,
    npt_subdir: str = 'npt_active_learning',
    data_filename: str = 'uncertainty_data.json',
) -> Dict[str, bool]:
    """
    Check if there's sufficient improvement over recent iterations.

    Useful for detecting when active learning has stagnated.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        min_improvement: Minimum fractional improvement required (e.g., 0.05 = 5%)
        lookback: Number of previous iterations to compare against
        npt_subdir: Subdirectory containing sampling results
        data_filename: Name of the uncertainty data JSON file

    Returns:
        Dict with 'improving' (bool), 'energy_improved', 'forces_improved', 'stress_improved'
    """
    base_dir = Path(base_dir)

    # Collect metrics from recent iterations
    metrics_history = []
    for it in range(max(0, iteration - lookback), iteration + 1):
        data_file = base_dir / npt_subdir / str(it) / data_filename
        if data_file.exists():
            with open(data_file) as f:
                data = json.load(f)
            metrics_history.append({
                'iteration': it,
                'energy_max': max(data['energy_std']),
                'forces_max': max(data['forces_std']),
                'stress_max': max(data['stress_std']),
            })

    if len(metrics_history) < 2:
        return {
            'improving': True,  # Not enough data, assume improving
            'energy_improved': True,
            'forces_improved': True,
            'stress_improved': True,
        }

    # Compare current to earliest in lookback window
    current = metrics_history[-1]
    earliest = metrics_history[0]

    e_improvement = (earliest['energy_max'] - current['energy_max']) / earliest['energy_max']
    f_improvement = (earliest['forces_max'] - current['forces_max']) / earliest['forces_max']
    s_improvement = (earliest['stress_max'] - current['stress_max']) / earliest['stress_max']

    return {
        'improving': any([
            e_improvement > min_improvement,
            f_improvement > min_improvement,
            s_improvement > min_improvement,
        ]),
        'energy_improved': e_improvement > min_improvement,
        'forces_improved': f_improvement > min_improvement,
        'stress_improved': s_improvement > min_improvement,
        'energy_change': e_improvement,
        'forces_change': f_improvement,
        'stress_change': s_improvement,
    }
