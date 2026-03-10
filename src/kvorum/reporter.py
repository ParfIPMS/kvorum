"""
Report Generation Module

Generates plots and metrics reports for each iteration.
Saves data for tracking progress across iterations.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def generate_plots(
    data: Dict,
    report_dir: Path,
    iteration: int,
    convergence: Dict[str, float],
) -> None:
    """
    Generate all uncertainty plots.

    Args:
        data: Uncertainty data dict with 'energy_std', 'forces_std', 'stress_std', 'volume_per_atom'
        report_dir: Directory to save plots
        iteration: Current iteration number
        convergence: Convergence thresholds
    """
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt

    _plot_distributions(data, report_dir, convergence)
    _plot_vs_volume(data, report_dir)
    _plot_correlations(data, report_dir)


def _plot_distributions(data: Dict, report_dir: Path, convergence: Dict) -> None:
    """Plot uncertainty distributions."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    ax = axes[0]
    ax.hist(np.array(data['energy_std']) * 1000, bins=50,
            color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(convergence['energy_std'] * 1000, color='r',
               linestyle='--', lw=2, label='Threshold')
    ax.set_xlabel('Energy Std (meV)')
    ax.set_ylabel('Count')
    ax.set_title('Energy Uncertainty')
    ax.legend()

    ax = axes[1]
    ax.hist(np.array(data['forces_std']) * 1000, bins=50,
            color='coral', edgecolor='white', alpha=0.8)
    ax.axvline(convergence['forces_std'] * 1000, color='r',
               linestyle='--', lw=2, label='Threshold')
    ax.set_xlabel('Forces Std (meV/Å)')
    ax.set_ylabel('Count')
    ax.set_title('Forces Uncertainty')
    ax.legend()

    ax = axes[2]
    ax.hist(np.array(data['stress_std']) * 1000, bins=50,
            color='seagreen', edgecolor='white', alpha=0.8)
    ax.axvline(convergence['stress_std'] * 1000, color='r',
               linestyle='--', lw=2, label='Threshold')
    ax.set_xlabel('Stress Std (meV/Å³)')
    ax.set_ylabel('Count')
    ax.set_title('Stress Uncertainty')
    ax.legend()

    plt.tight_layout()
    plt.savefig(report_dir / 'uncertainty_distributions.png', dpi=150)
    plt.close()


def _plot_vs_volume(data: Dict, report_dir: Path) -> None:
    """Plot uncertainty vs volume."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    vol = np.array(data['volume_per_atom'])

    ax = axes[0]
    ax.scatter(vol, np.array(data['energy_std']) * 1000,
               alpha=0.5, s=15, c='steelblue')
    ax.set_xlabel('Volume per atom (Å³/atom)')
    ax.set_ylabel('Energy Std (meV)')
    ax.set_title('Energy vs Volume')

    ax = axes[1]
    ax.scatter(vol, np.array(data['forces_std']) * 1000,
               alpha=0.5, s=15, c='coral')
    ax.set_xlabel('Volume per atom (Å³/atom)')
    ax.set_ylabel('Forces Std (meV/Å)')
    ax.set_title('Forces vs Volume')

    ax = axes[2]
    ax.scatter(vol, np.array(data['stress_std']) * 1000,
               alpha=0.5, s=15, c='seagreen')
    ax.set_xlabel('Volume per atom (Å³/atom)')
    ax.set_ylabel('Stress Std (meV/Å³)')
    ax.set_title('Stress vs Volume')

    plt.tight_layout()
    plt.savefig(report_dir / 'uncertainty_vs_volume.png', dpi=150)
    plt.close()


def _plot_correlations(data: Dict, report_dir: Path) -> None:
    """Plot correlations between uncertainties."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    e = np.array(data['energy_std'])
    f = np.array(data['forces_std'])
    s = np.array(data['stress_std'])

    ax = axes[0]
    ax.scatter(e * 1000, f * 1000, alpha=0.3, s=10)
    ax.set_xlabel('Energy Std (meV)')
    ax.set_ylabel('Forces Std (meV/Å)')
    corr = np.corrcoef(e, f)[0, 1]
    ax.set_title(f'E vs F (corr: {corr:.3f})')

    ax = axes[1]
    ax.scatter(e * 1000, s * 1000, alpha=0.3, s=10)
    ax.set_xlabel('Energy Std (meV)')
    ax.set_ylabel('Stress Std (meV/Å³)')
    corr = np.corrcoef(e, s)[0, 1]
    ax.set_title(f'E vs S (corr: {corr:.3f})')

    ax = axes[2]
    ax.scatter(f * 1000, s * 1000, alpha=0.3, s=10)
    ax.set_xlabel('Forces Std (meV/Å)')
    ax.set_ylabel('Stress Std (meV/Å³)')
    corr = np.corrcoef(f, s)[0, 1]
    ax.set_title(f'F vs S (corr: {corr:.3f})')

    plt.tight_layout()
    plt.savefig(report_dir / 'uncertainty_correlations.png', dpi=150)
    plt.close()


def generate_text_report(
    data: Dict,
    report_dir: Path,
    iteration: int,
    convergence: Dict[str, float],
) -> Dict:
    """
    Generate text summary report and return metrics.

    Args:
        data: Uncertainty data dict
        report_dir: Directory to save report
        iteration: Current iteration number
        convergence: Convergence thresholds

    Returns:
        Dict with computed metrics
    """
    e = np.array(data['energy_std'])
    f = np.array(data['forces_std'])
    s = np.array(data['stress_std'])

    metrics = {
        'iteration': iteration,
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(data['row_id']),
        'energy_std_mean': float(np.nanmean(e)),
        'energy_std_max': float(np.nanmax(e)),
        'forces_std_mean': float(np.nanmean(f)),
        'forces_std_max': float(np.nanmax(f)),
        'stress_std_mean': float(np.nanmean(s)),
        'stress_std_max': float(np.nanmax(s)),
    }

    e_converged = metrics['energy_std_max'] < convergence['energy_std']
    f_converged = metrics['forces_std_max'] < convergence['forces_std']
    s_converged = metrics['stress_std_max'] < convergence['stress_std']

    report = []
    report.append(f"Active Learning Report - Iteration {iteration}")
    report.append("=" * 50)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append("UNCERTAINTY STATISTICS")
    report.append("-" * 50)
    report.append(f"Total samples: {metrics['n_samples']}")
    report.append("")
    report.append(f"Energy (threshold: {convergence['energy_std']*1000:.1f} meV):")
    report.append(f"  Mean: {metrics['energy_std_mean']*1000:.2f} meV")
    report.append(f"  Max:  {metrics['energy_std_max']*1000:.2f} meV")
    report.append("")
    report.append(f"Forces (threshold: {convergence['forces_std']*1000:.1f} meV/Å):")
    report.append(f"  Mean: {metrics['forces_std_mean']*1000:.2f} meV/Å")
    report.append(f"  Max:  {metrics['forces_std_max']*1000:.2f} meV/Å")
    report.append("")
    report.append(f"Stress (threshold: {convergence['stress_std']*1000:.2f} meV/Å³):")
    report.append(f"  Mean: {metrics['stress_std_mean']*1000:.3f} meV/Å³")
    report.append(f"  Max:  {metrics['stress_std_max']*1000:.3f} meV/Å³")
    report.append("")
    report.append("CONVERGENCE STATUS")
    report.append("-" * 50)
    report.append(f"Energy:  {'CONVERGED' if e_converged else 'NOT CONVERGED'}")
    report.append(f"Forces:  {'CONVERGED' if f_converged else 'NOT CONVERGED'}")
    report.append(f"Stress:  {'CONVERGED' if s_converged else 'NOT CONVERGED'}")
    report.append("")

    if e_converged and f_converged and s_converged:
        report.append("*** ALL CRITERIA MET - TRAINING COMPLETE ***")
    else:
        report.append("Continue to next iteration...")

    with open(report_dir / 'report.txt', 'w') as f_out:
        f_out.write('\n'.join(report))

    # Print to console
    print('\n'.join(report))

    return metrics


def run_report(
    base_dir: Path,
    iteration: int,
    convergence: Dict[str, float],
    npt_subdir: str = 'npt_active_learning',
    reports_subdir: str = 'reports',
    data_filename: str = 'uncertainty_data.json',
) -> Dict:
    """
    Generate plots and metrics report.

    Args:
        base_dir: Base directory for active learning
        iteration: Current iteration number
        convergence: Convergence thresholds
        npt_subdir: Subdirectory containing sampling results
        reports_subdir: Subdirectory for reports
        data_filename: Name of the uncertainty data JSON file

    Returns:
        Metrics dict for history tracking
    """
    print(f"\n{'='*60}")
    print(f"PHASE: REPORT (Iteration {iteration})")
    print(f"{'='*60}")

    base_dir = Path(base_dir)
    output_dir = base_dir / npt_subdir / str(iteration)
    report_dir = base_dir / reports_subdir / str(iteration)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    data_file = output_dir / data_filename
    if not data_file.exists():
        print(f"Warning: No data file found at {data_file}")
        return {}

    with open(data_file) as f:
        data = json.load(f)

    # Generate plots
    generate_plots(data, report_dir, iteration, convergence)

    # Generate text report and get metrics
    metrics = generate_text_report(data, report_dir, iteration, convergence)

    print(f"\nReports saved to: {report_dir}")

    return metrics


def plot_convergence_history(
    base_dir: Path,
    convergence: Dict[str, float],
    npt_subdir: str = 'npt_active_learning',
    data_filename: str = 'uncertainty_data.json',
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot convergence history across all iterations.

    Args:
        base_dir: Base directory for active learning
        convergence: Convergence thresholds
        npt_subdir: Subdirectory containing sampling results
        data_filename: Name of the uncertainty data JSON file
        output_path: Path for output plot (default: base_dir/convergence_history.png)
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    base_dir = Path(base_dir)

    # Collect data from all iterations
    iterations = []
    e_max = []
    f_max = []
    s_max = []

    npt_dir = base_dir / npt_subdir
    if not npt_dir.exists():
        print("No sampling data found")
        return

    for it_dir in sorted(npt_dir.iterdir()):
        if not it_dir.is_dir() or not it_dir.name.isdigit():
            continue

        data_file = it_dir / data_filename
        if not data_file.exists():
            continue

        with open(data_file) as f:
            data = json.load(f)

        iterations.append(int(it_dir.name))
        e_max.append(max(data['energy_std']))
        f_max.append(max(data['forces_std']))
        s_max.append(max(data['stress_std']))

    if not iterations:
        print("No iteration data found")
        return

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    ax = axes[0]
    ax.plot(iterations, np.array(e_max) * 1000, 'o-', color='steelblue', lw=2)
    ax.axhline(convergence['energy_std'] * 1000, color='r', linestyle='--', label='Threshold')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Max Energy Std (meV)')
    ax.set_title('Energy Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(iterations, np.array(f_max) * 1000, 'o-', color='coral', lw=2)
    ax.axhline(convergence['forces_std'] * 1000, color='r', linestyle='--', label='Threshold')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Max Forces Std (meV/Å)')
    ax.set_title('Forces Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(iterations, np.array(s_max) * 1000, 'o-', color='seagreen', lw=2)
    ax.axhline(convergence['stress_std'] * 1000, color='r', linestyle='--', label='Threshold')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Max Stress Std (meV/Å³)')
    ax.set_title('Stress Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = base_dir / 'convergence_history.png'
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Convergence history plot saved to: {output_path}")
