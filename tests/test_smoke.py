"""
Smoke tests that need neither NequIP, a GPU nor a DFT code.

The loop test swaps the NequIP committee for three slightly different
Lennard-Jones calculators and the DFT code for ASE's EMT, so every phase
between COMPILE and CHECK runs for real on a laptop in well under a minute.
"""
import json

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from kvorum.dft import build_runner, run_dft_calculations
from kvorum.dft.ase_calculator import ASECalculatorRunner
from kvorum.dft.qe import QuantumEspressoRunner
from kvorum.merger import assign_split, run_merge, structure_hash

PSEUDOS = {'Si': 'Si.upf', 'C': 'C.upf'}


def _sic(n=1):
    return bulk('SiC', 'zincblende', a=4.36, cubic=True) * (n, n, n)


# ---------------------------------------------------------------- QE inputs
def test_qe_inputs_follow_the_config(tmp_path):
    runner = QuantumEspressoRunner(
        PSEUDOS, '/pseudos', ecutwfc=40.0, kpts=(2, 2, 2), np=8, npool=2, parallel_runs=2,
        system_params={'ecutrho': 320.0, 'occupations': 'smearing', 'smearing': 'gaussian'},
        command='srun -n {np} pw.x -nk {npool}', env=['module load qe/7.5'])
    frames = [_sic(), _sic(), _sic()]
    meta = [{'kpts': (2, 2, 2)}, {'kpts': (4, 4, 4), 'ecutwfc': 60.0, 'anything_else': 1}, {}]
    assert runner.generate_inputs(frames, ['a', 'b', 'c'], tmp_path, metadata=meta)

    a, b = (tmp_path / 'a.rlx.in').read_text(), (tmp_path / 'b.rlx.in').read_text()
    assert 'ecutrho          = 320.0' in a          # explicit value wins over 4 x ecutwfc
    assert 'ecutwfc          = 40.0' in a and 'ecutwfc          = 60.0' in b
    assert '4 4 4' in b.split('K_POINTS')[1]

    scripts = [(tmp_path / f'run{i}.sh').read_text() for i in (1, 2)]
    assert all('module load qe/7.5' in s for s in scripts)
    commands = [l for s in scripts for l in s.splitlines() if l.rstrip().endswith('.rlx.pwo')]
    assert len(commands) == 3
    assert all(l.startswith('srun -n 8 pw.x -nk 2 -i ') for l in commands)


def test_default_dual_is_four(tmp_path):
    runner = QuantumEspressoRunner(PSEUDOS, '/pseudos', ecutwfc=50.0)
    runner.generate_inputs([_sic()], ['x'], tmp_path)
    assert 'ecutrho          = 200.0' in (tmp_path / 'x.rlx.in').read_text()


def test_legacy_and_sectioned_config_build_the_same_runner():
    legacy = {'paths': {'pseudo_dir': '/p'}, 'pseudopotentials': PSEUDOS,
              'dft': {'code': 'qe', 'ecutwfc': 70.0, 'kpts': [3, 3, 3], 'np': 16, 'degauss': 0.005,
                      'system_params': {'smearing': 'gaussian'}}}
    new = {'dft': {'code': 'qe', 'qe': {'pseudopotentials': PSEUDOS, 'pseudo_dir': '/p', 'ecutwfc': 70.0,
                                        'kpts': [3, 3, 3], 'np': 16, 'degauss': 0.005,
                                        'system_params': {'smearing': 'gaussian'}}}}
    a, b = build_runner(legacy), build_runner(new)
    for attr in ('pseudopotentials', 'pseudo_dir', 'ecutwfc', 'kpts', 'np', 'system_params', 'command'):
        assert getattr(a, attr) == getattr(b, attr), attr
    assert isinstance(build_runner({'dft': {'code': 'ase', 'ase': {'calculator': 'ase.calculators.emt.EMT'}}}),
                      ASECalculatorRunner)
    with pytest.raises(ValueError):
        build_runner({'dft': {'code': 'nope'}})


# ---------------------------------------------------------------- splits
def test_split_assignment_is_stable():
    a = _sic(2)
    a.rattle(0.05, seed=1)
    shuffled = a[np.random.default_rng(0).permutation(len(a))]
    assert structure_hash(a) == structure_hash(shuffled)
    fractions = {'train': 0.8, 'val': 0.1, 'test': 0.1}
    assert assign_split(structure_hash(a), fractions) == assign_split(structure_hash(shuffled), fractions)
    b = a.copy()
    b.rattle(0.05, seed=2)
    assert structure_hash(a) != structure_hash(b)


# ---------------------------------------------------------------- the loop
def test_loop_without_nequip_or_dft_code(tmp_path):
    pytest.importorskip('torch')          # the sampler picks its device through torch
    from kvorum.checker import run_check
    from kvorum.reporter import run_report
    from kvorum.sampler import run_sampling, run_strained_sampling
    from kvorum.selector import run_selection

    base = tmp_path / 'al'
    cu = bulk('Cu', 'fcc', a=3.61, cubic=True)
    (tmp_path / 'Cu.xyz').parent.mkdir(exist_ok=True)
    write(tmp_path / 'Cu.xyz', cu)

    # seed dataset (iteration 1), labelled with the stand-in "DFT"
    seed = []
    for i in range(6):
        a = cu * (2, 2, 2)
        a.rattle(0.05, seed=i)
        a.calc = EMT()
        b = a.copy()
        b.calc = SinglePointCalculator(b, energy=a.get_potential_energy(), forces=a.get_forces(),
                                       stress=a.get_stress())
        seed.append(b)
    (base / 'dataset/1').mkdir(parents=True)
    write(base / 'dataset/1/dataset.xyz', seed)

    seeds = [1, 2, 3]
    structures = [{'name': 'Cu', 'path': str(tmp_path / 'Cu.xyz'), 'supercell': [2, 2, 2],
                   'kpts': [1, 1, 1], 'strained': True,
                   'dft_params': {'calculator_kwargs': {}, 'note': 'passes through untouched'}}]
    convergence = {'energy_std': 1e-9, 'forces_std': 1e-9, 'stress_std': 1e-9}   # everything is uncertain

    def committee(model_path, seed, device):
        return LennardJones(sigma=2.30, epsilon=0.40 + 0.01 * seed, rc=5.0, smooth=True)

    assert run_sampling(base, 1, seeds, [(300, 0)], convergence, structures=structures,
                        equilibration_steps=5, production_steps=30, sample_interval=5,
                        calculator_factory=committee)
    assert run_strained_sampling(base, 1, seeds, [300], convergence, structures=structures,
                                 equilibration_steps=3, samples_per_strain=1, sample_interval=2,
                                 strain_magnitudes=[-0.01, 0.01], include_random_strains=False,
                                 include_tensile_strains=False, calculator_factory=committee)
    assert run_selection(base, 1, n_candidates=6, relaxed_structure_path=str(tmp_path / 'Cu.xyz'),
                         max_volume_deviation=0.5, min_nearest_neighbor=1.0, forces_metric='max',
                         stress_metric='max',
                         source_quota={'npt_min_fraction': 0.5, 'strained_min_fraction': 0.25})
    selected = json.loads((base / 'npt_active_learning/1/selected_ids.json').read_text())
    assert len(selected) == 6
    assert {s['source'] for s in selected} == {'npt', 'strained'}
    assert all(s['dft_params']['note'] == 'passes through untouched' for s in selected)

    run_report(base, 1, convergence)

    runner = ASECalculatorRunner('ase.calculators.emt.EMT', parallel_runs=2)
    assert run_dft_calculations(base, 1, runner, dft_subdir='dft', poll_interval=1, timeout=120)
    assert len(list((base / 'dft/1').glob('*.extxyz'))) == 6

    fractions = {'train': 0.7, 'val': 0.15, 'test': 0.15}
    assert run_merge(base, 1, dft_subdir='dft', dft_pattern=runner.get_output_pattern(),
                     split_fractions=fractions)
    merged = read(base / 'dataset/2/dataset.xyz', ':')
    assert len(merged) == len(seed) + 6
    assert all(a.calc is not None and 'forces' in a.calc.results for a in merged)
    n_split = sum(len(read(base / f'dataset/2/{k}.xyz', ':')) for k in fractions
                  if (base / f'dataset/2/{k}.xyz').stat().st_size > 0)
    assert n_split == len(merged)

    assert run_check(base, 1, convergence) is False        # thresholds are impossible on purpose
