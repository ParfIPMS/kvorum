"""Quantum ESPRESSO input writer used by :class:`kvorum.dft_runner.QuantumEspressoRunner`."""
import os
import stat

from ase.io.espresso import write_espresso_in


def rlx_multi_inp(
        run_suffix,
        prefixes,
        structures,
        tmp_dirs,
        pseudos,
        qe_params_c,
        ecut,
        kpts, koffset=(0, 0, 0),
        np=4,
        npool=1,
        wkdir='job/str/',
        pseudo_dir='../../../info/pseudos',
        tstress=True,
        tprnfor=True,
        **qe_params_v):
    """Write one pw.x input per structure and a ``run{run_suffix}.sh`` that runs them in turn."""
    if not os.path.exists(wkdir):
        os.makedirs(wkdir)

    shell_inc = '#! /bin/bash\n\n'

    # An explicit ecutrho in the &SYSTEM parameters wins; dual 4 is only the default.
    # (Keyword arguments override input_data in ASE's writer, so it must be resolved here.)
    ecutrho = qe_params_c.get('system', {}).get('ecutrho', ecut * 4)

    for prefix, structure, tmp_dir in zip(prefixes, structures, tmp_dirs):
        qe_params_c['control']['outdir'] = tmp_dir
        with open('{}{}.rlx.in'.format(wkdir, prefix), 'w+') as f:
            write_espresso_in(f,
                              structure,
                              input_data=qe_params_c,
                              pseudopotentials=pseudos,
                              kpts=kpts,
                              koffset=koffset,
                              prefix=prefix + '_rlx',
                              ecutwfc=ecut,
                              ecutrho=ecutrho,
                              tstress=tstress,
                              tprnfor=tprnfor,
                              pseudo_dir=pseudo_dir,
                              **qe_params_v
                              )

        shell_inc += f'mpirun -np {np} pw.x -nk {npool} -i {prefix}.rlx.in |& tee {prefix}.rlx.pwo\n'

    sh_script_path = f'{wkdir}/run{run_suffix}.sh'
    with open(sh_script_path, 'w+') as r:
        r.write(shell_inc)

    st = os.stat(sh_script_path)
    os.chmod(sh_script_path, st.st_mode | stat.S_IEXEC)
