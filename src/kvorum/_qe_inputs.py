#imports
#ASE
import ase.io as aio
from ase.units import Ry,kJ,mol,eV, Ang    #NOTE: by ASE defaults all values read into Atoms are in eV, A
from ase.io.espresso import write_espresso_in
    


#other
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import os
import stat





def rlx_inp(prefix, 
            structure, 
            pseudos, 
            qe_params_c,  
            ecut,  
            kpts, koffset=(0,0,0),
            np=4,
            wkdir='job/str/',
            pseudo_dir='../../../info/pseudos',
            tstress=True, 
            tprnfor=True, 
            **qe_params_v):
        #create directory
    if not os.path.exists(wkdir):
        os.makedirs(wkdir)
    
    #Create inputs
    shell_inc = '#! /bin/bash\n\n'
    
    
    with open('{}{}.rlx.in'.format(wkdir, prefix), 'w+') as f:
        write_espresso_in(f,
                          structure,
                          input_data=qe_params_c,
                          pseudopotentials=pseudos,
                          kpts=kpts,
                          koffset=koffset,
                          prefix=prefix+'_rlx',
                          ecutwfc=ecut,
                          ecutrho=ecut*4,
                          tstress=tstress,
                          tprnfor=tprnfor,
                          pseudo_dir=pseudo_dir,
                          **qe_params_v
                          )
        
        shell_inc += 'mpirun -np {} pw.x -i {}.rlx.in |& tee {}.rlx.out\n'.format(np, prefix, prefix)
            
    with open(wkdir+'run.sh', 'w+') as r:
        r.write(shell_inc)
        
    st = os.stat(wkdir+'run.sh')
    os.chmod(wkdir+'run.sh', st.st_mode | stat.S_IEXEC)
    
    
def rlx_multi_inp(
            run_suffix,
            prefixes, 
            structures, 
            tmp_dirs,
            pseudos, 
            qe_params_c,  
            ecut,  
            kpts, koffset=(0,0,0),
            np=4,
            npool=1,
            wkdir='job/str/',
            pseudo_dir='../../../info/pseudos',
            tstress=True, 
            tprnfor=True, 
            **qe_params_v):
        #create directory
    if not os.path.exists(wkdir):
        os.makedirs(wkdir)
    
    #Create inputs
    shell_inc = '#! /bin/bash\n\n'
    
    processor_list = '0-21' if run_suffix == '1' else '22-43'
    shell_inc += 'export I_MPI_PIN=1\n'
    shell_inc += f'export I_MPI_PIN_PROCESSOR_LIST={processor_list}\n\n'
    
    
    for prefix, structure, tmp_dir in zip(prefixes, structures, tmp_dirs):
        qe_params_c['control']['outdir'] = tmp_dir
        with open('{}{}.rlx.in'.format(wkdir, prefix), 'w+') as f:
            write_espresso_in(f,
                            structure,
                            input_data=qe_params_c,
                            pseudopotentials=pseudos,
                            kpts=kpts,
                            koffset=koffset,
                            prefix=prefix+'_rlx',
                            ecutwfc=ecut,
                            ecutrho=ecut*4,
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
    
    
#TODO: finish this and refactor all funcs to use it
#def write_shell_script(calc_mode, calc_type, prefix, np):
#    """
#    Write a simple shell script to do qe calculations with mpi
#    
#    Parameters
#    ----------
#    calc_mode: str, 'single' or 'multi'
#               In 'multi' append lines instead of replace
#               
#    calc_type: str
#               A descriptor string, identifying the type of calculation. 
#               E.g., 
#               'rlx' for relaxation, 
#               'ce' for cluster expansion,
#               'nk' for k-mesh convergence,
#               'ecut' for total energy convergence, etc.
#               
#    prefix:    str
#               General job descriptor (e.g. mos2 for molybdenum disulfide calculations)
#               
#    np:        int
#               number of MPI processes to pass to mpirun
#               
#    Returns
#    -------
#    None
#    """
#    if calc_mode == 'multi':
#        nonlocal script_count
#        script_count


    