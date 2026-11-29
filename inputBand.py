"""compute bandstructure and / or the Surface band structure using modelSetting setup.
Usage:
1. define the model in modelSetting.py
2. python3 inputBand.py --soc

The k-path is read from the mainDir / KPOINTS
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
import numpy as np
from task import BZLineTask
from task import solveSurfaceSpectraTask, solveBandStructure
from modelSetting import setModel, setToymodel, setWannierModel

def run_bandstructure(model,mainDir,options):
    out=Path(mainDir,options.subdir)
    out.mkdir(parents=True,exist_ok=True)

    spin_proj, orbital_proj, soc_proj = options.spin, options.orbital, options.soc
    if soc_proj: spin_proj, orbital_proj = True, True

    calc=BZLineTask(model, solveBandStructure, KPOINTS=options.kpoints or str(Path(mainDir)/"KPOINTS"), ncores=options.workers,
                   args={"spin proj":spin_proj, "orbital proj":orbital_proj, "degen":1e-2},
                   )
    energies=np.zeros((calc.nkpt,model.norbs),dtype=float)
    if spin_proj: spin_eig=np.zeros((calc.nkpt,3,model.norbs),dtype=float)
    if orbital_proj: orbital_eig = np.zeros((calc.nkpt,3,model.norbs),dtype=float)
    if soc_proj: spinOrbital_eig = np.zeros((calc.nkpt,model.norbs),dtype=float)
    for result in calc.results:
        energies[result['indices']]   =result['energies']
        if spin_proj: spin_eig[result['indices']]   =np.diagonal(result['spin_eig'],axis1=-2,axis2=-1)
        if orbital_proj: orbital_eig[result['indices']]=np.diagonal(result['orbital_eig'],axis1=-2,axis2=-1)
        if soc_proj: spinOrbital_eig[result['indices']]=np.diagonal(result['spinOrbital_eig'],axis1=-2,axis2=-1)
    with open(out / "tbbands.txt","w") as fout:
        fout.write(" ikpt     Energy(eV) ")
        if spin_proj:    fout.write("          muSx/muB      muSy/muB      muSz/muB ")
        if orbital_proj: fout.write("          muLx/muB      muLy/muB      muLz/muB ")
        if soc_proj:     fout.write("         <L.S>/hbar^2 ")
        fout.write("\n")
        for iband in range(model.norbs):
            for ik, energy in enumerate(energies[:,iband]):
                fout.write(f"{ik:5d}{energy:15.6E}")
                if spin_proj: fout.write(f"{spin_eig[ik,0,iband]:15.6E}{spin_eig[ik,1,iband]:15.6E}{spin_eig[ik,2,iband]:15.6E}")
                if orbital_proj: fout.write(f"{orbital_eig[ik,0,iband]:15.6E}{orbital_eig[ik,1,iband]:15.6E}{orbital_eig[ik,2,iband]:15.6E}")
                if soc_proj: fout.write(f"{spinOrbital_eig[ik,iband]:15.6E}")
                fout.write("\n")
            fout.write("\n")
    return calc.kpath, energies

def compare_bands(out,k,energies,reference,emax,channel):
    import csv,json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    delta = reference.kpoints-k if reference.kpoints.shape==k.shape else None
    if delta is None or not np.allclose(delta,np.rint(delta),atol=1e-7,rtol=0):
        raise ValueError('EIGENVAL and KPOINTS must contain the same ordered momenta')
    dft=reference.energies[:,:energies.shape[1],:]
    if channel:
        index = 0 if channel == 'up' else 1
        if reference.nspin != 2:
            raise ValueError('--dft-spin requires a two-channel EIGENVAL')
        dft = dft[:,:,index:index+1]
    if dft.shape!=energies.shape:
        raise ValueError('DFT band or spin dimensions do not cover the model')
    error=(energies-dft)*1000
    fig,axes=plt.subplots(1,energies.shape[2],squeeze=False,sharey=True)
    report={}
    with (out/'comparison.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['k_index','kx','ky','kz','spin','band','dft_eV','wannier_eV','error_meV'])
        for s,ax in enumerate(axes[0]):
            label = 2 if channel=="down" else s+1
            for ik,point in enumerate(k):
                for b,value in enumerate(energies[ik,:,s]):
                    writer.writerow([ik,*point,label,b+1,dft[ik,b,s],value,error[ik,b,s]])
            mask=np.maximum(dft[:,:,s],energies[:,:,s])<=emax
            e=error[:,:,s][mask]
            if not len(e):
                raise ValueError('No ranks in comparison energy window')
            report[label]=dict(count=len(e),rms_meV=float(np.sqrt(np.mean(e**2))),max_abs_meV=float(np.max(abs(e))))
            ax.plot(dft[:,:,s],color='black',lw=1,label=None)
            ax.plot(energies[:,:,s],'--',color='tab:red',lw=1)
            ax.set(title=f'Channel {label}',xlabel='KPOINTS index',ylabel='Energy (eV)')
            ax.legend([ax.lines[0],ax.lines[dft.shape[1]]],['DFT','Wannier'])
            if np.isfinite(emax): ax.set_ylim(top=emax)
    fig.tight_layout()
    fig.savefig(out/'bands.png',dpi=150)
    plt.close(fig)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="configured", 
                    choices=["configured","rashba-prb108", "radial-prb108","2D-random-spin-ife","2D-rashba-ife","BN_afm_soc","BN_fm_soc","BN_fm_rashiba"],
                    help="Chose one of the model. configure is the model defined in modelSetting.py, others are the typical toy-models.")
    p.add_argument('--subdir',default='bandstructure')
    p.add_argument('--spin',action='store_true',help='compute <S> for each state')
    p.add_argument('--orbital',action='store_true',help='compute <L> for each state')
    p.add_argument('--soc',action='store_true',help='compute dimensionless ACA <L.S>/hbar^2 for each state')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seeds', '--seed', nargs='+', type=Path, help='One scalar seed or two collinear seed paths, up then down')
    p.add_argument('--soi',type=Path,help='Include SOC from this file for paired seeds')
    p.add_argument('--kpoints',type=Path,help='Explicit reciprocal VASP KPOINTS')
    p.add_argument('--eigenval',type=Path)
    p.add_argument('--dft-spin',choices=('up','down'),help='DFT column for comparison to a single collinear seed')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--compare-max-ev',type=float,default=np.inf)
    options=p.parse_args()
    if options.seeds and len(options.seeds)>2: p.error('Supply one or two seeds')
    if options.soi and len(options.seeds or [])!=2: p.error('--soi requires two collinear seeds')
    if options.compare and not options.eigenval: p.error('--compare requires --eigenval')
    if options.kpoints and not options.kpoints.read_text().splitlines()[2].lower().startswith('r'):
        p.error('--kpoints requires an explicit reciprocal list')
    if options.seeds:
        model, mainDir = setWannierModel(options.seeds, options.soi)
    else:
        model, mainDir = setModel() if options.model=="configured" else setToymodel(options.model)
    k,energy=run_bandstructure(model,mainDir,options)
    out=Path(mainDir)/options.subdir
    if options.eigenval:
        from fileio import EIGENVAL
        ref=EIGENVAL(options.eigenval)
        np.savez_compressed(out/'dft_bands.npz',k_frac=ref.kpoints,energy_eV=ref.energies)
        if options.compare: compare_bands(out,k,energy[:,:,None],ref,options.compare_max_ev,options.dft_spin)


if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()
