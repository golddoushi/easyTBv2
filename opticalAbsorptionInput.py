"""Linear circular absorption and MCD using the spinHallCondInput model setup."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from calculator import CollisionSpecification
from task import BZGridTask, solveOpticalconductivity_LG_DM


def circular_absorption(stored_sigma, height_m, field_v_angstrom):
    """Stored axes are drive,current; outputs use local real-field amplitude."""
    sigma=np.swapaxes(stored_sigma,-1,-2)*height_m
    eps=np.array([[1,1j,0],[1,-1j,0]],complex)/np.sqrt(2)
    g=np.einsum('pi,...ij,pj->...p',eps.conj(),sigma,eps).real
    avg=g.mean(axis=-1)
    delta=g[...,0]-g[...,1]
    contrast=np.full_like(avg,np.nan)
    scale=max(float(np.max(abs(g))),1e-300)
    np.divide(delta,2*avg,out=contrast,where=abs(2*avg)>1e-12*scale)
    power=.5*(field_v_angstrom*1e10)**2*g
    return sigma,g,avg,delta,contrast,power


def run_optical(model,fermi,o):
    if np.any(np.asarray(o.grid)<np.where(np.asarray(model.mp_grid)>1,np.asarray(model.mp_grid)+1,1)):
        raise ValueError('Requested grid is smaller than the BZGridTask minimum for this model')
    out=Path(o.output)
    out.mkdir(parents=True,exist_ok=True)
    omega=np.array(o.omega if o.omega is not None else np.arange(o.emin,o.emax+o.estep*.1,o.estep))
    if not len(omega) or np.any(omega<=0) or not np.all(np.isfinite(omega)):
        raise ValueError('Photon energies must be finite and positive')
    area=np.linalg.norm(np.cross(model.lattice[0],model.lattice[1]))
    height=abs(np.linalg.det(model.lattice))/area*1e-10
    config=dict(vars(o),fermi_eV=np.asarray(fermi).tolist(),photon_eV=omega.tolist(),
                sheet_height_m=height,lattice_angstrom=model.lattice.tolist())
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    calc=BZGridTask(model,solveOpticalconductivity_LG_DM,
        args={'fermi':np.asarray(fermi),'omega':omega,'eta':o.eta,'kBT':o.kbt,
              'collisionSpecification':CollisionSpecification(mode='crta',constantLinewidth=o.eta),
              'full covariant derivative':True,'finiteTemperatureOccupations':True,
              'skip low':False,'record frequency ids':[],'record fermi ids':[]},
        BZGrid=tuple(o.grid),BZSymm=False,ncores=o.workers,parallelBackend='process',workerThreads=1)
    stored=np.mean([r['sigma'] for r in calc.results],axis=0)
    sheet,g,avg,delta,contrast,power=circular_absorption(stored,height,o.field)
    np.savez_compressed(out/'optical_absorption.npz',omega_eV=omega,fermi_eV=fermi,
        sigma_drive_current_S_per_m=stored,sigma_current_drive_sheet_S=sheet,
        G_circular_S=g,delta_G_S=delta,contrast=contrast,power_W_per_m2=power)
    for i in range(len(fermi)):
        np.savetxt(out/f'absorption_f{i}.txt',
                   np.column_stack(
                       (omega,            g[i],avg[i],delta[i],contrast[i],100*contrast[i],              power[i],       power[i]/height)),
            header='photon_eV Gplus_S Gminus_S Gavg_S deltaG_S   MCD_ratio     MCD_percent Pplus_W_m2 Pminus_W_m2 pplus_W_m3 pminus_W_m3')
    dissipative=(sheet+sheet.conj().swapaxes(-1,-2))/2
    print('Minimum dissipative-sheet eigenvalue (S):',np.linalg.eigvalsh(dissipative).min())
    print('Saved',out,flush=True)
    return omega,delta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='mcalc/MnBi2Te4/optical_absorption')
    p.add_argument('--grid',type=int,nargs=3,default=[81,81,1])
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--omega',type=float,nargs='+',help='explicit photon energies in eV; overrides spectral range')
    p.add_argument('--emin',type=float,default=.5)
    p.add_argument('--emax',type=float,default=2.7)
    p.add_argument('--estep',type=float,default=.01)
    p.add_argument('--eta',type=float,default=.06582)
    p.add_argument('--kbt',type=float,default=.026)
    p.add_argument('--field',type=float,default=.005,help='local E0 in V/angstrom; circular magnitude E0/sqrt(2)')
    p.add_argument('--theta',type=float,default=0.)
    p.add_argument('--phi',type=float,default=0.)
    p.add_argument('--both-poles',action='store_true',help='compute +z and -z instead of theta/phi')
    o=p.parse_args()
    if o.estep<=0 or o.emax<o.emin or o.field<0 or o.workers<1:
        p.error('Require positive estep/workers, emax>=emin and field>=0')
    from spinHallCondInput import run
    if not o.both_poles:run(optical_options=o);return
    data=[]
    for theta,label in [(0.,'plus_z'),(180.,'minus_z')]:
        a=copy.copy(o);a.theta=theta;a.phi=0.;a.output=str(Path(o.output)/label)
        data.append(run(optical_options=a))
    omega,dplus=data[0];_,dminus=data[1]
    for i in range(len(dplus)):
        np.savetxt(Path(o.output)/f'magnetic_MCD_f{i}.txt',
            np.column_stack((omega,dplus[i],dminus[i],(dplus[i]-dminus[i])/2,(dplus[i]+dminus[i])/2)),
            header='photon_eV deltaG_plus_z_S deltaG_minus_z_S magnetic_odd_deltaG_S magnetic_even_deltaG_S')

if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support();main()
