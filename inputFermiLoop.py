"""2D Fermi contours with ACA magnetic moments and dimensionless L.S coloring."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from contourpy import contour_generator
from threadpoolctl import threadpool_limits
from calculator.Path import EnergyOnPath, SpinExpectationOnPath, OrbitalExpectationOnPath, SpinOrbitalExpectationOnPath

def extractPeriodicContours(energy2D:np.ndarray, level:float):
    '''
    Extract ordered constant-energy polylines on a periodic 2D reduced-k
    grid using marching squares.

    The input grid contains points i/N rather than the duplicated periodic
    endpoint. The first row and column are appended at reduced coordinate
    one before contouring, so contours reach the Brillouin-zone boundary
    without an artificial gap.
    '''
    assert energy2D.ndim == 2
    nk1, nk2 = energy2D.shape

    energyPeriodic = np.empty((nk1+1,nk2+1),dtype=energy2D.dtype)
    energyPeriodic[:-1,:-1] = energy2D
    energyPeriodic[-1,:-1] = energy2D[0,:]
    energyPeriodic[:-1,-1] = energy2D[:,0]
    energyPeriodic[-1,-1] = energy2D[0,0]

    k1Reduced = np.arange(nk1+1,dtype=float)/nk1
    k2Reduced = np.arange(nk2+1,dtype=float)/nk2
    generator = contour_generator(
        x=k1Reduced,
        y=k2Reduced,
        z=energyPeriodic.T,
        line_type="Separate",
    )

    contours = []
    for contour in generator.lines(level):
        if len(contour) < 2:
            continue
        keep = np.r_[True,np.any(np.abs(np.diff(contour,axis=0))>1e-14,axis=1)]
        contour = contour[keep]
        if len(contour) >= 2:
            contours.append(contour)
    return contours


def evaluate(model, points, workers, spin=False, orbital=False, soc=False):
    cls = (SpinOrbitalExpectationOnPath if soc or (spin and orbital) else
           SpinExpectationOnPath if spin else OrbitalExpectationOnPath if orbital else EnergyOnPath)
    chunks = [x for x in np.array_split(points,min(workers,len(points))) if len(x)]
    def compute(chunk):
        calc=cls(model=model,kpath=chunk,syncModelVerbose=False)
        result={'energy':calc.energies}
        for enabled,key,attr in [(spin,'spin','spin_eig'),(orbital,'orbital','orbital_eig'),(soc,'soc','spinOrbital_eig')]:
            if enabled:
                result[key]=np.diagonal(getattr(calc,attr),axis1=-2,axis2=-1).real
        return result
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(compute,chunks))
    return {key:np.concatenate([r[key] for r in results]) for key in results[0]}


def run(model, main_dir, options):
    output=Path(main_dir)/options.subdir
    output.mkdir(parents=True,exist_ok=True)
    nx,ny=options.grid[:2]
    mesh=np.stack(np.meshgrid(np.arange(nx)/nx,np.arange(ny)/ny,indexing='ij'),axis=-1).reshape(-1,2)
    points=np.column_stack([mesh,np.full(len(mesh),options.kz)])
    energies=evaluate(model,points,options.workers)['energy'].reshape(nx,ny,-1)
    ef=float(model.fermi+options.mu)
    loops, bands=[], []
    selected=range(energies.shape[-1]) if options.bands is None else options.bands
    for band in selected:
        if not 0<=band<energies.shape[-1]: raise ValueError('Band index out of range (indices are zero-based)')
        for curve in extractPeriodicContours(energies[:,:,band],ef):
            loops.append(np.column_stack([curve,np.full(len(curve),options.kz)]))
            bands.append(band)
    columns=['loop','band','k1','k2','k3','kx_Ainv','ky_Ainv','kz_Ainv','energy_eV','energy_error_eV']
    if options.spin: 
        columns += ['muSx_muB','muSy_muB','muSz_muB']
    if options.orbital: 
        columns += ['muLx_muB','muLy_muB','muLz_muB']
    if options.soc: 
        columns += ['ACA_LdotS_hbar2']
    rows=[]
    if loops:
        values=evaluate(model,np.concatenate(loops),options.workers,options.spin,options.orbital,options.soc)
        offset=0
        for i,(loop,band) in enumerate(zip(loops,bands)):
            sl=slice(offset,offset+len(loop)); offset+=len(loop)
            energy=values['energy'][sl,band]
            # reciLattice columns are reciprocal vectors, as in legacy export.
            cart=loop@model.reciLattice.T
            row=np.column_stack([np.full(len(loop),i),np.full(len(loop),band),loop,cart,energy,energy-ef])
            for key in ('spin','orbital','soc'):
                if key in values:
                    val=values[key][sl,...,band]
                    row=np.column_stack([row,val])
            rows.append(row)
    data=np.concatenate(rows) if rows else np.empty((0,len(columns)))
    np.savetxt(output/'fermi_loops.csv',data,delimiter=',',header=','.join(columns),comments='')
    np.savez_compressed(output/'fermi_loops.npz',data=data,columns=np.array(columns),fermi_eV=ef,energies=energies)
    summary=dict(parameters=vars(options),fermi_eV=ef,loops=len(loops),points=len(data),
        max_energy_error_eV=float(np.max(abs(data[:,9]))) if len(data) else None,
        convention='Primitive reciprocal parallelogram; boundary-crossing loops are separate segments; ACA moments; zero-based bands. Degenerate-state colors may depend on eigenbasis.')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plot(data,columns,output,options.component)
    print(json.dumps(summary,indent=2))
    return data,columns


def plot(data,columns,output,component):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fields=[name for name in (f'muS{component}_muB',f'muL{component}_muB','ACA_LdotS_hbar2') if name in columns]
    fields=fields or [None]
    fig,axes=plt.subplots(1,len(fields),figsize=(5*len(fields),5),squeeze=False,constrained_layout=True)
    for ax,field in zip(axes.flat,fields):
        if len(data):
            segments=[]; colors=[]
            for index in np.unique(data[:,0]):
                row=data[data[:,0]==index]
                segments.extend(np.stack([row[:-1,5:7],row[1:,5:7]],axis=1))
                if field:
                    value=row[:,columns.index(field)]
                    colors.extend((value[:-1]+value[1:])/2)
            collection=LineCollection(segments,cmap='coolwarm',linewidth=1.8)
            if field:
                limit=max(np.max(abs(np.asarray(colors))),1e-12)
                collection.set_array(np.asarray(colors)); collection.set_clim(-limit,limit)
                fig.colorbar(collection,ax=ax,label=field)
            else: 
                collection.set_color('black')
            ax.add_collection(collection); ax.autoscale()
        else: 
            ax.text(.5,.5,'No Fermi contours on this mesh',ha='center',transform=ax.transAxes)
        ax.set(title=field or 'Fermi contours',xlabel='kx (1/Angstrom)',ylabel='ky (1/Angstrom)',aspect='equal')
    fig.savefig(output/'fermi_loops.png',dpi=180)
    plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subdir',default='fermi_loops')
    for flag in ('spin','orbital','soc'): 
        p.add_argument('--'+flag,action='store_true')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--grid',type=int,nargs='+',default=[96,96],help='Nx Ny, optionally followed by 1')
    p.add_argument('--mu',type=float,default=0.,help='Energy offset from model.fermi, eV')
    p.add_argument('--kz',type=float,default=0.,help='Fixed reduced k3 coordinate')
    p.add_argument('--bands',type=int,nargs='+',help='Optional zero-based band indices')
    p.add_argument('--component',choices=['x','y','z'],default='z',help='Vector component to color; all components are saved')
    options=p.parse_args(argv)
    if len(options.grid) not in (2,3) or min(options.grid[:2])<3 or (len(options.grid)==3 and options.grid[2]!=1): 
        p.error('Use --grid Nx Ny [1], with Nx,Ny>=3')
    
    from modelSetting import setModel
    model,main_dir=setModel()
    run(model,main_dir,options)

if __name__=='__main__': main()
