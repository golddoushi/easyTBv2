"""2D Fermi contours with ACA magnetic moments and dimensionless L.S coloring."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import json
from pathlib import Path
import multiprocessing as mp
import sys
from functools import partial
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from calculator.Fermi_surf import NPHE_tensor, extractPeriodicContours
from threadpoolctl import threadpool_limits
from calculator.Path import EnergyOnPath, SpinExpectationOnPath, OrbitalExpectationOnPath, SpinOrbitalExpectationOnPath
from modelSetting import setModel, setToymodel

def _init_fork_evaluator(compute):
    global _fork_evaluator
    _fork_evaluator = compute


def _evaluate_in_child(chunk):
    return _fork_evaluator(chunk)


def _evaluate_chunk(chunk, *, model, cls, spin, orbital, soc, atom_weights):
    calc=cls(model=model,kpath=chunk,syncModelVerbose=False)
    result={'energy':calc.energies}
    for enabled,key,attr in [(spin,'spin','spin_eig'),(orbital,'orbital','orbital_eig'),(soc,'soc','spinOrbital_eig')]:
        if enabled:
            result[key]=np.diagonal(getattr(calc,attr),axis1=-2,axis2=-1).real
    if atom_weights:
        u=calc.vectors
        metric_u=calc.O_K_AO @ u if model.overlap else u
        weights=np.zeros((len(chunk),len(model.atomicOrbInfoList),u.shape[-1]))
        for atom,info in enumerate(model.atomicOrbInfoList):
            indices=[orb for shell in info['orbital index'] for orb in shell]
            weights[:,atom,:]=np.sum(u[:,indices,:].conj()*metric_u[:,indices,:],axis=1).real
        result['atom_weights']=weights
    return result


def evaluate(model, points, workers, spin=False, orbital=False, soc=False, atom_weights=False):
    cls = (SpinOrbitalExpectationOnPath if soc or (spin and orbital) else
           SpinExpectationOnPath if spin else OrbitalExpectationOnPath if orbital else EnergyOnPath)
    chunks = [x for x in np.array_split(points,min(workers,len(points))) if len(x)]
    compute = partial(_evaluate_chunk, model=model, cls=cls, spin=spin, orbital=orbital,
                      soc=soc, atom_weights=atom_weights)
    with threadpool_limits(limits=1):
        if len(chunks) == 1:
            results = [compute(chunks[0])]
        elif sys.platform.startswith('linux'):
            # Fork inherits the model. Only point chunks and results cross the queue.
            with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp.get_context('fork'),
                                     initializer=_init_fork_evaluator, initargs=(compute,)) as pool:
                results = list(pool.map(_evaluate_in_child, chunks))
        else:
            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                results = list(pool.map(compute, chunks))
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
    if options.atom_weights:
        columns += [f'atom_{i}_weight' for i in range(len(model.atomicOrbInfoList))]
    rows=[]
    if loops:
        values=evaluate(model,np.concatenate(loops),options.workers,options.spin,options.orbital,options.soc,options.atom_weights)
        offset=0
        for i,(loop,band) in enumerate(zip(loops,bands)):
            sl=slice(offset,offset+len(loop)); offset+=len(loop)
            energy=values['energy'][sl,band]
            # reciLattice columns are reciprocal vectors, as in legacy export.
            cart=loop@model.reciLattice.T
            row=np.column_stack([np.full(len(loop),i),np.full(len(loop),band),loop,cart,energy,energy-ef])
            for key in ('spin','orbital','soc','atom_weights'):
                if key in values:
                    val=values[key][sl,...,band]
                    row=np.column_stack([row,val])
            rows.append(row)
    data=np.concatenate(rows) if rows else np.empty((0,len(columns)))
    np.savetxt(output/'fermi_loops.csv',data,delimiter=',',header=','.join(columns),comments='')
    np.savez_compressed(output/'fermi_loops.npz',data=data,columns=np.array(columns),fermi_eV=ef,energies=energies,reciprocal_lattice=model.reciLattice,atom_labels=np.array([str(info.get('label',i)) for i,info in enumerate(model.atomicOrbInfoList)]))
    summary=dict(parameters=vars(options),fermi_eV=ef,loops=len(loops),points=len(data),
        max_energy_error_eV=float(np.max(abs(data[:,9]))) if len(data) else None,
        convention='Primitive reciprocal parallelogram; boundary-crossing loops are separate segments; ACA moments; zero-based bands. Degenerate-state colors may depend on eigenbasis.')
    if options.nphe:
        nz = options.grid[2] if len(options.grid) == 3 else 1
        volume = np.empty((nx, ny, nz, energies.shape[-1]))
        volume[:, :, 0] = energies
        for iz in range(1, nz):
            points[:, 2] = options.kz + iz / nz
            volume[:, :, iz] = evaluate(model, points, options.workers)['energy'].reshape(energies.shape)
        tensor = NPHE_tensor(model, volume, ef, selected, options)
        rows = [[angle, ef, *tensor[:, d]] for d, angle in enumerate((0, 90))]
        suffix = '' if options.iatoms is None else '_atoms_'+'_'.join(map(str,sorted(set(options.iatoms))))
        np.savetxt(output/f'nphe_tau2{suffix}.csv', rows, delimiter=',', comments='',
                   header='angle_deg,mu_eV,lg_II_x_per_T,lg_II_y_per_T')
        summary['nphe_method'] = ('uniform-drive Fermi-surface integral weighted by selected atom probabilities'
                                  if options.iatoms is not None else 'uniform-drive Fermi-surface integral')
        summary['nphe_convention'] = 'j_a = E_x^2 sum_d K_ad B_d; normalized mesh average (single slice for Nz=1), BPVE native units'
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plot(data,columns,output,options.component,options.iatoms,model.reciLattice,options.arrows,options.arrow_step,options.arrow_scale)
    print(json.dumps(summary,indent=2))
    return data,columns


def selected_atom_weights(data, columns, iatoms):
    if iatoms is None: return np.ones(len(data))
    names=[f'atom_{i}_weight' for i in sorted(set(iatoms))]
    if any(i<0 for i in iatoms) or any(name not in columns for name in names):
        raise ValueError('Selected atom weights unavailable. Compute with --atom-weights first; atom indices are zero-based.')
    return data[:,[columns.index(name) for name in names]].sum(axis=1)


def first_bz_polygon(basis):
    """Wigner-Seitz polygon of the displayed 2D reciprocal lattice."""
    from scipy.spatial import Voronoi
    a,b=np.array(basis,dtype=float)
    if abs(np.linalg.det([a,b]))<1e-12:
        raise ValueError('Reciprocal plane must have a nonsingular xy projection')
    # Reduce skew primitive vectors before constructing nearby lattice points.
    for _ in range(100):
        if np.dot(b,b)<np.dot(a,a): a,b=b,a
        n=int(np.rint(np.dot(a,b)/np.dot(a,a)))
        if n==0: break
        b=b-n*a
    sites=np.array([i*a+j*b for i in range(-3,4) for j in range(-3,4)])
    vor=Voronoi(sites)
    region=vor.regions[vor.point_region[24]]
    if -1 in region: raise ValueError('Could not construct bounded first BZ')
    polygon=vor.vertices[region]
    return np.vstack([polygon,polygon[0]])


def plot(data,columns,output,component,iatoms=None,reciprocal_lattice=None,arrows=False,arrow_step=8,arrow_scale=1.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    basis=np.asarray(reciprocal_lattice)[:2,:2].T
    polygon=first_bz_polygon(basis)
    if len(data):
        copies=[]
        for index,(i,j) in enumerate(((-1,-1),(-1,0),(0,-1),(0,0))):
            copy=data.copy()
            copy[:,0]+=index*(np.max(data[:,0])+1)
            copy[:,2:4]+=[i,j]
            copy[:,5:7]+=np.array([i,j])@basis
            copies.append(copy)
        data=np.concatenate(copies)
    weights=selected_atom_weights(data,columns,iatoms)
    components='xyz' if component=='all' else component
    fields=[name for name in ([f'muS{c}_muB' for c in components]
                             +[f'muL{c}_muB' for c in components]
                             +['ACA_LdotS_hbar2']) if name in columns]
    # Shared scale within each vector makes component magnitudes comparable.
    limits={}
    for prefix in ('muS','muL'):
        names=[name for name in fields if name.startswith(prefix)]
        if names and len(data):
            limit=max(float(np.max(abs(data[:,[columns.index(name) for name in names]]))),1e-12)
            limits.update({name:limit for name in names})
    fields=fields or [None]
    ncols=min(3,len(fields)); nrows=(len(fields)+ncols-1)//ncols
    fig,axes=plt.subplots(nrows,ncols,figsize=(5*ncols,4.5*nrows),squeeze=False,constrained_layout=True)
    for ax in list(axes.flat)[len(fields):]: ax.set_visible(False)
    for ax,field in zip(axes.flat,fields):
        if len(data):
            segments=[]; colors=[]; alphas=[]
            for index in np.unique(data[:,0]):
                mask=data[:,0]==index
                row=data[mask]
                weight=weights[mask]
                alphas.extend(np.clip((weight[:-1]+weight[1:])/2,0,1))
                segments.extend(np.stack([row[:-1,5:7],row[1:,5:7]],axis=1))
                if field:
                    value=row[:,columns.index(field)]
                    colors.extend((value[:-1]+value[1:])/2)
            collection=LineCollection(segments,cmap='coolwarm',linewidth=1.8)
            if field:
                limit=limits.get(field,max(np.max(abs(np.asarray(colors))),1e-12))
                collection.set_array(np.asarray(colors)); collection.set_clim(-limit,limit)
                fig.colorbar(collection,ax=ax,label=field)
            else: 
                collection.set_color('black')
            collection.set_alpha(np.asarray(alphas))
            ax.add_collection(collection); ax.autoscale()
        else: 
            ax.text(.5,.5,'No Fermi contours on this mesh',ha='center',transform=ax.transAxes)
        if arrows and field and field.startswith(('muS','muL')) and len(data):
            prefix=field[:3]
            color_component=field[3]
            # Cyclic component order: z -> (x,y), x -> (y,z), y -> (z,x).
            pair={'x':('y','z'),'y':('z','x'),'z':('x','y')}[color_component]
            names=[f'{prefix}{c}_muB' for c in pair]
            if not all(name in columns for name in names):
                raise ValueError('Arrow components are absent from the saved data')
            chosen=np.concatenate([np.flatnonzero(data[:,0]==index)[::arrow_step]
                                   for index in np.unique(data[:,0])])
            vectors=data[chosen][:,[columns.index(name) for name in names]]
            magnitude=np.linalg.norm(data[:,[columns.index(name) for name in names]],axis=1).max()
            if magnitude>1e-12:
                length=.09*min(np.linalg.norm(basis,axis=1))*arrow_scale
                rgba=np.zeros((len(chosen),4)); rgba[:,:3]=.12
                rgba[:,3]=np.clip(weights[chosen],0,1)
                q=ax.quiver(data[chosen,5],data[chosen,6],vectors[:,0],vectors[:,1],
                            color=rgba,angles='xy',scale_units='xy',scale=magnitude/length,
                            pivot='mid',width=.004,zorder=4)
                ax.quiverkey(q,.77,1.04,magnitude,f'{magnitude:.3g} mu_B',coordinates='axes')
            ax.text(.02,.02,f'Arrows: ({pair[0]}, {pair[1]}) components',
                    transform=ax.transAxes,fontsize=8)
        ax.plot(polygon[:,0],polygon[:,1],'k--',lw=1,label='First BZ')
        ax.plot(0,0,'k+',ms=6)
        ax.annotate(r'$\Gamma$',(0,0),xytext=(5,5),textcoords='offset points')
        extent=np.array([[i,j] for i in (-1,1) for j in (-1,1)])@basis
        lim=np.max(abs(np.vstack([extent,polygon])),axis=0)*1.04
        ax.set_xlim(-lim[0],lim[0]); ax.set_ylim(-lim[1],lim[1])
        ax.set(title=field or 'Fermi contours',xlabel='kx (1/Angstrom)',ylabel='ky (1/Angstrom)',aspect='equal')
    suffix='' if iatoms is None else '_atoms_'+'_'.join(map(str,sorted(set(iatoms))))
    if iatoms is not None: fig.suptitle('Opacity = selected atom weight (clipped to [0,1]); atoms '+str(sorted(set(iatoms))))
    fig.savefig(output/f'fermi_loops{suffix}.png',dpi=180)
    plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="configured", 
                   choices=["configured","rashba-prb108","radial-prb108","2D-random-spin-ife","2D-rashba-ife","BN_afm_soc","BN_fm_soc","BN_fm_rashiba"],
                   help="Chose one of the model. configure is the model defined in modelSetting.py, others are the typical toy-models.")
    p.add_argument('--subdir',default='fermi_loops',help='the sub-directory to store the data')
    for flag in ('spin','orbital','soc'): 
        p.add_argument('--'+flag,action='store_true')
    p.add_argument('--atom-weights',action='store_true',help='Compute and save weights of every atom (default: off)')
    p.add_argument('--iatoms',type=int,nargs='+',help='Weight the loop plot and uniform-drive NPHE integrand by the summed band probability on these zero-based atoms')
    p.add_argument('--plot-only',action='store_true',help='Read saved loop data; do not compute eigenstates')
    p.add_argument('--data-dir',help='Saved output directory for plot-only; avoids loading modelSetting')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--grid',type=int,nargs='+',default=[96,96],help='Nx Ny [Nz]; Nz > 1 integrates a periodic 3D surface for --nphe')
    p.add_argument('--mu',type=float,default=0.,help='Energy offset from model.fermi, eV')
    p.add_argument('--kz',type=float,default=0.,help='Fixed reduced k3 coordinate')
    p.add_argument('--bands',type=int,nargs='+',help='Optional zero-based band indices')
    p.add_argument('--arrows',action='store_true',help='Overlay the other two vector components as arrows')
    p.add_argument('--arrow-step',type=int,default=8,help='Draw every Nth point of each contour (default: 8)')
    p.add_argument('--arrow-scale',type=float,default=1.,help='Positive multiplier for arrow lengths')
    p.add_argument('--component',choices=['all','x','y','z'],default='all',help='Plot all vector components (default), or select one; all components are saved')

    p.add_argument('--nphe', action='store_true', help='Integrate the tau-squared population NPHE over the selected bands')
    p.add_argument('--nphe-moment', choices=['spin','orbital','total'], default='total', help='Field coupling (orbital uses ACA)')
    p.add_argument('--g', type=float, default=2., help='Spin g factor for NPHE')
    p.add_argument('--eta', type=float, default=.06582, help='Population linewidth hbar/tau in eV')
    p.add_argument('--dk', type=float, default=.0001, help='Cartesian x derivative step in inverse angstroms')
    p.add_argument('--kbt', type=float, default=0., help='NPHE thermal energy in eV; zero uses a single contour level')
    p.add_argument('--energy-nodes', type=int, default=12, help='Quadrature order per thermal energy interval')
    options=p.parse_args(argv)
    if options.nphe and (options.plot_only or not np.all(np.isfinite([options.eta,options.dk,options.kbt,options.g]))
                         or min(options.dk,options.eta)<=0 or options.kbt<0 or options.energy_nodes<2):
        p.error('--nphe needs a calculation, positive eta and dk, nonnegative kbt and at least two energy nodes')
    if len(options.grid) not in (2,3) or min(options.grid[:2])<3 or (len(options.grid)==3 and (options.grid[2]<1 or (options.grid[2]>1 and not options.nphe))): 
        p.error('Use --grid Nx Ny [Nz], with Nx,Ny>=3 and Nz>=1; Nz>1 requires --nphe')
    
    if options.data_dir and not options.plot_only: p.error('--data-dir is for --plot-only')
    if options.plot_only:
        if options.data_dir:
            output=Path(options.data_dir)
        else:
            model, main_dir = setModel() if options.model=="configured" else setToymodel(options.model)
            output=Path(main_dir)/options.subdir
        with np.load(output/'fermi_loops.npz') as stored:
            plot(stored['data'],stored['columns'].tolist(),output,options.component,options.iatoms,stored['reciprocal_lattice'],options.arrows,options.arrow_step,options.arrow_scale)
        return
    if options.iatoms is not None:
        options.atom_weights = True
    model, main_dir = setModel() if options.model=="configured" else setToymodel(options.model)
    if options.iatoms is not None and (min(options.iatoms)<0 or max(options.iatoms)>=len(model.atomicOrbInfoList)): p.error('Atom index out of range')
    run(model,main_dir,options)

if __name__=='__main__': main()
