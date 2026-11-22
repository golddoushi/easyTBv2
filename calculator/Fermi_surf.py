"""Constant-relaxation-time population, Fermi surface dominated transport properties."""
from itertools import permutations
import numpy as np
from contourpy import contour_generator
from scipy.constants import physical_constants
from scipy.special import expit

MU_B = physical_constants["Bohr magneton in eV/T"][0]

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


def _surface_triangles(grid, level, reciprocal, kz):
    """Centroids and Cartesian areas of a periodic marching-tetrahedra surface.

    Each cube uses the six tetrahedra sharing its 000--111 diagonal.
    Interpolate across periodic faces in unwrapped reduced coordinates.
    """
    shape = np.array(grid.shape)
    if level < grid.min() or level > grid.max():
        return
    padded = np.pad(grid, ((0, 1),)*3, mode="wrap")
    eye = np.eye(3, dtype=int)
    for order in permutations(range(3)):
        offsets = np.array([[0,0,0], eye[order[0]], eye[order[0]]+eye[order[1]], [1,1,1]])
        samples = [padded[tuple(slice(i, i+n) for i,n in zip(offset,shape))] for offset in offsets]
        case = sum((sample < level).astype(np.uint8) << j for j,sample in enumerate(samples))
        for code in range(1,15):
            cells = np.argwhere(case == code)
            if not len(cells):
                continue
            inside = [j for j in range(4) if code & (1 << j)]
            outside = [j for j in range(4) if j not in inside]
            if len(inside)>len(outside):
                inside, outside = outside, inside
            # For a quadrilateral order the four intersections around its perimeter.
            edges = ([(inside[0],j) for j in outside] if len(inside)==1 else
                     [(inside[0],outside[0]), (inside[0],outside[1]),
                      (inside[1],outside[1]), (inside[1],outside[0])])
            vertices = []
            for a,b in edges:
                ea,eb = samples[a][tuple(cells.T)], samples[b][tuple(cells.T)]
                t = ((level-ea)/(eb-ea))[:,None]
                vertices.append((cells+offsets[a]+t*(offsets[b]-offsets[a]))/shape)
            for j in range(1,len(vertices)-1):
                a,b,c = vertices[0], vertices[j], vertices[j+1]
                area = np.linalg.norm(np.cross((b-a)@reciprocal.T,(c-a)@reciprocal.T),axis=1)/2
                valid = area>0
                if np.any(valid):
                    yield (a[valid]+b[valid]+c[valid])/3 + [0.,0.,kz], area[valid]


def NPHE_tensor(model, energies, ef, bands, options, trace=extractPeriodicContours):
    """Return K[a,d] for j_a = E_x^2 sum_d K[a,d] B_d, in BPVE native units.

    Write u_a = d_a energy and Z_d = d energy/d B_d. Integrating the
    Boltzmann population twice by parts on the periodic BZ, then taking
    the field derivative, gives the contour integrand
    (Z_d d_x^2 u_a - u_a d_x^2 Z_d)/|grad energy|.
    energies is [Nx,Ny,Nz,band] sampled at (i/Nx,j/Ny,kz+l/Nz).
    Legacy [Nx,Ny,band] and Nz=1 use normalized planar contour quadrature.
    The returned tensor retains Cartesian x/y current and field components.
    At finite kBT convolve the energy-resolved loops with -f'(energy).
    An atom selection weights the uniform-drive integrand by the summed band
    probability on those atoms at each surface quadrature point.
    """
    if model.overlap or (options.nphe_moment != "orbital" and model.ispin != 2):
        raise ValueError("Loop NPHE requires an orthonormal basis and spin coupling requires paired spins")
    reciprocal = np.asarray(model.reciLattice)
    basis = reciprocal[:, :2]
    energies = np.asarray(energies)
    if energies.ndim == 3:
        energies = energies[:,:,None,:]
    if energies.ndim != 4 or min(energies.shape[:3]) < 1:
        raise ValueError("Expected energies[Nx,Ny,Nz,band] or energies[Nx,Ny,band]")
    magnetic = np.zeros((2,model.norbs,model.norbs), dtype=complex)
    if options.nphe_moment in ("spin", "total"):
        magnetic += options.g * model.spin[:2]/2
    if options.nphe_moment in ("orbital", "total"):
        magnetic += model.orbital[:2]
    magnetic *= MU_B
    atoms = getattr(options, "iatoms", None)
    orbitals = None
    if atoms is not None:
        atoms = sorted(set(atoms))
        if not atoms or atoms[0] < 0 or atoms[-1] >= len(model.atomicOrbInfoList):
            raise ValueError("Invalid zero-based NPHE atom selection")
        if len(atoms) < len(model.atomicOrbInfoList):
            orbitals = [orb for atom in atoms for shell in model.atomicOrbInfoList[atom]["orbital index"]
                        for orb in shell]
    planar = energies.shape[2] == 1
    normal = np.cross(basis[:,0],basis[:,1])
    area = np.linalg.norm(normal)
    normal /= area
    if planar and np.linalg.norm(normal[:2]) > 1e-10:
        raise ValueError("Single-slice integration by parts requires both in-plane current axes to lie in the sampled plane")
    normalization = area if planar else abs(np.linalg.det(reciprocal))
    iRvec=np.asarray(model.iRvec)
    bonds = iRvec @ model.lattice
    h = options.dk
    step = np.linalg.solve(reciprocal, [h, 0., 0.])

    def vertices(q, band):
        phase = np.exp(2j*np.pi*q @ iRvec.T)
        ham = np.einsum("kr,rij->kij", phase, model.ham_R, optimize=True)
        eig, vec = np.linalg.eigh(ham)
        if np.any(np.diff(eig,axis=1)[:, max(0,band-1):band+1] < 1e-8):
            raise ValueError("Degenerate band on NPHE contour or derivative stencil")
        u = vec[:,:,band]
        velocity = []
        for axis in range(3):
            dh = np.einsum("kr,rij->kij",phase*(1j*bonds[:,axis]),model.ham_R,optimize=True)
            velocity.append(np.einsum("ki,kij,kj->k",u.conj(),dh,u).real)
        z = np.einsum("ki,dij,kj->kd",u.conj(),magnetic,u,optimize=True).real
        return np.stack(velocity,axis=1), z, u

    def quadrature(level, band):
        if not planar:
            yield from _surface_triangles(energies[...,band],level,reciprocal,options.kz)
            return
        for line in trace(energies[:,:,0,band],level):
            length = np.linalg.norm(np.diff(line,axis=0) @ basis.T,axis=1)
            mid = (line[:-1]+line[1:])/2
            yield np.column_stack((mid,np.full(len(mid),options.kz))), length

    def integrate(level, band):
        result = np.zeros((2,2))
        for points, measure in quadrature(level,band):
            batch = max(1,min(1024,2000000//(model.norbs**2+len(bonds))))
            for start in range(0,len(points),batch):
                q=points[start:start+batch]
                v,z,u=vertices(q,band)
                vp,zp,_=vertices(q+step,band)
                vm,zm,_=vertices(q-step,band)
                speed=np.linalg.norm(v[:,:2] if planar else v,axis=1)
                if np.any(speed<1e-10):
                    raise ValueError("Singular contour at a stationary point; shift mu or use finite kBT")
                weight=measure[start:start+batch]/speed
                if orbitals is not None:
                    weight *= np.sum(np.abs(u[:, orbitals])**2, axis=1)
                result += np.einsum("k,ka,kd->ad",weight,(vp+vm-2*v)[:,:2],z)
                result -= np.einsum("k,ka,kd->ad",weight,v[:,:2],zp+zm-2*z)
        return result/(normalization*h*h*options.eta**2)

    total=np.zeros((2,2))
    for band in bands:
        if options.kbt==0:
            total+=integrate(ef,band)
            continue
        # Split scales at the band edges and at mu. A sine substitution
        # clusters nodes near either endpoint for band-edge singularities.
        t=options.kbt
        lo=max(ef-24*t,energies[...,band].min())
        hi=min(ef+24*t,energies[...,band].max())
        if lo>=hi: continue
        cuts=np.unique(np.clip([lo,ef-6*t,ef,ef+6*t,hi,energies[0,0,0,band]],lo,hi))
        nodes,weights=np.polynomial.legendre.leggauss(options.energy_nodes)
        theta=nodes*np.pi/2
        for left,right in zip(cuts[:-1],cuts[1:]):
            width=(right-left)/2
            for level,w in zip(left+width*(1+np.sin(theta)),width*np.pi/2*np.cos(theta)*weights):
                total+=w*expit((ef-level)/t)*expit((level-ef)/t)/t*integrate(level,band)
    return total
