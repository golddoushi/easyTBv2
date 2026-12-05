"""VASP linear EPC in the main workflow's explicitly shared Wannier basis."""
import numpy as np
from collections import OrderedDict
from itertools import product
from fileio import WannelphH5, readPOSCAR
import threading
from .base import EPCModel
from phonon import ForceConstantPhonon


def validate_wannier_frame(system, source):
    """Compare numerical checkpoint frames, not just paths or spectra."""
    checkpoints = getattr(system, '_w90_chks', ())
    channels = getattr(source,"channels",(source,))
    if len(checkpoints) != len(channels) or system.format != 'VASP' or system.overlap:
        raise ValueError('VASP EPC requires an unreordered orthogonal single-frame System_w90')
    for chk,channel in zip(checkpoints,channels):
        _validate_checkpoint(chk,channel)
    _validate_structure(system,source)


def _validate_checkpoint(chk,source):
    u = np.zeros((chk.num_kpts, chk.num_bands, chk.num_wann), complex)
    for ik, matrix in enumerate(chk.v_matrix):
        u[ik, chk.win_min[ik]:chk.win_max[ik]] = np.asarray(matrix).T
    if (u.shape != source.reference.u.shape
            or not np.allclose(u, source.reference.u, atol=1e-9, rtol=0)
            or not np.allclose(chk.kpt_list, source.reference.kpoints_frac, atol=1e-10, rtol=0)):
        raise ValueError('Electronic and EPC equilibrium Wannier gauges differ')

def _validate_structure(system,source):
    if system.norbs != source.epc.shape[-1] or not np.allclose(system.lattice, source.lattice_ang, atol=1e-7, rtol=0):
        raise ValueError('Electronic and EPC orbital counts or lattices differ')
    positions = np.asarray(system.posinfo['pos ions (frac.)'])
    if positions.shape != source.positions_frac.shape:
        raise ValueError('Electronic and EPC atom counts differ')
    difference = positions-source.positions_frac
    if not np.allclose(difference, np.rint(difference), atol=1e-7, rtol=0):
        raise ValueError('Electronic and EPC atom order or origin differs')
    # POSCAR's ordered species must also match, including repeated species groups.
    species = np.repeat(system.posinfo['label list'], system.posinfo['nions'])
    if not np.array_equal(species, source.species):
        raise ValueError('Electronic and EPC species differ')


class VaspWannierEPC(EPCModel):
    """Use the reviewed source-to-RAM loader and interpolation through EPCModel.

    Initialization does not run external jobs. The source includes wannelph,
    PAW bridge, equilibrium chk/eig/hr/wsvec and independent force constants.
    ``source`` may be reused across responses. The electronic System must use
    its exact wsvec-expanded Hamiltonian; System_w90.fromEPCReference builds it.
    """
    def __init__(self, electronic_model, source, *, acoustic_policy='mask',
                 workspaceBytes=256*1024**2, cacheBytes=64*1024**2):
        if type(workspaceBytes) is not int or workspaceBytes <= 0:
            raise ValueError('workspaceBytes must be a positive integer')
        self.source = source
        self.workspaceBytes = workspaceBytes
        if type(cacheBytes) is not int or cacheBytes < 0:
            raise ValueError('cacheBytes must be a nonnegative integer')
        self.cacheBytes = cacheBytes
        self.preferredKBatchSize = 1
        self._cache = OrderedDict(); self._cache_bytes = 0
        self._cache_lock = threading.RLock()
        super().__init__(electronic_model, ForceConstantPhonon(source.phonons,
                                                             acoustic_policy=acoustic_policy))
        self.capabilities = dict(source.capabilities)
        self.provenance = dict(source.provenance)
        self.validate()

    @classmethod
    def from_directory(cls, electronic_model, directory, *, acoustic_policy='mask',
                       workspaceBytes=256*1024**2, cacheBytes=64*1024**2, **source_options):
        from epc import WannierEPCModel
        return cls(electronic_model, WannierEPCModel(directory, **source_options),
                   acoustic_policy=acoustic_policy, workspaceBytes=workspaceBytes, cacheBytes=cacheBytes)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_cache_lock')
        state['_cache'] = OrderedDict(); state['_cache_bytes'] = 0
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache_lock = threading.RLock()

    def _cartesian(self, k, q, budget):
        # Cache only exact fixed-k Fourier contractions. The lock bounds
        # workspace for thread-backed BZ workers; process workers own caches.
        with self._cache_lock:
            limit = min(self.cacheBytes, budget//2)
            while self._cache and self._cache_bytes > limit:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.resident_bytes
            key = tuple(k)
            prepared = self._cache.get(key)
            if prepared is None:
                prepared = self.source.epc.prepare_k(k, budget=budget-self._cache_bytes)
                size = getattr(prepared, 'resident_bytes', 0)
                if size and size <= limit:
                    while self._cache and self._cache_bytes+size > limit:
                        _, old = self._cache.popitem(last=False)
                        self._cache_bytes -= old.resident_bytes
                    self._cache[key] = prepared; self._cache_bytes += size
            elif key in self._cache:
                self._cache.move_to_end(key)
            other = self._cache_bytes-(getattr(prepared, 'resident_bytes', 0) if key in self._cache else 0)
            return prepared.cartesian(k, q, budget=budget-other)

    def validate(self):
        system, source = self.electronic_model, self.source
        validate_wannier_frame(system, source)
        # Exact real-space representation detects modifications off the coarse
        # mesh too. Equal eigenvalues alone cannot establish the EPC gauge.
        terms = {}
        for r, h, weight in zip(source.electrons.re_vectors, source.electrons.h_r_ev,
                                source.electrons.re_weights):
            key = tuple(r)
            terms[key] = terms.get(key, 0)+h*weight
        for r, h in zip(system.iRvec, system.ham_R):
            key = tuple(r)
            terms[key] = terms.get(key, 0)-h
        error = max((float(np.max(np.abs(h))) for h in terms.values()), default=0.)
        if not np.isfinite(error) or error > 1e-12:
            raise ValueError('Electronic Hamiltonian differs from the EPC wsvec reference; use System_w90.fromEPCReference')

    @property
    def has_second_order(self):
        # This linear provider supplies no H''. Unknown is recorded separately
        # in capabilities; it must never be inferred to be a physical zero.
        return False

    def secondDisplacementVertices(self, kpoints, q, displacements):
        raise NotImplementedError('VASP general displacement Hessian is unknown; RIA DW is a separate thermal self-energy')

    def displacementVertices(self, kpoints, q, displacements, *, workspaceBytes=None):
        kpoints = np.asarray(kpoints, float)
        q = np.asarray(q, float)
        displacements = np.asarray(displacements, complex)
        nat, nw = self.source.epc.shape[2], self.electronic_model.norbs
        if (kpoints.ndim != 2 or kpoints.shape[1] != 3 or q.shape != (3,)
                or displacements.ndim != 3 or displacements.shape[1:] != (nat, 3)
                or not all(np.isfinite(x).all() for x in (kpoints, q, displacements))):
            raise ValueError('Expected finite kpoints[k,3], q[3] and displacements[mode,atom,xyz]')
        size = len(kpoints)*len(displacements)*nw*nw*16
        budget = self.workspaceBytes if workspaceBytes is None else min(workspaceBytes, self.workspaceBytes)
        if 2*size >= budget:
            raise MemoryError('EPC output exceeds workspaceBytes; use smaller electronic batches')
        result = np.empty((len(kpoints), len(displacements), nw, nw), complex)
        for ik, k in enumerate(kpoints):
            d = self._cartesian(k, q, budget-2*size)
            result[ik] = np.einsum('axmn,vax->vmn', d, displacements, optimize=True)
        return result

    def matrixElementsBatchBounded(self, kpoints, q, vectors_k, vectors_kq, *, workspaceBytes):
        nw = self.electronic_model.norbs
        kpoints = np.asarray(kpoints, float)
        expected = (len(kpoints), nw, nw)
        if np.shape(vectors_k) != expected or np.shape(vectors_kq) != expected:
            raise ValueError('EPC eigenvectors must span the full shared Wannier basis')
        vertices = self.displacementVertices(kpoints, q, self.phonon_model.modeDisplacements(q),
                                             workspaceBytes=workspaceBytes)
        return vectors_kq.conj().swapaxes(-2, -1)[:, None]@vertices@vectors_k[:, None]

class CartesianChannel:
    def __init__(self, filename, chk, model, energies, spin=None):
        self.export = WannelphH5(filename, chk, len(model.atomicOrbInfoList), energies, spin)
        self.path, self.k = self.export.path, self.export.k
        self.spin, self.nw = self.export.spin, self.export.nw
        nk = len(self.k)
        geometry = self.path.with_name('POSCAR')
        if geometry.is_file():
            pos = readPOSCAR(str(geometry))
            delta = np.asarray(pos['pos ions (frac.)']) - model.posinfo['pos ions (frac.)']
            if (not np.allclose(pos['lattice'],model.lattice,atol=1e-7,rtol=0)
                    or not np.allclose(delta,np.rint(delta),atol=1e-7,rtol=0)
                    or not np.array_equal(np.repeat(pos['label list'],pos['nions']),
                                          [a['label'] for a in model.atomicOrbInfoList])):
                raise ValueError('EPC and electronic POSCAR geometries differ')
        self.mesh = np.array([len(np.unique(np.round(x % 1,8) % 1)) for x in self.k.T])
        if np.prod(self.mesh) != nk:
            raise ValueError('Expected a complete unshifted Cartesian source mesh')
        self.indices = self.grid_indices(self.k)
        self.lookup = np.full(self.mesh,-1,int)
        self.lookup[tuple(self.indices.T)] = np.arange(nk)
        if self.lookup.size != nk or np.any(self.lookup<0):
            raise ValueError('Expected a complete unshifted Cartesian source mesh')

    def grid_indices(self, points):
        scaled = np.asarray(points)*self.mesh
        rounded = np.rint(scaled)
        if not np.allclose(scaled,rounded,atol=1e-7,rtol=0):
            raise ValueError('Phonon momentum is outside the source mesh')
        return rounded.astype(int) % self.mesh

    def bonds(self, q, u):
        """Fourier coefficients of the displacement-contracted fixed-q vertex."""
        target = (self.indices+self.grid_indices(q)) % self.mesh
        links = self.lookup[tuple(target.T)]
        grid = np.empty((*self.mesh,self.nw,self.nw),complex)
        for i, vertex in enumerate(self.export.vertices(links)):
            grid[tuple(self.indices[i])] = np.einsum('ax,axij->ij', u, vertex)
        if not np.isfinite(grid).all():
            raise ValueError('Nonfinite displacement vertex')
        coeff = np.fft.fftn(grid,axes=(0,1,2))/len(self.k)
        # Both images of each even-grid Nyquist harmonic carry equal weight.
        for r in product(*(range(-(n//2),n//2+1) for n in self.mesh)):
            weight = 0.5**np.count_nonzero(2*np.abs(r)==self.mesh)
            yield r, coeff[r]*weight

    def fit(self, model, excluded):
        """Fit radial slopes on the nearest shell of each atom pair.

        Each orbital pair has its own coefficients. Compress the linear least
        squares system by QR after each ket slab, keeping the target norm so the
        final residual includes the reciprocal-bond constraint.
        """
        lattice = model.lattice
        atoms = model.iorb2iatomMap[:self.nw]
        positions = np.asarray(model.posinfo['pos ions (cart.)'])
        keep = np.ones(len(self.k), dtype=bool)
        for q in excluded:
            delta = self.k - q
            keep &= np.max(abs(delta - np.rint(delta)), axis=1) > 1e-9
        if not keep.any():
            raise ValueError('No training q points remain')

        groups = []
        for a in np.unique(atoms):
            for b in np.unique(atoms):
                offset = positions[b] - positions[a]
                # Either the home image or a primitive neighbour bounds the shell.
                radius = np.linalg.norm(offset) or min(np.linalg.norm(lattice, axis=1))
                centre = -offset @ np.linalg.inv(lattice)
                width = radius * np.linalg.norm(np.linalg.inv(lattice), axis=0)
                axes = [range(int(np.floor(c-w)), int(np.ceil(c+w))+1) for c,w in zip(centre,width)]
                images = np.array(list(product(*axes)))
                vectors = images @ lattice + offset
                lengths = np.linalg.norm(vectors, axis=1)
                shell = np.isclose(lengths, min(lengths[lengths > 1e-10]), atol=1e-8, rtol=0)
                bonds = images[shell]
                if any(tuple(r) not in model.iRvecIndex for r in bonds):
                    raise ValueError('Nearest bond falls outside the electronic real-space grid')
                directions = vectors[shell] / lengths[shell,None]
                # For a row orbital on atom a and a column orbital on atom b,
                # stretch is d_hat dot (u_b exp(i q.R) - u_a).
                active = np.unique([a,b])
                phases = np.exp(2j*np.pi*(self.k[keep] @ bonds.T))
                relative = ((active == b)[None,:,None] * phases[:,None,:]
                            - (active == a)[None,:,None])
                design_q = relative[:,:,None,:] * directions.T
                rows, cols = np.flatnonzero(atoms == a), np.flatnonzero(atoms == b)
                groups.append(dict(bonds=bonds, rows=rows, cols=cols, active=active,
                                   design_q=design_q, r=np.empty((0,len(bonds))),
                                   y=np.empty((0,len(rows)*len(cols)))))
        target_norm2 = 0.
        spinor = model.ispin == 2 and not model.spinSeparated
        for ik, slab in enumerate(self.export.vertices()):
            k = self.k[ik]
            endpoints = (self.indices[ik] + self.indices[keep]) % self.mesh
            targets = slab[self.lookup[tuple(endpoints.T)]]
            if not np.isfinite(targets).all():
                raise ValueError('Nonfinite Cartesian training data')
            target_norm2 += np.linalg.norm(targets)**2
            for group in groups:
                bonds = group['bonds']
                design = (group['design_q'] * np.exp(2j*np.pi*(bonds @ k))).reshape(-1,len(bonds))
                target = targets[:,group['active']][:,:,:,group['rows']][...,group['cols']]
                target = target.reshape(len(design), -1)
                if not spinor:
                    design = np.vstack((design.real, design.imag))
                    target = np.vstack((target.real, target.imag))
                qmat, group['r'] = np.linalg.qr(np.vstack((group['r'], design)), mode='reduced')
                group['y'] = qmat.conj().T @ np.vstack((group['y'], target))

        bonds = np.array(sorted({tuple(r) for group in groups for r in group['bonds']}))
        index = {tuple(r): i for i,r in enumerate(bonds)}
        alpha = np.zeros((len(bonds),self.nw,self.nw), dtype=complex if spinor else float)
        ranks = []
        for group in groups:
            coefficients, _, rank, _ = np.linalg.lstsq(group['r'], group['y'], rcond=1e-10)
            ranks.append(rank)
            if rank != len(group['bonds']):
                raise ValueError('Training momenta do not resolve the nearest-neighbour bond coefficients')
            indices = [index[tuple(r)] for r in group['bonds']]
            group['block'] = np.ix_(indices,group['rows'],group['cols'])
            alpha[group['block']] = coefficients.reshape(len(indices),len(group['rows']),len(group['cols']))
        reverse = [index[tuple(-r)] for r in bonds]
        alpha = (alpha + alpha[reverse].conj().transpose(0,2,1))/2
        residual2 = target_norm2
        for group in groups:
            predicted = group['r'] @ alpha[group['block']].reshape(len(group['bonds']),-1)
            residual2 += np.linalg.norm(predicted)**2 - 2*np.vdot(group['y'], predicted).real
        residual = np.sqrt(max(0.,residual2)/target_norm2) if target_norm2 else 0.
        return dict(bonds=bonds, alpha=alpha, rank=sum(ranks),
                    relative_residual=residual, spin=self.spin)

class VaspWannierCartesianEPC(EPCModel):
    """Direct Cartesian export in the native System_w90 checkpoint gauge."""
    def __init__(self, model, directory, *, phonon_model=None, spin_channel=None):
        checkpoints = model._w90_chks
        super().__init__(model, phonon_model)
        self.preferredKBatchSize = 1
        self.channels = [CartesianChannel(directory, chk, model, model._w90_dft_eigenvalues[i],
                                          i+1 if len(checkpoints)==2 else spin_channel)
                         for i,chk in enumerate(checkpoints)]
        if model.ispin == 2 and len(checkpoints) == 1 and self.channels[0].export.nspin != 1:
            raise ValueError('A spinor model requires one full-spinor Cartesian vertex')
        self.provenance = {'files':[str(c.path) for c in self.channels]}
        self.capabilities = {'linear': True, 'quadratic': False,
                             'general_hessian': {'available': False, 'status': 'unknown'}}
        self.lattice = model.lattice.copy()
        self.positions = np.array(model.posinfo['pos ions (frac.)'], copy=True)
        self.orbital_atoms = model.iorb2iatomMap.copy()
        self.validate()

    @property
    def has_second_order(self):
        # This linear provider supplies no H''. Unknown is recorded separately
        # in capabilities; it must never be inferred to be a physical zero.
        return False

    def secondDisplacementVertices(self, kpoints, q, displacements):
        raise NotImplementedError('VASP general displacement Hessian is unknown; RIA DW is a separate thermal self-energy')

    def matrixElementsBatchBounded(self, kpoints, q, vectors_k, vectors_kq, *, workspaceBytes):
        nw = self.electronic_model.norbs
        kpoints = np.asarray(kpoints, float)
        expected = (len(kpoints), nw, nw)
        if np.shape(vectors_k) != expected or np.shape(vectors_kq) != expected:
            raise ValueError('EPC eigenvectors must span the full shared Wannier basis')
        vertices = self.displacementVertices(kpoints, q, self.phonon_model.modeDisplacements(q),
                                             workspaceBytes=workspaceBytes)
        return vectors_kq.conj().swapaxes(-2, -1)[:, None]@vertices@vectors_k[:, None]

    def validate(self):
        model = self.electronic_model
        if model.format != 'VASP' or model.overlap or model.norbs != sum(c.nw for c in self.channels):
            raise ValueError('Incompatible Cartesian EPC basis')
        if (not np.array_equal(model.iorb2iatomMap, self.orbital_atoms)
                or not np.allclose(model.lattice, self.lattice, rtol=0, atol=1e-10)
                or not np.allclose(model.posinfo['pos ions (frac.)'], self.positions, rtol=0, atol=1e-10)):
            raise ValueError('The primitive geometry or orbital assignment changed after loading EPC')
        if any(not np.array_equal(c.mesh,self.channels[0].mesh) for c in self.channels):
            raise ValueError('Spin exports have different source meshes')

    def displacementVertices(self,kpoints,q,displacements,*,workspaceBytes=None):
        k = np.asarray(kpoints,float)
        u = np.asarray(displacements,complex)
        n = self.electronic_model.norbs
        nat = len(self.electronic_model.atomicOrbInfoList)
        if (k.ndim!=2 or k.shape[1]!=3 or u.ndim!=3 or u.shape[1:]!=(nat,3)
                or np.shape(q) != (3,) or not all(np.isfinite(a).all() for a in (k,q,u))):
            raise ValueError('Expected kpoints[k,3] and displacements[mode,atom,3]')
        needed = 16*(len(k)*len(u)*n*n + 2*max(len(c.k)*c.nw**2 for c in self.channels))
        if workspaceBytes is not None and needed > workspaceBytes:
            raise MemoryError('Cartesian interpolation exceeds workspace budget')
        result = np.zeros((len(k),len(u),n,n),complex)
        for s,c in enumerate(self.channels):
            block = slice(s*c.nw,(s+1)*c.nw)
            for m,mode in enumerate(u):
                for r,h in c.bonds(q,mode):
                    result[:,m,block,block] += np.exp(2j*np.pi*(k@r))[:,None,None]*h
        return result

    def _frozen_hoppings(self,t,cells,u):
        """Return linear Cartesian EPC corrections for the cell_hoppings callback.

        The rows of t specify the supercell in primitive lattice coordinates.
        Fourier transform u[cell, atom, xyz] (Å) over the primitive origins
        in cells using exp(-2πi q·cell)/ncells. The export mesh must contain
        every q commensurate with t. Contract each spin channel's vertex with
        u(q), Fourier transform electronic momentum to primitive translation R,
        and sum over q with the positive phase at the source cell. The result
        maps R to (cell, row orbital, column orbital) correction blocks in eV.
        """
        grid = self.channels[0].k
        folded = grid@t.T
        qs = grid[np.all(abs(folded-np.rint(folded))<1e-8,axis=1)]
        if len(qs)!=len(cells):
            raise ValueError('Supercell phonon momenta must be commensurate with the export mesh')
        n = self.electronic_model.norbs
        terms = {}
        for q in qs:
            phase = np.exp(2j*np.pi*(cells@q))
            uq = np.einsum('l,lax->ax',phase.conj(),u)/len(cells)
            if np.max(abs(uq)) <= np.finfo(float).eps*np.max(abs(u))*8:
                continue
            for s,c in enumerate(self.channels):
                block = slice(s*c.nw,(s+1)*c.nw)
                for r,h in c.bonds(q,uq):
                    if r not in terms:
                        terms[r] = np.zeros((len(cells),n,n),complex)
                    terms[r][:,block,block] += phase[:,None,None]*h
        return terms

    def fit_bonds(self,excluded=()):
        return [channel.fit(self.electronic_model,excluded) for channel in self.channels]
