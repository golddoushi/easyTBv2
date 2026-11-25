"""Closed chain rings with quantized longitudinal B-site SSH modes."""
from itertools import combinations, product

import numpy as np
from scipy import sparse
from scipy.constants import hbar, electron_volt, Boltzmann, atomic_mass, angstrom
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

HBAR = hbar / electron_volt * 1e15
KB = Boltzmann / electron_volt


def _lift(matrix, states, index):
    """Second quantization in a fixed-particle-number determinant basis."""
    out = np.zeros((len(states), len(states)), complex)
    for i,j in zip(*matrix.nonzero()):
        i,j = int(i),int(j)
        for col, state in enumerate(states):
            if not state & (1 << j):
                continue
            removed = state ^ (1 << j)
            if removed & (1 << i):
                continue
            parity = (state % (1 << j)).bit_count() + (removed % (1 << i)).bit_count()
            out[index[removed | (1 << i)], col] += (-1)**parity * matrix[i,j]
    return sparse.csr_matrix(out)


class InverseFaradayTorque_JointEPC_TDSE:
    """Half-filled two- or three-cell ring. Torque per primitive cell, peak-field normalization."""
    def __init__(self, epc, q, twist, levels, temperature, cells=2):
        if cells not in (2,3) or not np.isclose(q*cells,round(q*cells)):
            raise ValueError("Choose a commensurate mode on a two- or three-cell ring")
        if cells == 3 and temperature:
            raise ValueError("Three-cell joint propagation currently supports the ground state only")
        self.cells = cells
        model = epc.electronic_model
        self.energy = epc.phonon_model.energies[1,0]
        self.kbt = KB * temperature
        n = model.norbs
        states = [sum(1 << i for i in occ) for occ in combinations(range(cells*n), cells*n//2)]
        index = {s:i for i,s in enumerate(states)}
        self.dimension = len(states)
        mass = epc.phonon_model.masses[1]*atomic_mass
        zp = hbar/(angstrom*np.sqrt(2*cells*mass*self.energy*electron_volt))
        angle = 2*np.pi*q*np.arange(cells)
        patterns = np.array([zp*np.cos(angle)])
        if np.max(abs(np.sin(angle))) > 1e-10:
            patterns = np.sqrt(2)*zp*np.array([np.cos(angle),np.sin(angle)])
        self.modes = len(patterns)
        sites = np.asarray(model.iorb2iatomMap)
        blocks = {}
        for c in range(cells):
            for ir,(r,_,_) in enumerate(model.iRvec):
                target = (c+r)%cells
                for i,j in zip(*np.nonzero((model.ham_R[ir]!=0) | (epc.alpha_R[ir]!=0))):
                    d = round(r*model.lattice[0,0]+model.rList[0,j]-model.rList[0,i],12)
                    if d not in blocks:
                        blocks[d] = np.zeros((1+self.modes,cells*n,cells*n),complex)
                    phase = np.exp(2j*np.pi*twist*r/cells)
                    du = (sites[j]==1)*patterns[:,target] - (sites[i]==1)*patterns[:,c]
                    blocks[d][:,c*n+i,target*n+j] += phase*np.r_[
                        model.ham_R[ir,i,j], epc.alpha_R[ir,i,j]*np.sign(d)*du]
        self.one_body_blocks = blocks
        self.centers = np.tile(model.rList[0],cells)
        self.blocks = {d:tuple(_lift(m,states,index) for m in pair) for d,pair in blocks.items()}
        xc = model.exchange_R[model.iRvecIndex[(0,0,0)]]
        self.one_body_torque = np.array([np.kron(np.eye(cells),1j*(s@xc-xc@s)/cells) for s in model.spin])
        self.torque = [_lift(t,states,index) for t in self.one_body_torque]
        self.levels = levels

    def coordinates(self, nodes):
        if self.modes == 2:
            x,w = np.polynomial.hermite.hermgauss(nodes)
            pairs = list(product(range(nodes),repeat=2))
            return [(np.sqrt(2)*x[i],np.sqrt(2)*x[j]) for i,j in pairs], [w[i]*w[j]/np.pi for i,j in pairs]
        h,g = (sum(pair[i] for pair in self.blocks.values()).toarray() for i in (0,1))
        def potential(x):
            e = np.linalg.eigvalsh(h+x*g)
            free = -self.kbt*logsumexp(-e/self.kbt) if self.kbt else e[0]
            return free + self.energy*x*x/4
        center = minimize_scalar(potential, bracket=(-1.,1.)).x
        x,w = np.polynomial.hermite.hermgauss(nodes)
        variance = 1/np.tanh(self.energy/(2*self.kbt)) if self.kbt else 1.
        return center + np.sqrt(2*variance)*x, w/np.sqrt(np.pi)

    def propagate(self, omega, field, duration, dt, coordinate=None):
        """None quantizes the coordinate. Pass real normal coordinates for a frozen configuration."""
        cutoff = self.levels-1 if coordinate is None else 0
        occupations = [s for s in product(range(cutoff+1),repeat=self.modes) if sum(s)<=cutoff]
        eye = sparse.eye(len(occupations))
        coords = []
        index = {s:i for i,s in enumerate(occupations)}
        for mode in range(self.modes):
            if coordinate is not None:
                coords.append(np.broadcast_to(coordinate,(self.modes,))[mode]*eye)
                continue
            x = sparse.lil_matrix(eye.shape)
            for col,s in enumerate(occupations):
                if sum(s)<cutoff:
                    target = list(s)
                    target[mode] += 1
                    row = index[tuple(target)]
                    x[row,col] = x[col,row] = np.sqrt(target[mode])
            coords.append(x.tocsr())
        blocks = {d:(sparse.kron(pair[0],eye)+sum(sparse.kron(g,x) for g,x in zip(pair[1:],coords))).tocsr()
                  for d,pair in self.blocks.items()}
        blocks[0.] += sparse.diags(np.tile([self.energy*sum(s) for s in occupations],self.dimension))
        static = sum(blocks.values())
        if self.cells == 3:
            energies,vectors = eigsh(static,k=1,which="SA",tol=1e-13,
                                     v0=np.random.default_rng(32).normal(size=static.shape[0]))
        else:
            energies, vectors = eigh(static.toarray())
        weights = np.exp(-(energies-energies[0])/self.kbt) if self.kbt else (energies==energies[0])
        keep = weights > 1e-12
        weights = weights[keep]/weights[keep].sum()
        initial = vectors[:,keep]
        energies = energies[keep]
        torque = [sparse.kron(t,eye,format="csr") for t in self.torque]
        def measure(states):
            return np.array([np.sum(states.conj()*(t@states),axis=0).real@weights for t in torque])
        baseline = measure(initial)
        freq = omega/HBAR
        ts = np.linspace(0,duration,20001)
        envelope = lambda t: np.sin(np.pi*t/duration)**2
        norm = HBAR*np.max(np.abs(np.pi/duration*np.sin(2*np.pi*ts/duration)*np.sin(freq*(ts-duration/2))
                                  +freq*envelope(ts)*np.cos(freq*(ts-duration/2))))
        times = np.linspace(0,duration,int(np.ceil(duration/dt))+1)
        traces = []
        for sign in (1,-1):
            def rhs(t,y):
                a = sign*field*envelope(t)*np.sin(freq*(t-duration/2))/norm
                psi = y.reshape(initial.shape)
                rate = static@psi - psi*energies
                for d,block in blocks.items():
                    if d:
                        rate += np.expm1(1j*a*d)*(block@psi)
                return (rate/(1j*HBAR)).ravel()
            sol = solve_ivp(rhs,(0,duration),initial.ravel(),t_eval=times,method="DOP853",
                            atol=1e-13,rtol=1e-11,max_step=dt)
            if not sol.success:
                raise RuntimeError(sol.message)
            traces.append([measure(y.reshape(initial.shape))-baseline for y in sol.y.T])
        return np.mean(traces,axis=0)/field**2
