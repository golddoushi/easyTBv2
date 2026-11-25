"""Length-gauge electronic density matrices coupled to classical SSH normal modes."""
from itertools import combinations

import numpy as np
from scipy.constants import hbar, electron_volt, Boltzmann, atomic_mass, angstrom

HBAR = hbar / electron_volt * 1e15

def ehrenfest_trace(ring, omega, field, times, points, weights):
    """Wigner phase-space quadrature and self-consistent, closed Ehrenfest evolution."""
    positions = np.asarray(points).reshape(-1,ring.modes)
    w = np.asarray(weights)
    momenta = positions - w @ positions
    x0 = np.repeat(positions,len(w),axis=0)
    p0 = np.tile(momenta,(len(w),1))
    weights = np.outer(w,w).ravel()
    centers = ring.centers
    duration = times[-1]
    freq = omega/HBAR

    def pulse(t):
        angle = freq*(t-duration/2)
        env = np.sin(np.pi*t/duration)**2
        a = env*np.sin(angle)
        derivative = np.pi/duration*np.sin(2*np.pi*t/duration)*np.sin(angle)+freq*env*np.cos(angle)
        return a,-HBAR*derivative
    norm = np.max(np.abs(pulse(np.linspace(0,duration,20001))[1]))
    # Accelerated crystal momentum supplies the Bravais part of each bond phase.
    # The intra-cell dipole appears separately as +E*r in the LG Hamiltonian.
    bonds = [(d+centers[:,None]-centers[None,:],block) for d,block in ring.one_body_blocks.items()]
    def vertices(a):
        return sum(np.exp(1j*a*translation)*block for translation,block in bonds)
    def ham(block,x):
        return block[0]+np.einsum("sm,mij->sij",x,block[1:])
    def force(block,x,rho):
        return -(ring.energy*x+2*np.einsum("sij,mji->sm",rho,block[1:]).real)/HBAR
    h0 = vertices(0.)
    en,u = np.linalg.eigh(ham(h0,x0))
    n = len(centers)
    occupations = np.zeros_like(en)
    if ring.kbt:
        # Canonical one-body occupations at fixed half filling.
        masks = np.array([np.isin(np.arange(n),c) for c in combinations(range(n),n//2)])
        energies = en@ masks.T
        prob = np.exp(-(energies-energies.min(axis=1,keepdims=True))/ring.kbt)
        occupations = (prob/prob.sum(axis=1,keepdims=True))@masks
    else:
        occupations[:,:n//2] = 1.
    rho0 = (u*occupations[:,None,:])@u.conj().swapaxes(-1,-2)
    def trajectory(sign,mesh):
        x,p,rho = x0.copy(),p0.copy(),rho0.copy()
        trace = np.zeros((len(mesh),3))
        block = h0
        for i,dt in enumerate(np.diff(mesh),1):
            p += dt/2*force(block,x,rho)
            drift = dt*ring.energy/HBAR*p
            a,e = np.asarray(pulse(mesh[i]-dt/2))*sign*field/norm
            h = ham(vertices(a),x+drift/2)+np.diag(e*centers)
            eig,v = np.linalg.eigh(h)
            evolution = (v*np.exp(-1j*dt*eig/HBAR)[:,None,:])@v.conj().swapaxes(-1,-2)
            rho = evolution@rho@evolution.conj().swapaxes(-1,-2)
            x += drift
            block = vertices(pulse(mesh[i])[0]*sign*field/norm)
            p += dt/2*force(block,x,rho)
            trace[i] = weights@np.einsum("sij,cji->sc",rho,ring.one_body_torque).real
        return trace
    def even(mesh):
        return ((trajectory(1,mesh)+trajectory(-1,mesh))/2-trajectory(0,mesh))/field**2
    # Remove leading midpoint error before comparing small coupled-minus-clamped signals.
    refined = np.linspace(times[0],times[-1],2*len(times)-1)
    return (4*even(refined)[::2]-even(times))/3
