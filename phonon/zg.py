"""Harmonic one-shot special displacements in a commensurate supercell."""
from itertools import product

import numpy as np
from scipy.constants import atomic_mass, hbar, Boltzmann
from scipy.linalg import null_space


def supercell_matrix(values):
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or values.size not in (3, 9):
        raise ValueError("Expected three integer repeats or nine row-major integers")
    if values.size == 3 and np.any(values <= 0):
        raise ValueError("Repeats must be positive")
    matrix = np.diag(values.ravel()) if values.size == 3 else values.reshape(3, 3)
    if np.linalg.det(matrix) <= 0:
        raise ValueError("Supercell must have positive volume")
    return matrix


def cell_origins(matrix):
    """Primitive translations inside the supercell, in electronic model order."""
    lower = np.minimum(matrix, 0).sum(axis=0)
    upper = np.maximum(matrix, 0).sum(axis=0)
    candidates = np.array(list(product(*(range(a, b+1) for a, b in zip(lower, upper)))))
    frac = candidates @ np.linalg.inv(matrix)
    return candidates[np.all((frac >= -1e-6) & (frac < 1-1e-6), axis=1)]


def special_modes(phonon, repeats):
    """Real, normalized standing waves in cell-major Cartesian order."""
    matrix = supercell_matrix(repeats)
    cells = cell_origins(matrix)
    n = len(cells)
    q_indices = np.rint(n * (cell_origins(matrix.T) @ np.linalg.inv(matrix.T))).astype(int) % n
    primitive = phonon.primitive
    masses = np.asarray(primitive.masses)
    modes, frequencies, spectrum = [], [], []
    for index in sorted(map(tuple, q_indices)):
        index = np.asarray(index)
        q = index / n
        freq, eig = phonon.get_frequencies_with_eigenvectors(q)
        spectrum.extend([(*q, branch+1, f) for branch, f in enumerate(freq)])
        opposite = tuple(-index % n)
        if tuple(index) > opposite:
            continue
        # Phonopy includes the basis position in the Bloch phase.
        phase = np.exp(2j*np.pi*((cells[:,None,:]+primitive.scaled_positions) @ q))
        waves = (phase[:,:,None,None]*eig.reshape(len(masses),3,-1)).reshape(3*len(cells)*len(masses),-1)
        if tuple(index) == opposite:
            # Transform to the real cell-periodic gauge before resolving degeneracies.
            basis = np.repeat(np.exp(2j*np.pi*(primitive.scaled_positions @ q)),3)
            periodic = basis[:,None]*eig
            dyn = (periodic*(freq*abs(freq))) @ periodic.conj().T
            if np.max(abs(dyn.imag)) > 1e-7:
                raise ValueError("Self-inverse q does not give a real dynamical matrix")
            optical = np.eye(3*len(masses))
            if not index.any():
                translations = np.kron(np.sqrt(masses)[:,None], np.eye(3))
                optical = null_space(translations.T)
                if np.linalg.norm(dyn @ translations)/np.linalg.norm(translations) > 1e-4:
                    raise ValueError("Force constants violate the Gamma acoustic sum rule")
            values, vec = np.linalg.eigh(optical.T @ dyn.real @ optical)
            freq = np.sign(values)*np.sqrt(abs(values))
            waves = (np.cos(2*np.pi*(cells @ q))[:,None,None]*(optical@vec)).reshape(
                len(cells)*3*len(masses),len(freq))
        else:
            waves = np.sqrt(2)*np.column_stack((waves.real,waves.imag))
            freq = np.tile(freq,2)
        modes.extend(waves.T/np.sqrt(len(cells)))
        frequencies.extend(freq)
    frequencies = np.asarray(frequencies)
    if np.any(frequencies <= 0) or not np.isfinite(frequencies).all():
        raise ValueError(f"Unstable or soft nontranslational mode: {min(frequencies)} THz")
    order = np.argsort(frequencies,kind="stable")
    modes = np.asarray(modes).reshape(len(order),3*len(cells)*len(masses))[order]
    if len(modes):
        pivot = np.argmax(abs(modes),axis=1)
        modes *= np.sign(modes[np.arange(len(modes)),pivot])[:,None]
    return cells, frequencies[order], modes, np.array(spectrum)


def zg_displacement(frequencies, modes, masses, temperature):
    """Alternate signs in frequency order and use quantum harmonic RMS amplitudes."""
    if temperature < 0 or not np.isfinite(temperature):
        raise ValueError("Temperature must be finite and nonnegative")
    omega = 2*np.pi*1e12*frequencies
    variance = hbar/(2*omega*atomic_mass)
    if temperature:
        variance /= np.tanh(hbar*omega/(2*Boltzmann*temperature))
    amplitudes = np.sqrt(variance)*1e10
    amplitudes[1::2] *= -1
    return (amplitudes @ modes).reshape(-1,3)/np.sqrt(masses)[:,None]
