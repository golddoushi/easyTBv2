"""Physical electron-phonon coupling, without response or collision state."""

from abc import ABC, abstractmethod
import numpy as np
from phonon import Phonon


class EPCModel(ABC):
    """Coupling between explicitly supplied electronic and phonon models.

    Phonon atom order and fractional-q lattice must match the electronic
    system. This correspondence is supplied by the caller; atom counts alone
    cannot establish it. Occupations, broadening and collision approximations
    belong to calculators.
    """

    def __init__(self, electronic_model, phonon_model):
        if phonon_model is not None and not isinstance(phonon_model, Phonon):
            raise TypeError("phonon_model must implement Phonon")
        if phonon_model is not None and len(phonon_model.masses) != len(electronic_model.atomicOrbInfoList):
            raise ValueError("Phonon and electronic atom counts differ")
        self.electronic_model = electronic_model
        self.phonon_model = phonon_model

    def displacedSupercell(self, matrix, displacements, *, omitRHam=True):
        """Build a frozen snapshot; displacement rows are cell-major, then atom.

        Band-only construction skips Hamiltonian derivative matrices. Response
        construction moves point-orbital centers and refreshes those matrices.
        """
        import copy
        Tmatrix = np.asarray(matrix)
        if Tmatrix.shape == (3,):
            Tmatrix = np.diag(Tmatrix)
        if Tmatrix.shape != (3,3) or not np.issubdtype(Tmatrix.dtype, np.integer) or np.linalg.det(Tmatrix) <= 0:
            raise ValueError('Expected integer repeats or a positive-volume integer supercell matrix')
        model = self.electronic_model
        ncells= round(np.linalg.det(Tmatrix))
        nat = len(model.atomicOrbInfoList)
        u = np.asarray(displacements)
        if u.shape != (ncells*nat,3) or np.iscomplexobj(u) or not np.isfinite(u).all():
            raise ValueError(f'Expected {ncells*nat} finite Cartesian displacement rows in Angstrom')
        self.validate()
        if not omitRHam:
            if model.AA_R_W is None:
                raise ValueError("Frozen response requires a point-orbital position operator")
            onsite = model.iRvecIndex[(0, 0, 0)]
            indices = np.arange(model.norbs)
            expected = np.zeros_like(model.AA_R_W)
            expected[onsite][:, indices, indices] = model.rList
            if not np.allclose(model.AA_R_W, expected, atol=1e-10, rtol=0):
                raise NotImplementedError("Frozen response requires diagonal point-orbital positions")
        snapshot = copy.deepcopy(model)
        snapshot.make_supercell(Tmatrix, omitRHam=True, cell_hoppings=lambda cells:
                                self._frozen_hoppings(Tmatrix, cells, u.reshape(ncells,nat,3)))
        # A Hermitian eigensolver silently discards one triangle. Check reciprocal
        # real-space blocks before averaging the small PAW export residual.
        reverse = [snapshot.iRvecIndex[tuple(-r)] for r in snapshot.iRvec]
        adjoint = snapshot.ham_R[reverse].conj().transpose(0, 2, 1)
        residual = np.max(np.abs(snapshot.ham_R - adjoint))
        if not np.isfinite(residual) or residual > 1e-5:
            raise ValueError(f'Non-Hermitian supercell hopping blocks, residual {residual:g} eV')
        snapshot.real_space_hermiticity_residual_ev = float(residual)
        snapshot.ham_R = (snapshot.ham_R + adjoint)/2
        if snapshot.nonexchange_R is not None:
            snapshot.nonexchange_R = snapshot.ham_R - snapshot.exchange_R
        orbital_u = u[snapshot.iorb2iatomMap].T
        snapshot.rList += orbital_u
        snapshot.posinfo['pos ions (cart.)'] = np.asarray(snapshot.posinfo['pos ions (cart.)']) + u
        snapshot.posinfo['pos ions (frac.)'] = snapshot.posinfo['pos ions (cart.)'] @ np.linalg.inv(snapshot.lattice)
        if snapshot.AA_R_W is not None:
            indices = np.arange(snapshot.norbs)
            snapshot.AA_R_W[snapshot.iRvecIndex[(0,0,0)]][:,indices,indices] += orbital_u
        if not omitRHam:
            snapshot._refreshHamiltonianDerivedMatrices()
            if model.RRHam_R is not None:
                snapshot.getRRHam_R()
            if model.RRRHam_R is not None:
                snapshot.getRRRHam_R()
            snapshot._refreshExchangeDerivedMatrices()
        return snapshot

    @abstractmethod
    def validate(self):
        """Check the concrete coupling's structural requirements."""

    @abstractmethod
    def displacementVertices(self, kpoints, q, displacements):
        """Return <k+q|delta H|k>, axes (k,mode,orbital,orbital), in eV.

        Displacements have axes (mode,atom,xyz), in Angstrom, and carry
        exp(2*pi*i*q.L). Neither thermal nor 1/sqrt(Ncells) factors enter.
        """

    @property
    @abstractmethod
    def has_second_order(self):
        """Whether this model includes a nonzero quadratic displacement term."""

    @abstractmethod
    def secondDisplacementVertices(self, kpoints, q, displacements):
        """Return H''(k;q,-q), axes (k,mode,orbital,orbital), in eV.

        Include neither the Taylor factor 1/2 nor thermal factors. Called
        by self-energy calculations only when has_second_order is true.
        """

    def matrixElementsBatch(self, kpoints, q, vectors_k, vectors_kq):
        """Return g[k,mode,final_band,initial_band] in eV.

        Electronic eigenvectors are columns of (nk,norbs,norbs) arrays.
        Sampling and diagonalizing the electronic system belong to callers.
        """
        kpoints = np.asarray(kpoints, dtype=float)
        vectors_k, vectors_kq = np.asarray(vectors_k), np.asarray(vectors_kq)
        expected = (len(kpoints), self.electronic_model.norbs, self.electronic_model.norbs)
        if vectors_k.shape != expected or vectors_kq.shape != expected:
            raise ValueError(f"batched eigenvector matrices must have shape {expected}")
        vertices = self.displacementVertices(
            kpoints, q, self.phonon_model.modeDisplacements(q))
        return (vectors_kq.conj().swapaxes(-2, -1)[:, None]
                @ vertices @ vectors_k[:, None])

    def matrixElementsBatchBounded(self, kpoints, q, vectors_k, vectors_kq, *, workspaceBytes):
        """Optional provider workspace control; analytic models use caller batches."""
        return self.matrixElementsBatch(kpoints, q, vectors_k, vectors_kq)


