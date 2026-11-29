# Collinear magnetic EPC and SOI exports with VASP 6.6.0

Apply these patches at the root of a clean VASP 6.6.0 source tree. Build the
complex CPU `std` executable with HDF5 and the Wannier90 interface enabled.

```sh
patch -p0 < /path/to/vasp-6.6.0-mels-wann.patch
patch -p1 < /path/to/vasp-6.6.0-collinear-wann.patch
patch -p1 < /path/to/vasp-6.6.0-lwrite-soi.patch
patch -p1 < /path/to/vasp-6.6.0-collinear-potential-grid.patch
make DEPS=1 -j8 std
```

Apply all four patches before compiling. The collinear Wannier patch adds an
integer to the shared electron–phonon settings type in `elphon_base.F`.
If applying it to a previously built tree, use the dependency-aware build
above so every consumer recompiles against the updated module. A stale
`elphon_mels_pw.o` can read the wrong contribution flags and segfault in
`elphon_pot_get_dvdu_prim_sr` at the first matrix element, even when the
producer calculations and Wannierization completed successfully.

## Equilibrium reference

Converge the collinear magnetic density. On the full regular Wannier mesh use
the converged CHGCAR in a fixed-charge reference calculation. The Fe test used
`ALGO=Exact`, `ICHARG=11`, `NELM=1`, and `LWAVE=T`. Retain that calculation's
WAVECAR, structure, POTCAR, electronic settings and Wannier interface files.

```text
ISPIN = 2
ISYM = -1
LNONCOLLINEAR = F
LSORBIT = F
LWANNIER90 = T
LWRITE_SOI = T
```

Supply the material's magnetic order, projections and Wannier windows. Run
standalone Wannier90 on seeds `wannier90.1` and `wannier90.2`, with
`write_hr=T` and full source bands (no excluded bands). Keep both checkpoints,
eigenvalue files, HR and Wigner-Seitz image files. Use the same paired spatial
orbitals to construct an exchange operator across the two spin channels.
`wannier90.soi` follows the Cartesian Bloch-matrix layout of the 6.1.2 patch.
Its mixed-spin blocks require the bra and ket rotations from their respective
checkpoints. The equilibrium SOI export supplies no displacement derivative of SOC.

## Cartesian EPC

Prepare a matching magnetic displacement potential with phelel. Use two
separate export directories containing the same equilibrium WAVECAR, CHGCAR,
primitive POSCAR, POTCAR, phelel_params.hdf5, KPOINTS and KPOINTS_ELPH. In each
directory supply the selected spin's chk, eig, hr and wsvec files under its
original numbered seed. Use the scalar exporter's full-band and commensurate
endpoint-mesh settings. In particular, preserve the loaded equilibrium gauge
and diagonalize the dense endpoints.

```text
ISPIN = 2
ISYM = -1
ISTART = 1
ICHARG = 11
ALGO = None
NELM = 1
KPOINTS_OPT_MODE = 2
LREAL = F
LWAVE = F
LCHARG = F
KPAR = 1
NCORE = 1
ELPH_RUN = T
ELPH_DRIVER = MELS
ELPH_MELS = wann
ELPH_MELS_KIND = ae
ELPH_WANN_SPIN = 1
```

Set `ELPH_KPAR` to the number of MPI ranks and specify the full EPC band
window. Use `ELPH_WANN_SPIN=2` in the second directory. Each run writes
`wannelph.h5` and the PAW endpoint bridge in `vaspout.h5`. Keep these paired.
The Cartesian tensor is complex in eV/Angstrom. Each rank participates in the
original exporter collectives. The spin selector chooses the potential vertex,
checkpoint, PAW bridge and electronic energies for the same spin.

Magnetic files have schema `potential-wannier/wannelph-collinear/1`,
`collinear_spin=[channel,2]`, and a `spin_reference` attribute. Legacy
ISPIN=1 retains the original scalar schema. The Python `CollinearWannierEPC`
loader now pairs the two magnetic channels and is accepted by
`System_w90.fromEPCReference` and `VaspWannierEPC`. Observable vertices still
need their usual validation. Do not apply a factor of two to either spin file.
The [Fe band-check tutorial](../docs/tutorial_fe_epc/README.md) supplies inputs,
commands and reference outputs, including the unresolved discrepancy found
when recollecting the derivative potential from the surviving producer files.

## bcc Fe validation

The server build and tests are in `/home/codex/magvasp_20261125`. The tests
use a 2x2x2 full mesh, 18 source bands and 9 Wannier orbitals per spin, the
supplied Fe POSCAR and POTCAR, and the existing magnetic Fe displacement
potential. Each exported tensor covers 64 k-point pairs. Independent
projection of native Cartesian PW output gives maximum absolute errors of
1.50e-14 and 1.79e-14 eV/Angstrom for channels 1 and 2. Changing from one
to two MPI ranks changes the tensors by relative norms of 7.54e-10 and
6.68e-11. Both the checkpoint-subspace and PAW-metric checks were active.

For matching fixed-charge wavefunctions the maximum one-/two-rank difference
in the real or imaginary SOI matrix entries was 3.61e-15 eV. At the reference
mesh points, diagonalizing the SOC operator in the 36-state collinear Bloch
basis gives an RMS difference of 0.143 meV against native fixed-charge
LSORBIT bands over the lowest 18 eigenvalues. Over all 36 eigenvalues it is
0.224 eV. The upper truncated subspace is not validated by the low-energy
agreement. These checks address export and reconstruction, not physical mesh
convergence or accuracy of magnetic torque for other materials.

The Fe scripts and numerical outputs are retained alongside the executable:
`verify.py`, `check_soi.py`, `same_check.py`, `finalcheck.log`, `retest.log`
and `fe/`.
