# Collinear bcc Fe: checking displaced-supercell bands with Cartesian EPC

This tutorial follows one calculation from the equilibrium spin-polarized density to a two-atom displaced-supercell band comparison. It includes the actual small input/output files, executable Python checks, and CSV results. All shell commands below use **Bash on the Linux server**, from a checkout of this repository. The Python programs also run on Windows.

## 0. Build patched vasp

For a separate clean VASP 6.6.0 source tree, configure the complex CPU `std` build with HDF5 and the Wannier90 interface, then apply:

```bash
cd /path/to/clean/vasp.6.6.0
patch -p0 < "$REPO/vasp-patches/vasp-6.6.0-mels-wann.patch"
patch -p1 < "$REPO/vasp-patches/vasp-6.6.0-collinear-wann.patch"
patch -p1 < "$REPO/vasp-patches/vasp-6.6.0-lwrite-soi.patch"
patch -p1 < "$REPO/vasp-patches/vasp-6.6.0-collinear-potential-grid.patch"
make DEPS=1 -j8 std
```

See `vasp-patches/VASP_660_MAGNETIC.md` for the exporter contract. Do not apply these patches again to an already patched tree. The Fe band test uses collinear spins with SOC disabled. The input's `LWRITE_SOI=T` produces an optional equilibrium SOC artifact; that artifact is not used in this comparison.

## 1. Files, programs, and benchmark geometry

Copy the prepared inputs from `template/` to a fresh working directory.

POTCAR, VASP binaries, WAVECAR, CHGCAR, and the large HDF5 sources are not redistributed here. Their existing server locations appear below. Use your licensed Fe PAW dataset consistently in every stage. The reference used `PAW_PBE Fe 06Sep2000`, with 8 valence electrons, not Fe_pv or Fe_sv.

Set these paths once, changing `REPO` to your checkout:

```bash
export REPO=/absolute/path/to/eazyTBv2
export TUTORIAL="$REPO/docs/tutorial_fe_epc"
export WORK=/path/to/work/directory
export PY=/absolute/path/to/python312/bin/python3
export PHELEL=/absolute/path/to/python312/bin/phelel
export W90=/absolute/path/to/wannier90-3.1.0/wannier90.x
export VASP=/absolute/path/to/patched/vasp_std
export POTCAR=/absolute/path/to/licensed/POTCAR/of/Fe/POTCAR

# Path of epc potential, which will be filled in section 5
export EPC="$WORK/epc"
export WANNIER="$WORK/wannier"
export PHONONS="$WORK/potential/phelel_params.hdf5"

source /opt/intel/oneapi/setvars.sh >/dev/null
export LD_LIBRARY_PATH=/absolute/path/to/hdf5/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -euo pipefail

mkdir -p "$WORK"
cp -r "$TUTORIAL/template/." "$WORK/"
```

Start with an empty `WORK`. The commands below link the licensed POTCAR into each calculation directory. The primitive SCF, Wannier and EPC meshes are Gamma-centered 8×8×8 with 30 bands per spin. The two-atom SCFs use the folded 4×8×8 mesh and 60 bands. The 16-atom derivative SCFs use 32 equally weighted folded points and 480 bands. Band-path KPOINTS instead list the explicit momenta for fixed-density diagonalization.

| Prepared path | Purpose |
|---|---|
| `bands/primitive_cell/` | Primitive DFT inputs for the two folded branches along Γ–F–P–Γ (122 primitive momenta) |
| `scf_supercells/{base,L+0.0025,L+0.005,L+0.010}/` | Two-atom SCFs and Cartesian displacement files in Å |
| `bands/supercells/{base,L+0.0025,L+0.005,L+0.010}/` | Fixed-density DFT path inputs for the same four geometries |
| `bands/supercells/KPOINTS` | The 61 supercell momenta for DFT and EPC |

The primitive lattice rows are

```text
-1.370463070933  1.370463070933  1.370463070933
 1.370463070933 -1.370463070933  1.370463070933
 1.370463070933  1.370463070933 -1.370463070933
```

There is one Fe atom at the origin. The conventional cubic lattice constant is 2.740926141866 Å. This is a fixed supplied geometry. If you first relax a different geometry, regenerate every subsequent reference and derivative at that geometry.

## 2. Converge the primitive magnetic reference

Run the prepared primitive ground-state calculation:

```bash
(cd "$WORK/scf"; ln -s "$POTCAR" POTCAR; mpirun -np 48 "$VASP" > run.out 2>&1)
tail -1 "$WORK/scf/OSZICAR"
```

Inputs are POSCAR, POTCAR, INCAR, and KPOINTS. Important INCAR values are `ENCUT=550`, `PREC=Accurate`, `ISPIN=2`, `MAGMOM=3`, `NBANDS=30`, `ISYM=-1`, `LREAL=F`, `ISMEAR=1`, `SIGMA=0.026`, `EDIFF=1e-8`, `LMAXMIX=4`, and `IVDW=12`.

Checkpoint: the completed reference OSZICAR ends with `mag=2.0000`, `F=-8.5537272 eV`, and `E0=-8.5536740 eV`. Inspect electronic convergence as well as this final line. Preserve CHGCAR for the fixed-charge Wannier step.

## 3. Generate and check both equilibrium Wannier frames

```bash
ln -s "$WORK/scf/CHGCAR" "$WORK/wannier/CHGCAR"
(cd "$WORK/wannier"; ln -s "$POTCAR" POTCAR; mpirun -np 48 "$VASP" > run.out 2>&1; mpirun -np 16 "$W90" wannier90.1 > wannier_up.out 2>&1; mpirun -np 16 "$W90" wannier90.2 > wannier_down.out 2>&1)
```

This VASP run uses `ICHARG=11`, `ALGO=Exact`, `ISTART=0`, `NELM=1`, `LWAVE=T`, `LWANNIER90=T`, and `NUM_WANN=9`. VASP generates the two `.win` files. Each spin has 30 source bands and nine projected orbitals, `Fe:s;p;d`. The embedded Wannier settings are:

```text
num_iter=0
dis_num_iter=300
write_hr=T
begin projections
Fe:s;p;d
end projections
dis_froz_max=10
dis_win_max =80
```

Here `num_iter=0` retains the projection-derived frame after disentanglement. It is intentional in this benchmark. A later localization or disentanglement change requires a new EPC export in the resulting frame.

Keep `WAVECAR`, both `.chk` and `.eig` files, both `_hr.dat` and `_wsvec.dat` files, and their numbered seeds. The Wannier mesh and export mesh must agree, including k-point order. Do not rename an up-spin checkpoint to a scalar seed or exchange the two spin files.

### Verify the Wannier bands along the primitive-cell path

Confirm both numbered seeds contain 30 bands, nine Wannier functions, the 8³ mesh and the 80 eV outer window. Then run a fixed-density path calculation using the converged primitive CHGCAR. Its INCAR sets `ICHARG=11`, `ISTART=0` and `ALGO=Exact`; the path uses different k points from the SCF, so it starts fresh wavefunctions.

```bash
grep -iE 'num_bands|num_wann|mp_grid|dis_win_max|dis_froz_max' "$WORK/wannier/"wannier90.{1,2}.win
cd "$WORK/bands/primitive_cell"
ln -s "$WORK/scf/CHGCAR" CHGCAR; ln -s "$POTCAR" POTCAR
mpirun -np 48 "$VASP" > run.out 2>&1
"$PY" "$REPO/inputBand.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" \
    --kpoints "$PWD/KPOINTS" --eigenval "$PWD/EIGENVAL" --compare --compare-max-ev 10 --subdir "$PWD/inputBand"
```

Open `inputBand/bands.png` and `inputBand/comparison.csv` for the spin-resolved comparison. The first 61 rows of KPOINTS follow k=(Kx/2,Ky,Kz); the next 61 repeat that path shifted by (½,0,0). The CSV contains all nine ranks per spin at each momentum. The summary selects ranks for which both energies are at most 10 eV on the VASP energy scale. On the November 29 run the RMS errors were 19.95 and 38.70 meV for up and down, with maxima of 114.07 and 369.70 meV. No fitted energy shift is applied.

## 4. Obtain the magnetic displacement potential
The installed phelel version is `0.13.4.dev47+g02222f535`. Its CLI was checked directly. It generates the archived displacement geometries with:

```bash
cd "$WORK/potential"
ln -s "$POTCAR" POTCAR
test ! -e phelel_params.hdf5
"$PHELEL" -d --dim 0 2 2 2 0 2 2 2 0 --pm --amplitude 0.03 \
    -c unitcell.POSCAR > generate.out 2>&1

mkdir -p perfect disp-001 disp-002
cp SPOSCAR perfect/POSCAR
cp POSCAR-001 disp-001/POSCAR
cp POSCAR-002 disp-002/POSCAR
for directory in perfect disp-001 disp-002; do
    (cd "$directory"; ln -s ../INCAR; ln -s ../KPOINTS; ln -s ../POTCAR; mpirun -np 96 "$VASP" > run.out 2>&1)
    tail -1 "$WORK/potential/$directory/OSZICAR"
done
"$PHELEL" --cd perfect disp-001 disp-002 --fft-mesh 18 18 18 \
    > collect.out 2>&1
test -s phelel_params.hdf5
```

The 16-atom producers have `ELPH_PREPARE=True`, `ISPIN=2`, `MAGMOM=16*3`, `NBANDS=480`, the same ENCUT/smearing/functional, `EDIFF=1e-7`, `NPAR=2`, and `KPAR=4`. Each producer must converge to the same magnetic branch. The stored perfect calculation reports total magnetization 31.9999969 μB, or approximately 2 μB/Fe.

The YAML contains two displacements of the **first atom**, `(+0.03,0,0)` and `(-0.03,0,0)` Å. This derivative amplitude is distinct from the later alternating two-atom validation amplitudes. Keep the directory order `perfect`, then `disp-001`, then `disp-002`, matching the YAML. The collection process needs their `vaspout.h5` files, including local potentials, PAW data, and forces. It constructs the local and PAW displacement derivatives and the force constants.

Keep the primitive input named `unitcell.POSCAR` in the collection directory. With this installed phelel version, a file named `POSCAR` takes precedence over the displacement YAML and can cause collection to fail with a missing-supercell-matrix message. The `18 18 18` target FFT mesh matches the primitive reference's **coarse** FFT mesh, not its `36 36 36` fine mesh. The resulting `dVdu` shape is `[2,1,3,93312,2]`, and `force_constants` has shape `[16,16,3,3]`.

The patched producer writes the scalar and magnetic components of the collinear total potential directly to `vaspout.h5`. phelel reads the three native output files. In vanilla VASP 6.6.0 the writer converts spin components using a reciprocal-space loop bound before gathering real-space planes. The writer patch uses the real-space loop for this dataset. [VASP potential convention](https://vasp.at/wiki/WRT_POTENTIAL)

## 5. Export the Cartesian EPC in each Wannier frame

```bash
cd "$EPC"
ln -s "$WORK/wannier/WAVECAR" "$WORK/scf/CHGCAR" "$PHONONS" .
ln -s "$POTCAR" POTCAR
for s in 1 2; do
    for suffix in .chk .eig _hr.dat _wsvec.dat; do
        ln -s "$WANNIER/wannier90.$s$suffix"
    done
done
test ! -e wannelph.h5
mpirun -np 30 "$VASP" > run.out 2>&1
tail -1 OSZICAR
```

The prepared INCARs preserve the equilibrium WAVECAR using `ALGO=None`, `ISTART=1`, `ICHARG=11`, and `NELM=1`. They use `ELPH_RUN=T`, `ELPH_DRIVER=MELS`, `ELPH_MELS=wann`, `ELPH_MELS_KIND=ae`, `KPOINTS_OPT_MODE=2`, and all 30 bands. KPOINTS and KPOINTS_ELPH both specify the full 8×8×8 grid. The prepared 30-rank export uses `KPAR=1`, `NCORE=1`, `ELPH_KPAR=30`; changing the MPI rank count requires the exporter-compatible `ELPH_KPAR` setting.

The unified schema is `potential-wannier/wannelph/2`. The root contains `nspin`. Each group (`spin_1`, `spin_2`) stores its checkpoint gauge, electronic energies, Cartesian vertex and completion marker. For scalar ISPIN=1 use the unnumbered seed `wannier90`; the file contains only `spin_1`. Each Cartesian tensor has shape `[512,512,1,3,9,9,2]`, units eV/Å, and completion marker `[512,512]`. The last axis stores real and imaginary parts. There is no additional factor of two for either spin.

`wannelph.h5` holds the general linear Cartesian vertex. It is not a pre-fitted SSH hopping table. The nearest-neighbor SSH model in this tutorial is an optional Python reduction of this vertex.

## 6. Run independent DFT on the displaced supercells

```bash
for case in base L+0.0025 L+0.005 L+0.010; do
    cd "$WORK/scf_supercells/$case"
    ln -s ../INCAR
    ln -s ../KPOINTS
    ln -s "$POTCAR" POTCAR
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
done
```

Use each prepared POSCAR with the Gamma-centered 4×8×8 KPOINTS. The INCAR uses `ISPIN=2`, `MAGMOM=2*3`, `NBANDS=60`, and the same numerical and physical settings as the primitive SCF. These are self-consistent electronic calculations at **fixed displaced positions**. 

The magnetic moment remains approximately 4 μB per two-atom cell. Preserve each case's CHGCAR for its own fixed-density path run in section 7.

## 7. Compare equilibrium and displaced supercell bands along the path

Use each section 6 charge density with the corresponding section 1 path inputs. The 61 points follow Γ–F–P–Γ in the supercell reciprocal basis, with F=(½,0,0) and P=(0.31,0.17,0.09) a chosen generic point.

```bash
P="$WORK/bands/supercells"
for case in base L+0.0025 L+0.005 L+0.010; do
    cd "$P/$case"
    ln -s "$WORK/scf_supercells/$case/CHGCAR"
    ln -s ../INCAR
    ln -s ../KPOINTS
    ln -s "$POTCAR" POTCAR
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
done

# Fit each spin once, holding out the distortion wavevector.
"$PY" "$REPO/inputFitWannierEPC.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" \
    --cartesian-epc "$EPC" --exclude-q .5 0 0 --out "$P/native/ssh_fit"

band=("$PY" "$REPO/inputBand.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2"
      --kpoints "$P/KPOINTS" --supercell 2 1 1 --workers 2 --compare --compare-max-ev 10)
"${band[@]}" --eigenval "$P/base/EIGENVAL" --subdir "$P/native/base"
for case in L+0.0025 L+0.005 L+0.010; do
    for route in cart ssh; do
        if [ "$route" = cart ]; then
            coupling=(--cartesian-epc "$EPC")
        else
            coupling=(--ssh-epc "$P/native/ssh_fit/ssh_channel_1.npz" "$P/native/ssh_fit/ssh_channel_2.npz")
        fi
        "${band[@]}" "${coupling[@]}" --displacements "$WORK/scf_supercells/$case/u.dat" \
            --eigenval "$P/$case/EIGENVAL" --subdir "$P/native/$case/$route"
    done
done
```

The Cartesian calculation reads the unified `wannelph.h5`, contracts the prescribed Cartesian displacements (Å) at the commensurate supercell phonon momenta, and Fourier-interpolates the electronic momentum. The static calculation uses the equilibrium `.win`, `.chk`, `.eig` and POSCAR. Each fitted SSH file contains real radial derivatives in eV/Å, the primitive bond translations, the spin channel and a checkpoint fingerprint. The fit uses the nearest shell for each ordered primitive atom pair. For bcc Fe this gives eight directed nearest neighbours. Its printed relative residual measures the fraction of the training vertex left unexplained by this radial model.

Both routes fold the corrected hoppings into a standard supercell Hamiltonian. Displacement rows follow the primitive cell origins in lexicographic order inside the supercell, then the primitive POSCAR atom order. Each run writes `tbbands.txt` and full-precision `bands.npz`. The latter includes `collinear_energy_eV[k,band,spin]` when comparing paired seeds. Subtract equilibrium energies from displaced energies at matching k, spin and sorted rank to evaluate displacement-induced shifts. Each comparison also produces a two-panel `bands.png`, `comparison.csv` and a per-spin `summary.json`.

### Compare displacement-induced band shifts

```bash
"$PY" "$TUTORIAL/band_shifts.py" "$P/native"
```

Open `$P/native/band_shifts.csv` and filter by displacement case, route, spin and band. Plot `dft_shift_meV` and `model_shift_meV` against `k_index` to compare the shifts along the path. Each shift is the displaced energy minus the equilibrium energy for the same spin and sorted band rank. The script checks the fractional k coordinates at each path index, preserving repeated visits to the same momentum. At a crossing, the orbital character of a given rank can change. The signed `shift_error_meV` is the model shift minus the DFT shift.
