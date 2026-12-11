# Collinear bcc Fe with Cartesian EPC: displaced bands and optical exchange torque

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

See `vasp-patches/VASP_660_MAGNETIC.md` for the exporter contract. Apply the patches once. The Fe band test uses collinear spins with SOC disabled. The section 3 Wannier INCAR also sets `LWRITE_SOI=T`. This exports the PAW SOC matrix elements from the collinear wavefunctions for the torque calculations in sections 9–10.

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

# Path of epc potential, which will be filled in subsequent sections
export EPC="$WORK/epc"
export WANNIER="$WORK/wannier"
export PHONONS="$WORK/potential/phelel_params.hdf5"
export IFT="$WORK/ift"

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
| `scf_supercells/{base,L+0.0025,L+0.005,L+0.010,L+0.100,L+0.150}/` | Two-atom SCFs and Cartesian displacement files in Å |
| `bands/supercells/{base,L+0.0025,L+0.005,L+0.010,L+0.100,L+0.150}/` | Fixed-density DFT path inputs for the same six geometries |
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
cd "$WORK/scf"
ln -s "$POTCAR" POTCAR
ln -s ../POSCAR.primitive ./POSCAR
ln -s ../KPOINTS.primitive ./KPOINTS
mpirun -np 48 "$VASP" > run.out 2>&1
tail -1 "$WORK/scf/OSZICAR"
```

Inputs are POSCAR, POTCAR, INCAR, and KPOINTS. Important INCAR values are `ENCUT=550`, `PREC=Accurate`, `ISPIN=2`, `MAGMOM=3`, `NBANDS=20`, `ISYM=-1`, `LREAL=F`, `ISMEAR=1`, `SIGMA=0.026`, `EDIFF=1e-8`, and `LMAXMIX=4`.

Checkpoint: the completed reference OSZICAR ends with `1 F= -.81686284E+01 E0= -.81686543E+01  d E =0.776737E-04  mag=     2.0609`. Inspect electronic convergence as well as this final line. Preserve CHGCAR for the fixed-charge Wannier step.

## 3. Generate and check both equilibrium Wannier frames

```bash
ln -s "$WORK/scf/CHGCAR" "$WORK/wannier/CHGCAR"
cd "$WORK/wannier"
ln -s "$POTCAR" POTCAR
ln -s ../POSCAR.primitive ./POSCAR
ln -s ../KPOINTS.primitive ./KPOINTS
mpirun -np 48 "$VASP" > run.out 2>&1
mpirun -np 16 "$W90" wannier90.1 > wannier_up.out 2>&1
mpirun -np 16 "$W90" wannier90.2 > wannier_down.out 2>&1
```

This VASP run uses `ICHARG=11`, `ALGO=Exact`, `ISTART=0`, `NELM=1`, `LWAVE=T`, `LWANNIER90=T`, `LWRITE_SOI=T`, and `NUM_WANN=9`. VASP generates the two `.win` files. Each spin has 30 source bands and nine projected orbitals, `Fe:s;p;d`. The embedded Wannier settings are:

```text
num_iter=0
dis_num_iter=200
write_hr=T
begin projections
Fe:s;p;d
end projections
dis_froz_max=10
dis_win_max =60
```

Here `num_iter=0` retains the projection-derived frame after disentanglement. It is intentional in this benchmark. A later localization or disentanglement change requires a new EPC export in the resulting frame.

Keep `WAVECAR`, both `.chk` and `.eig` files, both `_hr.dat` and `_wsvec.dat` files, and their numbered seeds. The Wannier mesh and export mesh must agree, including k-point order. Do not rename an up-spin checkpoint to a scalar seed or exchange the two spin files. The `_soi.dat` is used for ad hoc soc.

### Verify the Wannier bands along the primitive-cell path

Confirm both numbered seeds contain 30 bands, nine Wannier functions, the 8³ mesh and the 80 eV outer window. Then run a fixed-density path calculation using the converged primitive CHGCAR. Its INCAR sets `ICHARG=11`, `ISTART=0` and `ALGO=Exact`; the path uses different k points from the SCF, so it starts fresh wavefunctions.

```bash
grep -iE 'num_bands|num_wann|mp_grid|dis_win_max|dis_froz_max' "$WORK/wannier/"wannier90.{1,2}.win
cd "$WORK/bands/primitive_cell"
ln -s "$WORK/scf/CHGCAR" CHGCAR
ln -s "$POTCAR" POTCAR
ln -s ../../POSCAR.primitive POSCAR
mpirun -np 48 "$VASP" > run.out 2>&1
"$PY" "$REPO/inputBand.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" \
    --kpoints "$PWD/KPOINTS" --eigenval "$PWD/EIGENVAL" --compare --compare-max-ev 10 --subdir "$PWD/inputBand"
```

Open `inputBand/bands.png` and `inputBand/comparison.csv` for the spin-resolved comparison. The CSV contains all nine ranks per spin at each momentum. The summary selects ranks for which both energies are at most 10 eV on the VASP energy scale. On the December 6 run the RMS errors were 5.73 and 6.70 meV for up and down, with maxima of 107.18 and 47.08 meV.

## 4. Obtain the magnetic displacement potential
The installed phelel version is `0.13.4.dev47+g02222f535`. Its CLI was checked directly. It generates the archived displacement geometries with:

```bash
cd "$WORK/potential"
test ! -e phelel_params.hdf5
"$PHELEL" -d --dim 0 2 2 2 0 2 2 2 0 --pm --amplitude 0.03 \
    -c ../POSCAR.primitive > generate.out 2>&1

mkdir -p perfect disp-001 disp-002
cp SPOSCAR perfect/POSCAR
cp POSCAR-001 disp-001/POSCAR
cp POSCAR-002 disp-002/POSCAR
for directory in perfect disp-001 disp-002; do
    cd "$WORK/potential/$directory"
    ln -s ../INCAR
    ln -s ../../KPOINTS.cubic KPOINTS
    ln -s "$POTCAR" POTCAR
    mpirun -np 96 "$VASP" > run.out 2>&1
    tail -1 "$WORK/potential/$directory/OSZICAR"
done
cd "$WORK/potential"
"$PHELEL" --cd perfect disp-001 disp-002 --fft-mesh 18 18 18 \
    > collect.out 2>&1
test -s phelel_params.hdf5
```

The 16-atom producers have `ELPH_PREPARE=True`, `ISPIN=2`, `MAGMOM=16*3`, `NBANDS=320`, the same ENCUT/smearing/functional, `EDIFF=1e-7`, `NPAR=2`, and `KPAR=4`. Each producer must converge to the same magnetic branch. The stored perfect calculation reports total magnetization 32.6806 μB, or approximately 2 μB/Fe.

The YAML contains two displacements of the **first atom**, `(+0.03,0,0)` and `(-0.03,0,0)` Å. This derivative amplitude is distinct from the later alternating two-atom validation amplitudes. Keep the directory order `perfect`, then `disp-001`, then `disp-002`, matching the YAML. The collection process needs their `vaspout.h5` files, including local potentials, PAW data, and forces. It constructs the local and PAW displacement derivatives and the force constants.

The `18 18 18` target FFT mesh matches the primitive reference's **coarse** FFT mesh, not its `36 36 36` fine mesh. The resulting `dVdu` shape is `[2,1,3,93312,2]`, and `force_constants` has shape `[16,16,3,3]`.

The patched producer writes the scalar and magnetic components of the collinear total potential directly to `vaspout.h5`. phelel reads the three native output files. In vanilla VASP 6.6.0 the writer converts spin components using a reciprocal-space loop bound before gathering real-space planes. The writer patch uses the real-space loop for this dataset. [VASP potential convention](https://vasp.at/wiki/WRT_POTENTIAL)

## 5. Export the Cartesian EPC in each Wannier frame

```bash
cd "$EPC"
ln -s "$WORK/wannier/WAVECAR" "$WORK/scf/CHGCAR" "$PHONONS" .
ln -s "$POTCAR" POTCAR
ln -s ../POSCAR.primitive POSCAR
ln -s ../KPOINTS.primitive KPOINTS
ln -s ../KPOINTS.primitive KPOINTS_ELPH
for suffix in .chk .eig _hr.dat _wsvec.dat; do 
    ln -s "$WANNIER/wannier90.1$suffix"
    ln -s "$WANNIER/wannier90.2$suffix"
done
test ! -e wannelph.h5
mpirun -np 20 "$VASP" > run.out 2>&1
tail -1 OSZICAR
```

The prepared INCARs preserve the equilibrium WAVECAR using `ALGO=None`, `ISTART=1`, `ICHARG=11`, and `NELM=1`. They use `ELPH_RUN=T`, `ELPH_DRIVER=MELS`, `ELPH_MELS=wann`, `ELPH_MELS_KIND=ae`, `KPOINTS_OPT_MODE=2`, and all 20 bands. KPOINTS and KPOINTS_ELPH both specify the full 8×8×8 grid. The prepared 20-rank export uses `KPAR=1`, `NCORE=1`, `ELPH_KPAR=20`; changing the MPI rank count requires the exporter-compatible `ELPH_KPAR` setting. `ELPH_WF_CACHE_MB = 4096` is for larger memory budget, 
use this to counteract `wf cache` issue.

The unified schema is `potential-wannier/wannelph/2`. The root contains `nspin`. Each group (`spin_1`, `spin_2`) stores its checkpoint gauge, electronic energies, Cartesian vertex and completion marker. For scalar ISPIN=1 use the unnumbered seed `wannier90`; the file contains only `spin_1`. Each Cartesian tensor has shape `[512,512,1,3,9,9,2]`, units eV/Å, and completion marker `[512,512]`. The last axis stores real and imaginary parts. There is no additional factor of two for either spin.

`wannelph.h5` holds the general linear Cartesian vertex. It is not a pre-fitted SSH hopping table. The nearest-neighbor SSH model in this tutorial is an optional Python reduction of this vertex.

## 6. Run independent DFT on the displaced supercells and compare equilibrium and displaced supercell bands along the path

```bash
for case in base L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150; do
    mkdir -p "$WORK/scf_supercells/$case"
    cd "$WORK/scf_supercells/$case"
    ln -s ../INCAR
    ln -s ../../KPOINTS.supercell KPOINTS
    ln -s "$POTCAR" POTCAR
    ln -s ../../POSCAR.supercell.$case POSCAR
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
done
```

Use each prepared POSCAR with the Gamma-centered 6×12×12 KPOINTS. The INCAR uses `ISPIN=2`, `MAGMOM=2*3`, `NBANDS=40`, and the same numerical and physical settings as the primitive SCF. These are self-consistent electronic calculations at **fixed displaced positions**. 

The magnetic moment remains approximately 4 μB per two-atom cell. Preserve each case's CHGCAR for its own fixed-density path run in subsequent band structure interpolation.

```bash
P="$WORK/bands/supercells"
for case in base L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150; do
    mkdir -p "$P/$case"
    cd "$P/$case"
    ln -s "$WORK/scf_supercells/$case/CHGCAR"
    ln -s ../INCAR
    ln -s ../KPOINTS
    ln -s "$POTCAR" POTCAR
    ln -s ../../../POSCAR.supercell.$case POSCAR
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
done

# Fit each spin once, holding out the distortion wavevector.
"$PY" "$REPO/inputFitWannierEPC.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" \
    --cartesian-epc "$EPC" --exclude-q .5 0 0 --out "$P/native/ssh_fit"

band=("$PY" "$REPO/inputBand.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2"
      --kpoints "$P/KPOINTS" --supercell 2 1 1 --workers 16 --compare --compare-max-ev 10)
"${band[@]}" --eigenval "$P/base/EIGENVAL" --subdir "$P/native/base"
for case in L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150; do
    for route in cart ssh; do
        if [ "$route" = cart ]; then
            coupling=(--cartesian-epc "$EPC")
        else
            coupling=(--ssh-epc "$P/native/ssh_fit/epc.up_hr.dat" "$P/native/ssh_fit/epc.dn_hr.dat")
        fi
        "${band[@]}" "${coupling[@]}" --displacements "$WORK/u.supercell.$case" \
            --eigenval "$P/$case/EIGENVAL" --subdir "$P/native/$case/$route"
    done
done
```

The Cartesian calculation reads the unified `wannelph.h5`, contracts the prescribed Cartesian displacements (Å) at the commensurate supercell phonon momenta, and Fourier-interpolates the electronic momentum. The static calculation uses the equilibrium `.win`, `.chk`, `.eig` and POSCAR. Each fitted SSH file contains real radial derivatives in eV/Å, and primitive bond translations in the orbital order of its corresponding seed. The fit uses the nearest shell for each ordered primitive atom pair. For bcc Fe this gives eight directed nearest neighbours. Its printed relative residual measures the fraction of the training vertex left unexplained by this radial model.

Both routes fold the corrected hoppings into a standard supercell Hamiltonian. Displacement rows follow the primitive cell origins in lexicographic order inside the supercell, then the primitive POSCAR atom order. Each run writes `tbbands.txt` and full-precision `bands.npz`. The latter includes `collinear_energy_eV[k,band,spin]` when comparing paired seeds. Subtract equilibrium energies from displaced energies at matching k, spin and sorted rank to evaluate displacement-induced shifts. Each comparison also produces a two-panel `bands.png`, `comparison.csv` and a per-spin `summary.json`.

### Compare displacement-induced band shifts

```bash
"$PY" "$TUTORIAL/band_shifts.py" "$P/native" --case L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150 --routes cart ssh --energy-window 5.97 7.97
```

`band_shifts.svg` plots direct DFT shifts against each EPC prediction, with a shared scale and a dashed equality line. To select states for the figure, append e.g. `--energy-window 5 8` (inclusive equilibrium `dft0_energy_eV`, on the energy scale of the input comparison). The default includes every available band. The CSV always includes all rows.

Open `$P/native/band_shifts.csv` and filter by displacement case, route, spin and band. Plot `dft_shift_meV` and `model_shift_meV` against `k_index` to compare the shifts along the path. Each shift is the displaced energy minus the equilibrium energy for the same spin and sorted band rank. The script checks the fractional k coordinates at each path index, preserving repeated visits to the same momentum. At a crossing, the orbital character of a given rank can change. The signed `shift_error_meV` is the model shift minus the DFT shift.

## 7. Compute the optical exchange torque from independent DFT and Wannier calculations

Use the one-Fe primitive cell and the six **2×1×1** geometries from section 6. In each displaced cell the two Fe atoms move in opposite directions along Cartesian [011]. The case label gives the displacement magnitude of **each** Fe in Å. The 0.100 and 0.150 Å cases test the linear EPC model at amplitudes comparable to large individual ZG displacements. Both use the same single displacement pattern as the smaller cases. For this calculation the magnetization lies along Cartesian +z.

Use the primitive Wannier data from section 3. For each two-atom cell, solve for the collinear Bloch states at its converged charge density and project them onto the same Fe `s;p;d` shells, enabling `LWRITE_SOI=T` and runs fixed-charge VASP and Wannier90. Its supercell INCAR requests 40 DFT bands and 18 Wannier orbitals per spin, a 6×12×12 mesh, and the energy windows in section 3. Keep `LSORBIT` off in VASP. The Python model adds the projected SOC once.

```bash
for case in base L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150; do
    mkdir -p "$WORK/wannier_supercells/$case"
    cd "$WORK/wannier_supercells/$case"
    ln -s ../INCAR
    ln -s ../../KPOINTS.supercell KPOINTS
    ln -s "$POTCAR" POTCAR
    ln -s ../../POSCAR.supercell.$case POSCAR
    ln -s "$WORK/scf_supercells/$case/CHGCAR"
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
    mpirun -np 48 "$W90" wannier90.1 > wannier_up.out 2>&1
    mpirun -np 48 "$W90" wannier90.2 > wannier_down.out 2>&1
done
```

Each seed supplies `.win`, `.chk`, `.eig` and `.mmn`. The overlaps determine the length-gauge position matrix. Both seeds and `wannier90.soi` must refer to the same ordered collinear Bloch states. For each geometry the exchange estimate pairs the same projected spatial orbitals across the two spin channels and forms ±(H↑−H↓)/2 at every lattice translation before SOC. This assumes compatible up/down orbital gauges. The density-matrix solver uses the total Hamiltonian including SOC and measures the spin exchange torque.

```bash
EF=$(awk '/E-fermi/ {ef=$3} END {if (ef=="") exit 1; print ef}' "$WORK/scf/OUTCAR")
ift=("$PY" "$REPO/inputIFT.py" --fermi-energy "$EF" --mu 0 --omega 1.0 --eta 0.10 --workers 96)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"${ift[@]}" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" --soi "$WANNIER/wannier90.soi" \
    --grid 78 78 78 --subdir "$IFT/primitive"
for case in base L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150; do
    d="$WORK/wannier_supercells/$case"
    "${ift[@]}" --seeds "$d/wannier90.1" "$d/wannier90.2" --soi "$d/wannier90.soi" \
        --grid 39 78 78 --subdir "$IFT/supercell/$case"
done
```

This is a fixed-chemical-potential comparison at photon energy 1.0 eV and CRTA linewidth 0.10 eV. The primitive SCF gives μ = 6.8237 eV. Each run uses `solveIFTorque_LG_DM` with the full covariant derivative and Fermi–Dirac occupations at kBT = 0.026 eV. The 78³ primitive response grid and 39×78×78 supercell grid sample the same primitive momenta after folding. These integration meshes are independent of the 8³ and 4×8×8 DFT meshes used for Wannierization. Each output directory contains the complex tensor in `ift.npz` and `ift.csv`, with axes (chemical potential, photon energy, first field, second field, measured torque). The raw units are μB eV/(V/Å)² per modeled cell.

By default, `inputIFT.py` computes the total spin exchange torque. It evaluates six drive-index pairs and writes all nine, using χ(ba,c) = χ(ab,c)* for the rectified response. For a complex positive-frequency field amplitude E, contract the first drive index with E* and the second with E. This retains the imaginary off-diagonal terms that change sign under helicity reversal.

Add `--channel-resolved` to the same command to evaluate all nine pairs independently and also write the II, EI, IE and EE density-matrix contributions. I denotes a within-band-block contribution and E a between-block contribution. The first letter labels the second-order sector and the second labels the first-order sector. The NPZ adds `chi_IFT_II`, `chi_IFT_EI`, `chi_IFT_IE` and `chi_IFT_EE`. The CSV adds real and imaginary columns for each channel alongside the total.

## 8. Fold the primitive torque model and compare the displacement response

First fold the primitive Hamiltonian, SOC and position operator into the equilibrium two-Fe cell. Then add the section 5 spin-resolved Cartesian EPC at each of the same five displacements. Both steps use `setDisplacedSupercell`. For a displacement, the model updates the collinear hoppings, the exchange splitting derived from them, and the diagonal position elements that follow the host ions. The equilibrium SOC and the remaining position matrix elements are held fixed. The independent DFT route in section 7 recomputes these quantities for each geometry.

```bash
folded=("${ift[@]}" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" --soi "$WANNIER/wannier90.soi"
        --supercell 2 1 1 --grid 39 78 78 --fft-grid 13 13 13)
"${folded[@]}" --subdir "$IFT/supercell/cart/base"
for case in L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150; do
    "${folded[@]}" --cartesian-epc "$WORK/epc/wannelph.h5" \
        --displacements "$WORK/u.supercell.$case" --subdir "$IFT/supercell/cart/$case"
done
"$PY" "$TUTORIAL/compare_ift.py" "$IFT" --natoms 2 --out supercell --cases base L+0.0025 L+0.005 L+0.010 L+0.100 L+0.150
```

Open `ift_comparison.csv` for the real and imaginary parts of all 27 Cartesian components **per Fe**. The comparison divides each two-atom tensor by two. For each route the displacement shift is Δχ(u) = χ(u) − χ(base). The signed component error is Δχ(Cartesian) − Δχ(direct). In `ift_norms.csv`, the error is the Frobenius norm of the complex tensor difference, and the relative error divides it by the norm of the specified reference tensor. This weights all components together, including ones that change sign.

Without a batch cap, `--fft-grid` sets the FFT tile explicitly and omitting it selects the tile automatically. Supplying `--k-batch-size` takes precedence over both choices.

## 9. Compare thermal special displacements in a 16-atom cubic Fe supercell

Use two repetitions along each **conventional cubic** axis. With the primitive lattice rows in section 1, the supercell matrix has rows `(0,2,2)`, `(2,0,2)`, and `(2,2,0)`. Its determinant is 16 and its lattice is a cube of side 5.48185228 Å. Use this same matrix in the phonon and electronic commands.

### Generate the phonons and frozen geometries

Section 4 already produced the harmonic force constants from the finite-displacement DFT forces. Use the matching displacement YAML for its lattice, atom order and masses, and read the force constants from the phelel HDF5 file. Install phonopy in the Python environment selected by `PY`. The phonopy CLI commands below assume its executables are on `PATH`.

```bash
cell=(0 2 2  2 0 2  2 2 0)
"$PY" "$REPO/inputZGDisp.py" --yaml "$WORK/potential/phelel_disp.yaml" \
    --phelel "$PHONONS" --supercell "${cell[@]}" --temperatures 0 150 300 \
    --save-phonopy --out "$WORK/scf_ZG"
cd "$WORK/scf_ZG"
phonopy-load phonopy_fc.yaml --band '0 0 0  .5 -.5 .5  0 0 .5  0 0 0  .25 .25 .25   .5 -.5 .5  .25 .25 .25  0 0 .5' \
    --band-points 51 --band-labels 'G H N G P H P N'
MPLBACKEND=Agg phonopy-bandplot -o phonon_dispersion.pdf band.yaml
```

`phonon_dispersion.pdf` shows the primitive bcc Γ–H–N–Γ–P-H-P-N dispersion. `phonon_mesh.csv` lists the frequencies at the 16 primitive wavevectors commensurate with the cubic snapshot. Removing the three rigid Γ translations leaves 45 real normal modes, spanning 6.1951–11.4790 THz in this calculation. The generator pairs conjugate waves, orders the real modes by frequency, fixes their signs and gives them alternating signed harmonic root-mean-square amplitudes. The temperature dependence of each mode variance is proportional to `coth(ℏω / 2kBT) / ω`. This is a deterministic one-shot special displacement. Mode choices within degenerate subspaces can change a finite-cell snapshot. [Zacharias and Giustino](https://doi.org/10.1103/PhysRevB.94.075125) · [VASP special-displacement sampling](https://vasp.at/wiki/Electron-phonon_interactions_from_Monte-Carlo_sampling)

The generator writes a VASP `POSCAR` and a Cartesian `u.dat` in Å for each geometry. `base` is the ideal lattice. `T0K` includes zero-point motion. The reference RMS atomic displacements, defined as the square root of the mean squared **vector length**, are 0.05922 Å at 0 K, 0.06597 Å at 150 K and 0.08300 Å at 300 K.

### Compute direct DFT and native Cartesian EPC bands

```bash
# scf
for case in base T0K T150K T300K; do
    cd "$WORK/scf_ZG/$case"
    ln -s ../INCAR
    ln -s ../../KPOINTS.cubic KPOINTS
    ln -s "$POTCAR" POTCAR
    mpirun -np 96 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
done

# band
P="$WORK/bands/ZG"
for case in base T0K T150K T300K; do
    mkdir -p "$P/$case"
    cd "$P/$case"
    ln -s "$WORK/scf_ZG/$case/CHGCAR"
    ln -s ../INCAR ../KPOINTS .
    ln -s "$POTCAR" POTCAR
    ln -s "$WORK/scf_ZG/$case/POSCAR" POSCAR
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
done

band=("$PY" "$REPO/inputBand.py" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2"
      --kpoints "$P/KPOINTS" --supercell "${cell[@]}" --workers 16 --compare --compare-max-ev 10)
"${band[@]}" --eigenval "$P/base/EIGENVAL" --subdir "$P/native/base"
for case in T0K T150K T300K; do
    "${band[@]}" --cartesian-epc "$EPC" --displacements "$WORK/scf_ZG/$case/u.dat" \
        --eigenval "$P/$case/EIGENVAL" --subdir "$P/native/$case/cart"
done

"$PY" "$TUTORIAL/band_shifts.py" "$P/native" --case T0K T150K T300K --routes cart  --energy-window 5.97 7.97
```

This benchmark compares identical frozen geometries. It samples the effect of harmonic motion on folded eigenvalues using one configuration per temperature. The native Hamiltonian contains the linear Cartesian displacement vertex. The self-consistent DFT spectrum also includes higher-order potential changes and the magnetic response to each geometry. A thermal average, convergence with cell size and tracking a primitive band through a crossing each require additional checks.

## 10. Compare optical exchange torque in the 16-Fe thermal snapshots

Use the four section 8 geometries: the ideal cubic cell `base`, the zero-point snapshot `T0K`, and the `T150K` and `T300K` special displacements. The temperatures determine the ionic displacements. Keep the electronic occupations, chemical potential, linewidth, photon energy and magnetization fixed as in section 9. Each result is a frozen-geometry susceptibility for one snapshot.

### Independent DFT–Wannier route

```bash
for case in base T0K T150K T300K; do
    mkdir -p "$WORK/wannier_ZG/$case"
    cd "$WORK/wannier_ZG/$case"
    ln -s ../INCAR
    ln -s ../../KPOINTS.cubic KPOINTS
    ln -s "$POTCAR" POTCAR
    ln -s $WORK/scf_ZG/$case/POSCAR $WORK/scf_ZG/$case/CHGCAR .
    mpirun -np 48 "$VASP" > run.out 2>&1
    tail -1 OSZICAR
    mpirun -np 48 "$W90" wannier90.1 > wannier_up.out 2>&1
    mpirun -np 48 "$W90" wannier90.2 > wannier_down.out 2>&1
done
```

These run fixed-density VASP with `LWRITE_SOI=T` on a complete Γ-centered cubic 6^3 Wannier mesh. The section 8 list of weighted SCF and zero-weight path points serves a different purpose. Each spin has 320 Bloch bands and 144 projected Fe orbitals, with the frozen and outer window ceilings of 10 and 60 eV from section 3. The helper uses blocked Davidson diagonalization (`ALGO=Normal`, `KPAR=4`, 32 MPI ranks) to limit memory use at this size. Both checkpoints, their MMN overlaps and the geometry-specific SOI file are preserved.

### Integrate and compare both torque tensors

Use the primitive SOC-enabled seeds selected as section 9 and the same Cartesian displacements and supercell matrix as in section 8. The example uses a cubic 21³ response mesh for both routes. A denser response mesh can be tested by increasing `--grid` for both routes.

The example uses `--grid 21 21 21 --k-batch-size 27` for both routes. The solver chooses a 3×3×3 FFT tile from the integration grid and the cap alone, covering all 9,261 momenta in 343 equal batches. Each worker prepares the Fourier matrices, diagonalizes and evaluates the IFT for one batch at a time. The cap also applies with `--channel-resolved`. The log reports the actual batch size, which can be smaller than the cap to divide the integration grid exactly. Smaller batches repeat the real-space Fourier sums for more offsets. Tune `--workers` separately for the available memory and CPU cores.

```bash
cell=(0 2 2  2 0 2  2 2 0)
EF=$(awk '/E-fermi/ {ef=$3} END {if (ef=="") exit 1; print ef}' "$WORK/scf/OUTCAR")
run16=("$PY" "$REPO/inputIFT.py" --fermi-energy "$EF" --omega 1 --eta .1
       --grid 21 21 21 --k-batch-size 27 --workers 96)
for case in base T0K T150K T300K; do
    # Direct route
    d="$WORK/wannier_ZG/$case"
    "${run16[@]}" --seeds "$d/wannier90.1" "$d/wannier90.2" --soi "$d/wannier90.soi" \
        --subdir "$IFT/ZG/$case"
    
    # EPC route
    coupling=()
    if [[ "$case" != base ]]; then
        coupling=(--cartesian-epc "$WORK/epc/wannelph.h5" --displacements "$WORK/scf_ZG/$case/u.dat")
    fi
    "${run16[@]}" --seeds "$WANNIER/wannier90.1" "$WANNIER/wannier90.2" --soi "$WANNIER/wannier90.soi" \
        --supercell "${cell[@]}" "${coupling[@]}" --subdir "$IFT/ZG/cart/$case"
done
"$PY" "$TUTORIAL/compare_ift.py" "$IFT" --natoms 16 --out ZG --zg --cases base T0K T150K T300K
```

`ift_comparison.csv` contains all 27 complex tensor components per Fe and the shifts from each route's own ideal lattice. `ift_scatter.svg` plots both routes against each other. In `ift_norms.csv`, `total` compares the snapshot tensors, `shift` compares their changes from `base`, and `heating_from_T0K` compares the further changes from the zero-point snapshot. The direct route updates the charge density, SOC and optical matrix elements separately at each geometry. The Cartesian route applies the linear displacement vertex, carries the orbital centers with their host ions, and retains the other equilibrium optical matrix elements and SOC.
