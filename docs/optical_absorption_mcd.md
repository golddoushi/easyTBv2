# Optical absorption / MCD driver

Run from the repository root. The material, Wannier construction and Fermi
level come from spinHallCondInput.py; ordinary IFT and Bloch runs are unchanged.
The driver overrides the active includeSOCFromSOI magnetization angles.
If replacing that model-construction route, update the angle hook accordingly.

Example (one 96-core node):
```bash
    python3 -u opticalAbsorptionInput.py --both-poles --grid 81 81 1 --workers 96 --emin 0.5 --emax 2.7 --estep 0.01 --field 0.005 --output mcalc/MnBi2Te4/MCD
```
Quick two-energy run: replace the range options with --omega 0.75 2.4.
Single orientation: omit --both-poles and supply --theta 5 --phi 0 (degrees).
Use a fresh output directory; existing configurations are protected.

Each orientation has config.json, optical_absorption.npz and absorption_f0.txt
(one text file per Fermi level). Import the tab/whitespace-separated text into
Origin with photon_eV as X. The header names all columns. Complex full tensors
are retained in NPZ. Both-poles mode additionally writes magnetic_MCD_f0.txt.
The initial plus_z and minus_z calculations run sequentially, each distributing
BZ submeshes over the requested worker pool. This is single-node multiprocessing.

Gplus/Gminus are dissipative SHEET conductances (S), not absorptances.
The stored conductivity has drive,current axes; postprocessing transposes them.
Sheet normalization multiplies volume conductivity by Vcell/area in metres.
Power uses the local waveform E(t)=E0 Re[epsilon exp(-i omega t)], with
normalized epsilon=(x +/- i y)/sqrt(2): P/A=E0_SI^2 G/2 (W/m^2).
The W/m^3 columns divide by the supercell height and are vacuum dependent;
use sheet power for monolayer comparisons. E0 is in V/angstrom and the circular
field magnitude is E0/sqrt(2). These Jones labels are not assigned manuscript
sigma helicity names automatically.

MCD_ratio=(Gplus-Gminus)/(Gplus+Gminus); MCD_percent=100*MCD_ratio.
Near-zero denominators are NaN. Magnetic-odd deltaG is half the difference
between deltaG(+z) and deltaG(-z); the even part is also exported as a check.
No incident-light absorptance, reflection/transmission or substrate local-field
correction is computed. A dielectric environment must be specified for those.
These are linear-response absorbed powers, not a thermal switching simulation.

Check mesh/broadening convergence, nonnegative circular dissipative response,
and magnetic reversal consistency. The printed minimum eigenvalue of the
Hermitian dissipative sheet tensor is a passivity diagnostic; a significant
negative value needs investigation. The amplitude only scales power, not the
linear conductivity or normalized MCD. Model fingerprints and settings are saved.
