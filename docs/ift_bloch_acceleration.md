# Full length-gauge Bloch-acceleration optical torque

## What is implemented

`calculator.Grid.InverseFaradayTorque_BlochAcceleration_TDSE` (also exported
with the requested `IInverse...` spelling) and
`task.solveIFTorque_BlochAcceleration_TDSE` propagate the **full** density matrix.
The numerical kernel is `solve_torque_bloch_acceleration` in
`calculator/response_contractions.py`.

For electron charge -e, with e>0 and interaction +e E.r:

    hbar dk/dt = -e E(t)
    hbar d rho/dt = -i [H0(k)+e E(t).A(k),rho]
                   -eta [rho-f_FD(H0(k))].

The characteristic equation is exactly the full LG equation
`hbar partial_t rho = -i[H0,rho] + e E.(partial_k rho-i[A,rho]) - eta(rho-F)`.
The complete Wannier position matrix `AA_R_W`, including its diagonal elements,
is Fourier interpolated. H, A, the equilibrium target, and the exchange torque
are evaluated at displaced k. There is no Taylor expansion in field amplitude
or k displacement. Spin exchange torque is the same `-i[mu_S,H_XC]` as LG_DM.

Scope: full orthogonal Wannier basis; unprojected spin exchange torque; scalar
CRTA; finite positive electronic kBT. Orbital torque, band truncation,
nonorthogonal bases, SERTA, and mesh-coupled collisions are not supported.
Use `finiteTemperatureOccupations=True` for the LG_DM comparison.

Each step uses the midpoint Hamiltonian, exact unitary propagation by Hermitian
diagonalization, and symmetric exact CRTA relaxation. This is **second-order**
in time, not RK4. It preserves Hermiticity and occupation bounds in exact
arithmetic without density-matrix renormalization. Stability does not establish
accuracy: halve dt, extend the time window, and converge the BZ mesh.
The momentum shift integrates the specified electric field using Simpson
quadrature; it is not obtained by attaching an envelope to a monochromatic A.

## Field convention

    E(t) = E0 * exp[-2 ln(2) ((t-center)/fwhm)^2]
                * Re[epsilon exp(-i omega (t-center)/hbar)].

- E0 in V/angstrom, photon energy omega in eV, time in fs.
- epsilon is normalized to unit complex norm.
- `xy+` means epsilon=(1,+i,0)/sqrt(2); `xy-` means its conjugate.
  These names specify the Jones vector, not the manuscript's helicity labels.
- For linear polarization E0 is the peak field. For circular polarization the
  field magnitude at the envelope peak is E0/sqrt(2).
- fwhm is the **intensity** FWHM. `--cw` removes the envelope.
- Positive-frequency amplitude is E0*epsilon/2. Do not equate E0 to the legacy
  perturbative TDSE's positive-frequency amplitude parameter.

Both E and -E are propagated. `torque_even=(deltaT(E)+deltaT(-E))/2` removes
odd orders, but retains fourth and higher even orders. deltaT subtracts the
initial zero-field equilibrium torque. No cycle average is applied to traces.
Raw torque unit: mu_B eV per cell. Impulse: mu_B eV fs per cell.
These outputs have **not** received the LLG reaction minus or division by hbar.

## Running with the existing model setup

`blochAccelerationInput.py` reuses the active model construction, magnetization,
and Fermi levels in `spinHallCondInput.py`. Ordinary execution of that original
script is unchanged. Edit its model setup to switch from FeCl2 to MnBi2Te4.
The new driver controls its own photon energies and mesh.

Start with a weak-field continuous-wave comparison:

```sh
python blochAccelerationInput.py --cw --benchmark-lg --start 0 --end 250 --dt 0.1 --fields 0.001 0.002 --omega 0.75 --grid 12 12 1 --workers 1 --output mcalc/FeCl2/bloch_cw_dt01
```

Repeat at `--dt 0.05` in a different output folder. The last five complete
optical cycles are averaged (change `--average-cycles`). Ensure transients have
decayed before that window. The benchmark compares

    4 <torque_even> / E0^2  with  sum_ab epsilon_a* chi_LG_DM,ab epsilon_b.

A moving finite k mesh and a fixed finite k mesh need not yield identical
quadrature errors; converge the k mesh as well as time. Relative errors are
ill-conditioned when the reference torque is nearly zero.

For the finite-pulse amplitude scan, after numerical convergence checks:

```sh
python blochAccelerationInput.py --fields 0.01 0.02 0.04 0.06 0.08 --omega 0.75 --fwhm 50 --start -150 --end 250 --dt 0.1 --grid 24 24 1 --workers 96 --output mcalc/MnBi2Te4/bloch_pulse
```

This command uses whichever model is configured in `spinHallCondInput.py`;
**the output folder does not select the material**. The quoted meshes and time
steps are starting points, not validated production settings. A 96-worker run
can require substantial memory because every worker owns a submesh density
matrix and diagonalization workspaces. Start with a small worker count, measure
memory/runtime, then scale. The existing BZGridTask process pool distributes
submeshes on one node; this driver does not implement multi-node MPI.

All selected fields run sequentially, each parallelizing over k submeshes.
Use a fresh output directory for every run; existing runs are not overwritten
or resumed. A finite-field run is much more expensive than one LG_DM evaluation.

## Outputs and Origin

- `config.json`: drive and run settings.
- `E*.npz`: torque arrays `(nfermi,nomega,ntime,3)`, even/odd parts, impulse,
  fields, k shifts, and Hermiticity residual. The initial time has zero response.
- `E*_f*_w*.txt`: time, raw torque xyz, even torque xyz, even torque/E0^2 xyz.
- `summary.txt`: field, Fermi index, photon energy, impulse xyz, impulse/E0^2 xyz.
  CW runs additionally contain `4*mean_even/E0^2`; `--benchmark-lg` adds the
  LG_DM reference and relative vector error. All text files can be imported
  directly into Origin; their first line names the columns.

Compare the pulse-integrated even torque/E0^2 between amplitudes. Also examine
waveforms and time-window convergence. For bandwidth effects compare against a
spectrally weighted LG prediction, not just chi at the central photon energy.
A single-pulse result does not establish heating, long-pulse-train recovery,
or lattice-temperature rise. CRTA relaxes to a prescribed bath.

## Direct task use

Use `BZGridTask(model, solveIFTorque_BlochAcceleration_TDSE, args=..., BZSymm=False, ...)`.
Supply the usual `fermi`, `omega`, CRTA settings plus `times_fs`, `E0`,
`polarization`, `pulse_fwhm_fs`, `pulse_center_fs`, and `phase_pair`.
Average `torque`, `torque_even`, `torque_odd`, and `impulse` over `task.results`
(as the new driver does). There is deliberately no `sigma` output: a finite-field
trace is not a rank-three susceptibility and must not enter `outputIFTcoeffs`.

## Validation performed locally

Eight relevant tests pass: weak-field quadratic scaling, finite-field departure
from quadratic response, time refinement, circular polarization contraction,
dispersive-band transport, k-dependent basis covariance, zero drive, real-space
alias accumulation, and existing FD/LG derivative regression checks (several
checks share a test method).

A real FeCl2 CW run used 30 Wannier orbitals, an actual 11x11x1 mesh,
E0=0.001 V/angstrom, 0.75 eV, xy+ polarization, eta=0.06582 eV,
kBT=0.026 eV, 0--120 fs, and the final five cycles for averaging:

| dt (fs) | Relative torque-vector difference from full LG_DM |
|---|---|
| 0.15 | 0.2131% |
| 0.075 | 0.1335% |

Maximum Hermiticity residuals were 4.74e-15 and 1.04e-14, respectively.
The remaining difference can include finite k-mesh quadrature, finite time,
and finite-field effects; these two runs do not establish production convergence.
Output is in `mcalc/FeCl2/bloch_validation_cw` and
`mcalc/FeCl2/bloch_validation_cw_dt0075`. The first run predates the driver's
mesh-size guard: its requested grid was 1x1x1, but BZGridTask actually selected
11x11x1, as its log shows. Reproduce its actual mesh with `--grid 11 11 1`.
A separate two-worker 24x24x1 short-pulse smoke test verified multiprocessing
and file export; its very short time window is not a physical pulse calculation.

## Electronic diagnostics (enabled automatically)

New runs also export `E*_f*_w*_diagnostics.txt` and `_diagnostics_minus.txt`
for the +E and -E propagations, respectively. Columns are time in fs,
electron number per cell, its change from t=0, field-free electronic energy
in eV/cell, and its change from t=0. The energy is the BZ average of
Tr[rho(t) H0(k(t))], excluding the explicit E.A interaction. It is not heat,
absorbed work, or a lattice temperature. A change in number makes absolute
energy changes dependent on the Hamiltonian energy zero; inspect both together.

`E*_f*_w*_populations.txt` (and `_minus.txt`) contains time followed by
BZ-averaged diagonal occupations in the **initial band basis**, one column
per energy-ordered initial band. These are not instantaneous H0(k(t)) band
populations or eigenvalues of rho. They sum to the reported electron number.
Each occupation should remain between zero and one within numerical error;
these bounds alone do not prove positive semidefiniteness of the full rho.
Near degeneracies, individual band populations depend on the initial basis;
sums over the corresponding band group are more meaningful.

All quantities are also stored in NPZ as `electron_number`,
`electron_number_change`, `electronic_energy`, `electronic_energy_change`,
and `initial_band_populations`, plus their `_minus` counterparts. Axes are
(Fermi, photon energy, time), with a final band axis for populations.
The BZ reduction averages submeshes in the same way as the torque.
No full density-matrix history is saved. The energy and number contractions
are cheap; population projection adds matrix work but no per-step eigensolve.

Zero-field number and energy changes should vanish. With driving and CRTA,
energy is not conserved, and the fixed-chemical-potential relaxation used here
is not a number-conserving collision operator. Individual k trajectories need
not conserve electron number. BZ-integrated drift can also reflect mesh
quadrature and time integration; diagnose it by refinement rather than forcing
trace normalization. Diagnostics cannot be reconstructed from old torque-only
files; they are available for new runs with unchanged command syntax.
