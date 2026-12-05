# Optical exchange torque of a frozen SSH chain

Run from the repository root with the `mcalc/chain_2sites` fixture. The following calculation uses two primitive cells. Both A sites stay fixed. The B sites move along the chain by (+u) and (−u).

Each supplied file contains four Cartesian displacement rows in Å, ordered A0, B0, A1, B1. For a primitive-cell calculation use two rows and `--supercell 1 1 1`.

```bash
T=docs/tutorial_chain_frozen_ift
OUT="$PWD/mcalc/chain_2sites/file_sweep"
for u in 0.000 0.001 0.030 0.100; do
    for route in geometry linear quadratic full; do
        g=0; K=0
        case "$route" in linear|full) g=1;; esac
        case "$route" in quadratic|full) K=1;; esac
        python inputIFT.py --model chain_2sites --supercell 2 1 1 --displacements "$T/u_$u.dat" \
            --g "$g" --K "$K" --omega .8 1.047624759981515 1.3 --grid 256 1 1 \
            --workers 2 --subdir "$OUT/$u/ift/$route"
    done
done
python "$T/ift_shifts.py" "$OUT"
```

`setFrozenChain` starts from the equilibrium two-site Hamiltonian. Each hopping receives `g*alpha*s + K*beta*s²/2`, where `s` is the projected bond stretch in Å. Both dimensionless factors default to 1. The file `epc_hr.dat` supplies the intracell and intercell slopes (0.45 and 0.35 eV/Å), and `epc2_hr.dat` independently supplies the illustrative curvature (1 eV/Å² on both bonds). All four controls move the orbital centers and update the optical operators consistently. The fixture's exchange and Rashba matrix elements stay fixed.

The computation uses `BZGridTask` and `solveIFTorque_LG_DM` with the full covariant derivative, spin exchange torque and a constant linewidth of 0.06582 eV. The default chemical potential is at the model Fermi energy. The same entry accepts `--model configured` to run a model from `setModel()`, with a user-selected three-dimensional grid and no chain options.

The output directory is relative to the model directory unless an absolute path is supplied. The CSV lists the complex susceptibility for one geometry and coupling setting by chemical potential, photon energy, two drive directions and torque axis. The `chi_IFT` array in `ift.npz` uses the same axis order. Its units are μB eV/(V/Å)² per modeled cell. Divide by the number of primitive cells for results per primitive cell.

At fixed geometry the `geometry`, `linear`, `quadratic` and `full` routes use the coupling pairs (0,0), (g,0), (0,K) and (g,K). Take `linear − geometry` to isolate the effect of linear hopping modulation. Take `full − linear` to measure the additional effect of curvature when the linear coupling is already active. These are differences between susceptibility tensors.

The helper writes `ift_shifts.csv` with percentages for each displacement, chemical potential and photon energy. For x-polarized light at 1.047625 eV, the following percentages use the norm of the difference in the three-component real xx torque vector divided by the equilibrium vector norm.

| B displacement magnitude (Å) | Linear minus geometry | Full minus linear | Full minus equilibrium |
|---:|---:|---:|---:|
| 0 | 0% | 0% | 0% |
| 0.001 | 0.000355% | 0.000044% | 0.000313% |
| 0.030 | 0.320% | 0.039% | 0.282% |
| 0.100 | 3.575% | 0.394% | 3.196% |

Reversing this alternating pattern translates the periodic structure by one primitive cell, so its uniform torque is even in (u). The linear hopping vertex can therefore change the susceptibility at order (u^2), the same leading order as explicit bond curvature. The norm of the combined change can be smaller than the linear change because the vector corrections partially cancel. At 0.8 eV and 0.1 Å the corresponding linear and incremental curvature effects are 1.050% and 0.550%. These comparisons characterize specified frozen geometries. Temperature-dependent predictions would require displacements and weights from a phonon model.

## Does quadratic hopping matter more for band energies?

Use the same displacement files for the bands. Run from the same shell as above.

```bash
for u in 0.000 0.001 0.030 0.100; do
    for route in geometry linear quadratic full; do
        g=0; K=0
        case "$route" in linear|full) g=1;; esac
        case "$route" in quadratic|full) K=1;; esac
        python inputBand.py --model chain_2sites --supercell 2 1 1 --displacements "$T/u_$u.dat" \
            --g "$g" --K "$K" --kpoints "$T/KPOINTS" --workers 1 --subdir "$OUT/$u/$route"
    done
done
python "$T/band_shifts.py" "$OUT"
```

The helper reads the saved band energies and writes `$OUT/band_shifts.csv`. The table averages squared energy changes over all eight sorted spinful ranks and 256 equally weighted momenta in the doubled cell. The geometry-only spectrum coincides with equilibrium at every sampled momentum. Sorted ranks describe folded energies and can exchange orbital character near crossings.

| B displacement (Å) | Linear minus geometry RMS (meV) | Full minus linear RMS (meV) | Full minus equilibrium RMS (meV) | Incremental K / linear |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | — |
| 0.001 | 0.01347 | 0.000677 | 0.01348 | 5.0% |
| 0.030 | 1.592 | 0.609 | 1.654 | 38.2% |
| 0.100 | 9.421 | 6.740 | 10.702 | 71.5% |

At 0.100 Å, the lowest rank has an RMS linear shift of 8.23 meV and an incremental curvature shift of 8.84 meV. The fourth rank gives 7.55 and 3.54 meV respectively. The quadratic hopping change is identical for stretches of opposite signs; with K = 1 eV/Å² it amounts to 5 meV on each active bond at this displacement. Dropping it misses a substantial part of the band shifts. The RMS columns need not add because the two changes can have different signs for each state.

Compare the same ratio of incremental K to linear effects for the real xx-drive torque vector at 0.100 Å. It is 52.4% at 0.8 eV, 11.0% at 1.047625 eV, and 16.7% at 1.3 eV, versus 71.5% for the band shifts. Torque weights optical transitions, occupations and torque matrix elements, whereas the band statistic weights every eigenenergy equally. The calculation supports weaker relative sensitivity of the torque at these frequencies, especially at 1.047625 eV. At 0.8 eV, discarding K still changes the predicted torque correction appreciably.
