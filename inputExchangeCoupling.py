"""Compute pair exchange tensors for a model from modelSetting.py."""
import argparse
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--subdir", default="exchange", help="Output directory relative to model directory, or absolute path")
    p.add_argument("--model", default="configured", help="configured or a setToymodel fixture name")
    p.add_argument("--atoms", "--iatoms", nargs="+", type=int, required=True, help="Zero-based magnetic atom indices")
    p.add_argument("--grid", nargs=3, type=int, default=(56, 56, 1), metavar=("NX", "NY", "NZ"), help="Mesh-grid for BZ sampling")
    p.add_argument("--pbc", nargs="*", type=int, choices=(0, 1, 2), default=(0, 1), help="Periodic route-search axes")
    p.add_argument("--max-range", type=int, default=6, help="Maximum translation index")
    p.add_argument("--cal-range", type=int, default=6, help="Number of distance shells")

    f = p.add_mutually_exclusive_group()
    f.add_argument("--fermi", type=float, nargs="+", help="Absolute Fermi energies in eV")
    f.add_argument("--mu", type=float, nargs="+", help="Offsets from model Fermi energy in eV")
    f.add_argument("--refine-fermi", action="store_true", help="Match rounded electron filling")

    p.add_argument("--kbt", type=float, default=0.026, help="Fermi refinement thermal energy in eV")
    p.add_argument("--eta", type=float, default=1e-4, help="Small imaginary frequency shifts in constructing retarded Gs")
    p.add_argument("--low-order", type=int, default=60, help="Minimum energy points for contour integration")
    p.add_argument("--high-order", type=int, default=80, help="Maximal energy points for contour integration")
    p.add_argument("--jcvg", type=float, default=-1e-4, help="Convergence criteria for contour integration")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers")
    p.add_argument("--omega-batch", type=int, default=1, help="Batch of omega points in parallel computing")
    p.add_argument("--mcsolver", action=argparse.BooleanOptionalAction, default=True, help="To output MCSolver's input file")
    p.add_argument("--offdiag", action=argparse.BooleanOptionalAction, default=True, help="Write anisotropic exchange to MCSolver")
    p.add_argument("--mae", type=float, nargs=3, default=(0., 0., 0.), help="DFT axis energies per cell in eV")
    p.add_argument("--fermi-index", type=int, default=0, help="Fermi index for constructing MCSolver input file")
    p.add_argument("--repetition", type=int, default=16, help="Supercell repetition used in MCSolver")
    p.add_argument("--temperature", nargs=3, default=(100, 500, 16), metavar=("MIN", "MAX", "N"), help="Tmin, Tmax, num. of T")
    p.add_argument("--field", nargs=3, default=(0, .1, 1), metavar=("MIN", "MAX", "N"), help="Hmin, Hmax, num. of H")
    p.add_argument("--sweeps", type=int, nargs=3, default=(40000, 80000, 0), metavar=("NT", "NP", "NM"), help="nsweeps for thermalize, nsweeps for production, nsteps in each sweep")
    p.add_argument("--model-type", choices=("Ising", "XY", "Heisenberg"), default="Heisenberg")
    p.add_argument("--algorithm", choices=("Metropolis", "Wolff"), default="Metropolis")
    p.add_argument("--spin", type=float, default=1., help="Atomic spin length in MCSolver, keep it unity to simulate the spin direction only")
    p.add_argument("--spin-states", type=int, nargs="+", choices=(-1, 1), help="Reference spin signs in --atoms order")
    a = p.parse_args(argv)
    if min(*a.grid, a.workers, a.omega_batch, a.cal_range, a.low_order, a.repetition) < 1 or a.max_range < 0 or a.high_order < a.low_order:
        p.error("Invalid mesh, route range, contour order, repetition or worker count")
    if len(set(a.atoms)) != len(a.atoms) or min(a.atoms) < 0 or len(set(a.pbc)) != len(a.pbc):
        p.error("Atom indices and periodic axes must be unique and nonnegative")
    if a.spin <= 0 or (a.spin_states and len(a.spin_states) != len(a.atoms)):
        p.error("Supply a positive spin and one reference sign per selected atom")
    if not 0 <= a.fermi_index < len(a.fermi or a.mu or [0]):
        p.error("Fermi index outside requested energies")
    try:
        scans = [(float(lo), float(hi), int(n)) for lo, hi, n in (a.temperature, a.field)]
    except ValueError:
        p.error("Scan arguments require MIN MAX and an integer count")
    if min(scan[2] for scan in scans) < 1:
        p.error("Scan counts must be positive")

    from modelSetting import setModel, setToymodel
    from calculator import ExchangeCoupling
    from fileio import writeJmatV2, writeMCSolverInputFile

    model, directory = setModel() if a.model == "configured" else setToymodel(a.model)
    if max(a.atoms) >= model.posinfo["tot ions"]:
        p.error("Magnetic atom index exceeds model size")
    grid = tuple(a.grid)
    energies = a.fermi or [model.fermi + shift for shift in (a.mu or [0.])]
    if a.refine_fermi:
        import numpy as np
        from auxiliary import solve_chemical_potential
        from task import BZGridTask, solveEnergy
        task = BZGridTask(model, solveEnergy, args={}, BZGrid=grid, BZSymm=False, mode="run", ncores=a.workers)
        bands = np.concatenate([r["energies"].reshape(-1, r["energies"].shape[-1]) for r in task.results])
        filling = np.rint(np.count_nonzero(bands <= model.fermi) / np.prod(grid))
        energies = [solve_chemical_potential(energies=bands, target_electrons_per_cell=filling,
                    number_kpoints=np.prod(grid), kBT=a.kbt)]
        del bands, task
    routes = model.classifyExchangeRoutes(sourceAtoms=a.atoms, pbc=a.pbc, maxRange=a.max_range, calRange=a.cal_range)
    if not routes:
        p.error("No exchange routes found for the selected atoms and translations")
    exchange = ExchangeCoupling(model=model, kgrid=grid, fermiList=energies, exchangeRoutes=routes,
               eta=a.eta, symmetricExchangeSign=1, lowOrder=a.low_order, highOrder=a.high_order,
               Jcvg=a.jcvg, verbose=True, greenFuncOmegaBatch=a.omega_batch, greenFuncNWorkers=a.workers)
    output = Path(directory) / a.subdir
    output.mkdir(parents=True, exist_ok=True)
    prefix = str(output) + os.sep
    writeJmatV2(prefix, exchange, grid)
    if a.mcsolver:
        writeMCSolverInputFile(prefix, exchange, repetition=a.repetition, pbc=a.pbc, offdiag=a.offdiag,
            MAE=a.mae, temperature=scans[0], field=scans[1], sweeps=a.sweeps, modelType=a.model_type,
            algorithm=a.algorithm, ncores=a.workers, spin=a.spin, magneticAtoms=a.atoms,
            spinStates=dict(zip(a.atoms, a.spin_states)) if a.spin_states else None, fermiIndex=a.fermi_index)
    print(f"Exchange results in {output.resolve()} for Fermi energies {energies} eV")


if __name__ == "__main__":
    main()
