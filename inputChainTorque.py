"""Frequency-domain spin exchange torque of the frozen three-cell SSH chain."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.constants import hbar, atomic_mass, electron_volt, angstrom, Boltzmann

from calculator.ehrenfest import ehrenfest_trace
from calculator import CollisionSpecification, InverseFaradayTorque_JointEPC_TDSE
from modelSetting import setToymodel
from elph import SSHModelEPC
from phonon import EinsteinPhonon
from task import mapIndependentSamples, BZGridTask, solveIFTorque_LG_DM


def torque_worker(params):
    return solveIFTorque_LG_DM(params)["sigma"]


def write_ift_csv(path, mu, omega, clamped, frozen):
    """One row per energy pair and drive polarization pair, in native NPZ units."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mu_eV", "omega_eV", "drive1", "drive2"] + [
            f"{quantity}_{axis}_{part}" for quantity in ("clamped", "frozen", "correction")
            for axis in "xyz" for part in ("real", "imag")])
        for m,w,a,b in np.ndindex(clamped.shape[:-1]):
            base = clamped[m,w,a,b]
            avg = frozen[m,w,a,b]
            writer.writerow([mu[m], omega[w], "xyz"[a], "xyz"[b]] + [
                part for vector in (base, avg, avg-base) for z in vector
                for part in (z.real, z.imag)])


def run_real_time(epc, directory, opts):
    from threadpoolctl import threadpool_limits
    calc = InverseFaradayTorque_JointEPC_TDSE(epc,opts.q,opts.twist,opts.levels,opts.temperature,cells=opts.cells)
    times = np.linspace(0,opts.duration,int(np.ceil(opts.duration/opts.dt))+1)
    with threadpool_limits(limits=1):
        points,weights = calc.coordinates(opts.nodes)
        def frequency(omega):
            def trace(x):
                return calc.propagate(omega,opts.field,opts.duration,opts.dt,x)
            values = [trace(0.), sum(w*trace(x) for w,x in zip(weights,points)), trace(None)]
            if opts.ehrenfest:
                values.append(ehrenfest_trace(calc,omega,opts.field,times,points,weights))
            return values
        traces = np.array(mapIndependentSamples(frequency,opts.omega,opts.workers))
    out = Path(directory,opts.subdir)
    out.mkdir(exist_ok=True,parents=True)
    names = ("clamped","frozen","joint","ehrenfest") if opts.ehrenfest else ("clamped","frozen","joint")
    np.savez_compressed(out/"pulse.npz",times_fs=times,omega_eV=opts.omega,
                        **{name:traces[:,i] for i,name in enumerate(names)})
    means = trapezoid(traces,times,axis=2)/opts.duration
    with (out/"pulse.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["omega_eV","route","x","y","z","correction_x","correction_y","correction_z"])
        for omega,values in zip(opts.omega,means):
            for name,value in zip(names,values):
                writer.writerow([omega,name,*value,*(value-values[0])])
    (out/"pulse_config.json").write_text(json.dumps(vars(opts),indent=2))
    print(out/"pulse.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["chain_2sites"], default="chain_2sites")
    parser.add_argument("--subdir", default="IFT_LG_DM")
    parser.add_argument("--grid", type=int, default=12, help="Longitudinal supercell k points")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--nodes", type=int, default=3, help="Hermite nodes per standing wave")
    parser.add_argument("--omega", nargs="+", type=float, default=[1.047624759981515])
    parser.add_argument("--mu", nargs="+", type=float, default=[0.])
    parser.add_argument("--eta", type=float, default=.06582)
    parser.add_argument("--temperature", type=float, default=0., help="Phonon temperature in K")
    parser.add_argument("--epc-scale", type=float, default=.25)
    parser.add_argument("--real-time", action="store_true", help="Compare joint and frozen pulse torques on a finite ring")
    parser.add_argument("--ehrenfest", action="store_true", help="Run the pulse comparison including classical trajectories and LG electronic density matrices")
    parser.add_argument("--q", type=float, default=None)
    parser.add_argument("--twist", type=float, default=.25)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--field", type=float, default=.001, help="Peak electric field in V/angstrom")
    parser.add_argument("--duration", type=float, default=20., help="Pulse duration in fs")
    parser.add_argument("--dt", type=float, default=.05, help="Maximum time step in fs")
    parser.add_argument("--cells", type=int, choices=(2,3), default=2, help="Real-time ring size")
    opts = parser.parse_args()
    if opts.q is None:
        opts.q = 1/opts.cells
    if min(opts.nodes, opts.workers, opts.grid) < 1 or opts.temperature < 0 or opts.eta <= 0:
        parser.error("nodes, workers, grid and eta must be positive and temperature nonnegative")
    model, directory = setToymodel(opts.model)
    phonon_energy = .04
    primitive = SSHModelEPC.from_files(model, EinsteinPhonon((12.,14.), phonon_energy, directions=(0,)))
    primitive.alpha_R *= opts.epc_scale
    if opts.real_time or opts.ehrenfest:
        if opts.levels < 2 or min(opts.field,opts.duration,opts.dt,*opts.omega) <= 0:
            parser.error("real time requires positive field, duration, dt, photon energy and at least two levels")
        run_real_time(primitive, directory, opts)
        return
    epc = primitive.supercell(np.diag([3,1,1]))
    equilibrium = epc.electronic_model
    minimum = equilibrium.mp_grid[0] + 1 if equilibrium.mp_grid[0] > 1 else 1
    if opts.grid < minimum:
        parser.error(f"supercell requires --grid >= {minimum}")
    params = {"fermi": opts.mu, "omega": opts.omega, "eta": opts.eta, "mag type": "spin",
              "collisionSpecification": CollisionSpecification("crta", constantLinewidth=opts.eta),
              "full covariant derivative": True}
    def calculate(system):
        job = BZGridTask(system, torque_worker, params, (opts.grid,1,1),
                         ncores=opts.workers, parallelBackend="thread")
        return np.mean(job.results, axis=0)

    clamped = calculate(equilibrium)
    frozen = np.zeros_like(clamped)
    # Atom order follows primitive cells in the replicated POSCAR.
    positions = np.asarray(equilibrium.posinfo["pos ions (cart.)"])[:,0]
    cells = np.rint((positions-.9)/2.2).astype(int)
    b_sites = np.isclose(positions, .9+2.2*cells)
    if b_sites.sum() != 3:
        raise ValueError("Expected three B sites in the chain supercell")
    phase = 2*np.pi*cells[b_sites]/3
    width = hbar/(angstrom*np.sqrt(2*14*atomic_mass*phonon_energy*electron_volt))
    if opts.temperature:
        width /= np.sqrt(np.tanh(phonon_energy*electron_volt/(2*Boltzmann*opts.temperature)))
    nodes, weights = np.polynomial.hermite.hermgauss(opts.nodes)
    for i,j in np.ndindex(opts.nodes,opts.nodes):
        u = np.zeros((len(positions),3))
        u[b_sites,0] = width*np.sqrt(4/3)*(nodes[i]*np.cos(phase)+nodes[j]*np.sin(phase))
        value = calculate(primitive.displacedSupercell((3, 1, 1), u, omitRHam=False)) if np.any(u) else clamped
        frozen += weights[i]*weights[j]/np.pi*value
    out = Path(directory,opts.subdir)
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/"ift.npz", omega_eV=opts.omega, mu_eV=opts.mu,
                        clamped=clamped, frozen=frozen, correction=frozen-clamped)
    write_ift_csv(out/"ift.csv", opts.mu, opts.omega, clamped, frozen)
    (out/"config.json").write_text(json.dumps(vars(opts),indent=2))
    print(out/"ift.npz")


if __name__ == "__main__":
    main()
