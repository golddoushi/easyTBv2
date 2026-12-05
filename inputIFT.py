"""Length-gauge optical spin exchange torque of a configured model or frozen SSH chain."""
import sys
import argparse
import csv
from pathlib import Path

import numpy as np

from calculator import CollisionSpecification
from modelSetting import setFrozenChain, setModel
from task import BZGridTask, solveIFTorque_LG_DM


def torque_tensor(params):
    return solveIFTorque_LG_DM(params)["sigma"]


def calculate(model, grid, args):
    mesh = np.asarray(model.mp_grid)
    minimum = np.where(mesh > 1, mesh + 1, 1)
    if np.any(grid < minimum):
        raise ValueError(f"Use a grid at least {minimum.tolist()} for this model")
    params = {"fermi": model.fermi + np.asarray(args.mu), "omega": args.omega,
              "eta": args.eta, "mag type": "spin", "full covariant derivative": True,
              "collisionSpecification": CollisionSpecification("crta", constantLinewidth=args.eta)}
    job = BZGridTask(model, torque_tensor, params, grid, ncores=args.workers, 
                     parallelBackend="thread" if sys.platform=="win32" else "process")
    return np.mean(job.results, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("chain_2sites", "configured"), default="chain_2sites")
    parser.add_argument("--supercell", type=int, nargs="+", help="Three repeats or nine row-major integers")
    parser.add_argument("--displacements", type=Path, help="Cartesian Angstrom rows, cell-major then primitive atom")
    parser.add_argument("--g", type=float, default=1., help="Multiplier for epc_hr.dat slopes (default: 1), only applied for chain_2sites model")
    parser.add_argument("--K", type=float, default=1., help="Multiplier for epc2_hr.dat curvatures (default: 1), only applied for chain_2sites model")
    parser.add_argument("--omega", type=float, nargs="+", default=[1.047624759981515], help="Photon energies in eV")
    parser.add_argument("--mu", type=float, nargs="+", default=[0.], help="Offsets from model Fermi energy in eV")
    parser.add_argument("--eta", type=float, default=.06582, help="CRTA linewidth in eV")
    parser.add_argument("--grid", type=int, nargs=3, help="BZ sampling in the selected cell")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subdir", type=Path, default=Path("IFT"))
    args = parser.parse_args()
    chain = args.model == "chain_2sites"
    if not chain and (args.displacements or args.supercell):
        parser.error("Frozen-chain options require --model chain_2sites")
    if args.displacements and not args.supercell:
        parser.error("--displacements requires --supercell")
    cell = args.supercell or [1, 1, 1]
    u = np.loadtxt(args.displacements, ndmin=2) if args.displacements else None

    if chain:
        model, directory = setFrozenChain(cell, u, g=args.g, K=args.K)
    else:
        model, directory = setModel()
    grid = np.asarray(args.grid or ([128, 1, 1] if chain else
                                   np.maximum(1, 2*np.asarray(model.mp_grid))))
    chi = calculate(model, grid, args)
    out = Path(directory) / args.subdir
    out.mkdir(exist_ok=True, parents=True)
    mu = model.fermi + np.asarray(args.mu)
    data = dict(chi_IFT=chi, mu_eV=mu, omega_eV=args.omega,
                grid=grid, eta_eV=args.eta, model=args.model,
                chi_units="mu_B eV / (V/Angstrom)^2 per modeled cell")
    if chain:
        data.update(supercell=cell, displacements_A=u if u is not None else np.zeros((len(model.atomicOrbInfoList), 3)),
                    g_scale=args.g, K_scale=args.K)
    np.savez_compressed(out/"ift.npz", **data)
    with (out/"ift.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mu_eV", "omega_eV", "drive1", "drive2",
                         "torque_axis", "chi_real", "chi_imag"])
        for m,w,a,b,c in np.ndindex(chi.shape):
            value = chi[m,w,a,b,c]
            writer.writerow([mu[m],args.omega[w],"xyz"[a],"xyz"[b],
                             "xyz"[c],value.real,value.imag])
    print(out/"ift.csv")


if __name__ == "__main__":
    main()
