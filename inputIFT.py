"""Length-gauge optical spin exchange torque of a configured, Wannier, or frozen-chain model."""
import sys
import argparse
import csv
from pathlib import Path

import numpy as np

from calculator import CollisionSpecification
from modelSetting import setDisplacedSupercell, setFrozenChain, setModel, setWannierModel
from task import BZGridTask, solveIFTorque_LG_DM


def torque_tensor(params):
    return solveIFTorque_LG_DM(params)["sigma"]


CHANNELS = ("II", "EI", "IE", "EE")


def torque_channels(params):
    result = solveIFTorque_LG_DM(params)
    return np.stack([result["sigma"], *(result["sigma channels"][key] for key in CHANNELS)])


def calculate(model, grid, args):
    mesh = np.asarray(model.mp_grid)
    minimum = np.where(mesh > 1, mesh + 1, 1)
    if getattr(args, "k_batch_size", None) is None and args.fft_grid and model.overlap:
        raise ValueError("--fft-grid requires an orthonormal model")
    if np.any(grid < minimum):
        raise ValueError(f"Use a grid at least {minimum.tolist()} for this model")
    params = {"fermi": model.fermi + np.asarray(args.mu), "omega": args.omega,
              "eta": args.eta, "mag type": "spin", "full covariant derivative": True,
              "collisionSpecification": CollisionSpecification("crta", constantLinewidth=args.eta)}
    resolved = getattr(args, "channel_resolved", False)
    params["total only"] = not resolved
    job = BZGridTask(model, torque_channels if resolved else torque_tensor, params, grid, FastGrid=args.fft_grid, ncores=args.workers,
                     parallelBackend="thread" if sys.platform=="win32" else "process",
                     maxBatchKpoints=getattr(args, "k_batch_size", None))
    return np.mean(job.results, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", choices=("chain_2sites", "configured"), default="chain_2sites")
    source.add_argument("--seeds", type=Path, nargs=2, metavar=("UP", "DOWN"), help="Paired collinear Wannier seeds with MMN overlaps")
    
    parser.add_argument("--soi", type=Path, help="PAW SOC from the same Bloch states as the seeds")
    parser.add_argument("--fermi-energy", type=float, help="Absolute reference chemical potential (eV) for paired seeds")
    parser.add_argument("--cartesian-epc", type=Path, help="Primitive wannelph.h5 for a displaced Wannier model")
    parser.add_argument("--supercell", type=int, nargs="+", help="Three repeats or nine row-major integers")
    parser.add_argument("--displacements", type=Path, help="Cartesian Angstrom rows, cell-major then primitive atom")
    parser.add_argument("--g", type=float, default=1., help="Multiplier for epc_hr.dat slopes (default: 1), only applied for chain_2sites model")
    parser.add_argument("--K", type=float, default=1., help="Multiplier for epc2_hr.dat curvatures (default: 1), only applied for chain_2sites model")
    parser.add_argument("--omega", type=float, nargs="+", default=[1.047624759981515], help="Photon energies in eV")
    parser.add_argument("--mu", type=float, nargs="+", default=[0.], help="Offsets from model Fermi energy in eV")
    parser.add_argument("--eta", type=float, default=.06582, help="CRTA linewidth in eV")
    parser.add_argument("--grid", type=int, nargs=3, help="BZ sampling in the selected cell")
    parser.add_argument("--fft-grid", type=int, nargs=3, help="FFT points per offset task, each dividing --grid")
    parser.add_argument("--k-batch-size", type=int, metavar="N",
                        help="Process at most N k-points at once per worker, overriding --fft-grid")
    parser.add_argument("--channel-resolved", action="store_true",
                        help="Also compute and save the II, EI, IE and EE density-matrix channels")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subdir", type=Path, default=Path("IFT"))
    args = parser.parse_args()
    chain = not args.seeds and args.model == "chain_2sites"
    if args.seeds and (args.soi is None or args.fermi_energy is None):
        parser.error("--seeds requires --soi and --fermi-energy")
    if not args.seeds and (args.soi or args.cartesian_epc or args.fermi_energy is not None):
        parser.error("Wannier input options require --seeds")
    if args.seeds and bool(args.cartesian_epc) != bool(args.displacements):
        parser.error("Supply both --cartesian-epc and --displacements for a frozen Wannier model")
    if not chain and not args.seeds and (args.displacements or args.supercell):
        parser.error("Frozen-chain options require --model chain_2sites")
    if args.displacements and not args.supercell:
        parser.error("--displacements requires --supercell")
    cell = args.supercell or [1, 1, 1]
    u = np.loadtxt(args.displacements, ndmin=2) if args.displacements else None

    if args.seeds:
        model, directory = setWannierModel(args.seeds, args.soi, getAA=True)
        if args.supercell:
            model, directory = setDisplacedSupercell(model, cell, u, cartesian=args.cartesian_epc, omitRHam=False)
        model.getExchangeR("collinear spin difference")
        model.setFermi(args.fermi_energy)
    elif chain:
        model, directory = setFrozenChain(cell, u, g=args.g, K=args.K)
    else:
        model, directory = setModel()
    grid = np.asarray(args.grid or ([128, 1, 1] if chain else
                                   np.maximum(1, 2*np.asarray(model.mp_grid))))
    response = calculate(model, grid, args)
    channels = {}
    if args.channel_resolved:
        chi = response[0]
        channels = dict(zip(CHANNELS, response[1:]))
    else:
        chi = response
    out = Path(directory) / args.subdir
    out.mkdir(exist_ok=True, parents=True)
    mu = model.fermi + np.asarray(args.mu)
    data = dict(chi_IFT=chi, mu_eV=mu, omega_eV=args.omega,
                grid=grid, eta_eV=args.eta, model="wannier" if args.seeds else args.model,
                chi_units="mu_B eV / (V/Angstrom)^2 per modeled cell")
    if chain or args.seeds:
        data.update(supercell=cell, displacements_A=u if u is not None else np.zeros((len(model.atomicOrbInfoList), 3)))
    if args.seeds:
        data.update(seeds=[str(p.resolve()) for p in args.seeds], soi=str(args.soi.resolve()),
                    cartesian_epc=str(args.cartesian_epc.resolve()) if args.cartesian_epc else "")
    if chain:
        data.update(g_scale=args.g, K_scale=args.K)
    data.update({f"chi_IFT_{key}": tensor for key, tensor in channels.items()})
    np.savez_compressed(out/"ift.npz", **data)
    with (out/"ift.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mu_eV", "omega_eV", "drive1", "drive2",
                         "torque_axis", "chi_real", "chi_imag",
                         *(f"{key}_{part}" for key in channels for part in ("real", "imag"))])
        for m,w,a,b,c in np.ndindex(chi.shape):
            value = chi[m,w,a,b,c]
            writer.writerow([mu[m],args.omega[w],"xyz"[a],"xyz"[b],
                             "xyz"[c],value.real,value.imag,
                             *(part for tensor in channels.values() for part in
                               (tensor[m,w,a,b,c].real, tensor[m,w,a,b,c].imag))])
    print(out/"ift.csv")


if __name__ == "__main__":
    main()
