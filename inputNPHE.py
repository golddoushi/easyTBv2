"""Quasistatic spin and atomic orbital Zeeman NPHE. Angles are measured from the x-directed drive.
Example: python inputSpinNPHE.py --model BN_fm_soc --grid 24 24 1 --mu 0 .2
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants
from calculator import CollisionSpecification
from task import BZGridTask, solveBPVE_LG_DM, solveINPHE_BCP
from modelSetting import setModel, setToymodel

MU_B = physical_constants["Bohr magneton in eV/T"][0]


def lg_worker(params):
    return solveBPVE_LG_DM(params)["sigma"][:, 0]


def bcp_worker(params):
    return solveINPHE_BCP(params)["sigma"]


def run(model, main_dir, o):
    if o.moment != "orbital" and model.ispin != 2:
        raise ValueError("The Zeeman operator requires a spin-paired basis")
    if o.moment != "spin" and model.overlap:
        raise ValueError("ACA orbital Zeeman coupling requires an orthonormal orbital basis")
    bcp_mode = {"spin": "spin", "orbital": "orbital_aca", "total": "total_aca"}[o.moment]
    mu = model.fermi + np.asarray(o.mu)
    args = {"fermi": mu, "omega": [0.], "eta": o.eta, "kBT": o.kbt,
            "collisionSpecification": CollisionSpecification("crta", constantLinewidth=o.eta),
            "full covariant derivative": True, "projected shells for applying current": [],
            "mag type": bcp_mode, "gS": o.g}
    def average(system, worker):
        job = BZGridTask(system, worker, args, tuple(o.grid), BZSymm=False,
                         ncores=o.workers, parallelBackend="thread" if sys.platform=="win32" else "process",
                         workerThreads=1)
        return np.mean(job.results, axis=0)

    shells = [(i, range(len(atom["orbital index"]))) for i, atom in enumerate(model.atomicOrbInfoList)]
    atoms = o.iatoms_drive
    if atoms is not None:
        if any(i < 0 or i >= len(shells) for i in atoms):
            raise ValueError(f"--iatoms-drive expects atom indices from 0 to {len(shells)-1}")
        if len(set(atoms)) < len(shells):
            if o.bcp:
                raise ValueError("BCP only supports a uniform drive. Omit --bcp for a localized drive.")
            args["drive shells"] = [shells[i] for i in sorted(set(atoms))]
    fields = []
    for axis in np.eye(3)[:2]:
        # Electron moment is -mu_B (g sigma/2 + L/hbar).
        coupling = np.zeros_like(model.ham_R[0])
        if o.moment in ("total", "spin"):
            coupling += (o.g / 2) * np.tensordot(axis, model.spin, axes=1)
        if o.moment in ("total", "orbital"):
            coupling += np.tensordot(axis, model.orbital, axes=1)
        pair = []
        for sign in (1, -1):
            perturbed = copy.deepcopy(model)
            perturbed.ham_R[model.iRvecIndex[(0,0,0)]] += sign * MU_B * o.field * coupling
            perturbed._refreshHamiltonianDerivedMatrices()
            pair.append(average(perturbed, lg_worker))
        fields.append(pair)
    raw = np.asarray(fields)
    # Both optical drive orderings contribute equally at zero frequency for xx.
    static = (raw[:,0] - raw[:,1]) / (4 * o.field)
    out = Path(main_dir, o.subdir)
    out.mkdir(parents=True, exist_ok=True)
    angles = np.asarray(o.angles)
    directions = np.stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))))
    lg_angle = np.einsum("da,dfi->afi", directions, static[:,:,0,0,:].real)
    values = lg_angle[:,:,:2]
    header = "angle_deg,mu_eV,lg_x_per_T,lg_y_per_T"
    tensors = dict(mu_eV=mu, lg_raw=raw)
    if o.bcp:
        bcp = average(model, bcp_worker)
        bcp_angle = MU_B*np.einsum("da,fid->afi", directions, bcp[:,:2,0,0,:2])
        values = np.concatenate((values, bcp_angle), axis=-1)
        header += ",bcp_x_per_T,bcp_y_per_T"
        tensors["bcp_raw"] = bcp
    rows = [(a, energy, *values[i,j])
            for i,a in enumerate(angles) for j,energy in enumerate(mu)]
    np.savetxt(out/"angular.csv", rows, delimiter=",", comments="",
               header=header)
    np.savez_compressed(out/"tensors.npz", **tensors)
    min_fft = np.where(np.asarray(model.mp_grid) > 1, np.asarray(model.mp_grid)+1, 1)
    config = dict(vars(o), actual_grid=np.maximum(o.grid, min_fft).tolist(),
                  model_directory=str(Path(main_dir).resolve()),
                  reference_eV=model.fermi, mu_B_eV_per_T=MU_B,
                  lg_raw_axes="B axis (x,y), sign (+,-), mu, drive1, drive2, current",
                  angular_units="native BZ-averaged coefficients per tesla, before SI and geometry conversion",
                  angles_method="linear combination of Cartesian central field differences")
    if o.bcp:
        config["bcp_raw_axes"] = "mu, current, drive1, drive2, B axis"
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    moment = p.add_mutually_exclusive_group()
    p.add_argument("--model", default="configured", 
                   choices=["configured","rashba-prb108", "radial-prb108","2D-random-spin-ife","2D-rashba-ife","BN_afm_soc","BN_fm_soc","BN_fm_rashiba"],
                   help="Chose one of the model. configure is the model defined in modelSetting.py, others are the typical toy-models.")
    moment.add_argument("--spin", dest="moment", action="store_const", const="spin", help="Spin Zeeman coupling only")
    moment.add_argument("--orbital", dest="moment", action="store_const", const="orbital", help="ACA orbital coupling only")
    p.set_defaults(moment="total")
    p.epilog = "Default magnetic coupling: spin plus ACA orbital, with orbital g factor 1."
    p.add_argument("--iatoms-drive", nargs="+", type=int, metavar="ATOM",
                   help="Restrict both LG drive sources to the block spanned by these zero-based atoms (default: all)")
    p.add_argument("--subdir", default="NPHE")
    p.add_argument("--bcp", action="store_true", help="Also compute and save the matching BCP comparison")
    p.add_argument("--grid", nargs=3, type=int, default=[24,24,1])
    p.add_argument("--mu", nargs="+", type=float, default=[0.], help="Fermi offsets in eV")
    p.add_argument("--angles", nargs="+", type=float, default=[0, 90], help="Scan angles (in deg.) between in-plane field and current")
    p.add_argument("--field", type=float, default=1., help="central difference step in tesla")
    p.add_argument("--g", type=float, default=2.)
    p.add_argument("--eta", type=float, default=.06582)
    p.add_argument("--kbt", type=float, default=.026)
    p.add_argument("--workers", type=int, default=8)
    options = p.parse_args()
    model, main_dir = setModel() if options.model=="configured" else setToymodel(options.model)
    run(model, main_dir, options)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
