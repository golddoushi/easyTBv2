"""Generate ZG frozen-phonon geometries from VASP-unit phonopy inputs."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import phonopy
from phonopy.interface.vasp import write_vasp
from phonopy.structure.atoms import PhonopyAtoms

from phonon.zg import special_modes, supercell_matrix, zg_displacement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", required=True, type=Path)
    parser.add_argument("--phelel", type=Path, help="Use force_constants from this phelel_params.hdf5")
    parser.add_argument("--supercell", type=int, nargs="+", required=True,
                        help="Three repeats or nine row-major integers relative to the phonopy primitive")
    parser.add_argument("--temperatures", type=float, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-phonopy", action="store_true", help="Save phonopy_fc.yaml with force constants for dispersion plots")
    args = parser.parse_args()
    ph = phonopy.load(args.yaml,produce_fc=args.phelel is None)
    if args.phelel:
        with h5py.File(args.phelel) as f:
            for key, value in (("lattice",ph.supercell.cell),("positions",ph.supercell.scaled_positions),
                               ("numbers",ph.supercell.numbers)):
                stored = f["supercell_"+key][:]
                if stored.shape != value.shape or not np.allclose(stored,value):
                    raise ValueError("phelel and phonopy supercell differ: "+key)
            ph.force_constants = f["force_constants"][:]
    if ph.force_constants is None:
        raise ValueError("Provide a phonopy force-constant dataset or --phelel")
    matrix = supercell_matrix(args.supercell)
    cells, freq, modes, spectrum = special_modes(ph,matrix)
    primitive = ph.primitive
    cart = ((cells[:,None,:]+primitive.scaled_positions) @ primitive.cell).reshape(-1,3)
    masses = np.tile(primitive.masses,len(cells))
    symbols = list(primitive.symbols)*len(cells)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.save_phonopy:
        ph.save(filename=str(args.out/"phonopy_fc.yaml"),settings={"force_constants":True})
    species = list(dict.fromkeys(symbols))
    order = sorted(range(len(symbols)),key=lambda i: species.index(symbols[i]))
    np.savetxt(args.out/"phonon_mesh.csv",spectrum,delimiter=",",header="qx,qy,qz,branch,frequency_THz",comments="")
    for t in [None,*args.temperatures]:
        folder = args.out/("base" if t is None else f"T{t:g}K")
        folder.mkdir(exist_ok=True)
        u = np.zeros_like(cart) if t is None else zg_displacement(freq,modes,masses,t)
        np.savetxt(folder/"u.dat",u,fmt="%.16e")
        # VASP groups species. u.dat retains the cell-major electronic model ordering.
        atoms = PhonopyAtoms(symbols=[symbols[i] for i in order], positions=(cart+u)[order],
                             cell=matrix @ primitive.cell)
        write_vasp(folder/"POSCAR",atoms)
        print(folder, "RMS displacement (Angstrom)",np.sqrt(np.mean(np.sum(u*u,axis=1))))


if __name__ == "__main__":
    main()
