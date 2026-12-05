"""Fit nearest-neighbour radial SSH derivatives to Cartesian Wannier EPC for each atom pair."""
import argparse
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

from fileio import write_hr
from elph import VaspWannierCartesianEPC
from modelSetting import setWannierModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', '--seed', nargs='+', type=Path, required=True,
                        help='One scalar/spinor seed or the collinear up and down seeds')
    parser.add_argument('--cartesian-epc', type=Path, required=True,
                        help='Unified wannelph.h5 or its directory')
    parser.add_argument('--exclude-q', nargs=3, type=float, action='append', default=[],
                        help='Hold out a fractional primitive phonon momentum (repeatable)')
    parser.add_argument('--out', type=Path, required=True, help='Directory for fitted bond files')
    args = parser.parse_args()
    model, _ = setWannierModel(args.seeds)
    provider = VaspWannierCartesianEPC(model, args.cartesian_epc)
    args.out.mkdir(parents=True, exist_ok=True)
    names = ("epc.up_hr.dat", "epc.dn_hr.dat") if model.spinSeparated else ("epc_hr.dat",)
    for name, fit in zip(names, provider.fit_bonds(args.exclude_q), strict=True):
        path = args.out / name
        write_hr(path, fit["bonds"], fit["alpha"], "SSH radial hopping derivative (eV/Angstrom)")
        print(f"{path} (rank {fit['rank']}, spin {fit['spin']}, "
              f"relative fit residual {fit['relative_residual']:.6g})")


if __name__ == '__main__':
    main()
