"""Compare displaced and equilibrium energies from the Fe tutorial's inputBand runs."""
import argparse
import csv
import math
from pathlib import Path


def read_bands(path):
    bands = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[name]) for name in ("k_index", "spin", "band"))
            point = tuple(float(row[name]) for name in ("kx", "ky", "kz"))
            energies = float(row["dft_eV"]), float(row["wannier_eV"])
            if key in bands or not all(map(math.isfinite, (*point, *energies))):
                raise ValueError(f"{path}: duplicate key or nonfinite value at {key}")
            bands[key] = point, energies
    if not bands:
        raise ValueError(f"{path}: empty comparison")
    return bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="Native results directory")
    parser.add_argument("--cases", nargs="+", default=["L+0.0025", "L+0.005", "L+0.010", "L+0.100", "L+0.150"])
    parser.add_argument("--routes", nargs="+", default=["cart", "ssh"])
    args = parser.parse_args()
    base = read_bands(args.native / "base/comparison.csv")
    rows = []
    for case in args.cases:
        for route in args.routes:
            path = args.native / case / route / "comparison.csv"
            moved = read_bands(path)
            if moved.keys() != base.keys():
                raise ValueError(f"{path}: k indices, spin channels or band ranks differ from equilibrium")
            for key in sorted(base):
                point, (dft0, model0) = base[key]
                other, (dft, model) = moved[key]
                if any(abs(a-b-round(a-b)) > 1e-7 for a, b in zip(point, other)):
                    raise ValueError(f"{path}: fractional k coordinates differ at {key}")
                dft_shift = 1000 * (dft - dft0)
                model_shift = 1000 * (model - model0)
                ik, spin, band = key
                rows.append((case, route, ik, *point, spin, band, dft0, dft_shift,
                             model_shift, model_shift - dft_shift))
    output = args.native / "band_shifts.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "route", "k_index", "kx", "ky", "kz", "spin", "band", "dft0_energy_eV",
                         "dft_shift_meV", "model_shift_meV", "shift_error_meV"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
