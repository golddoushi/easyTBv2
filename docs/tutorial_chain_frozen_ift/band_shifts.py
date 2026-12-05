"""Compare inputBand.py outputs for the four frozen-chain controls."""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    routes = ("geometry", "linear", "quadratic", "full")
    with np.load(root/"0.000/geometry/bands.npz") as data:
        k = data["k_frac"]
        base = np.sort(data["energy_eV"], axis=1)
    with (root/"band_shifts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["u_A","kx_frac","rank","base_eV",*(r+"_eV" for r in routes),
                         "g_effect_meV","K_increment_meV","full_shift_meV"])
        for case in ("0.000", "0.001", "0.030", "0.100"):
            bands = []
            for route in routes:
                with np.load(root/case/route/"bands.npz") as data:
                    if not np.array_equal(data["k_frac"], k) or data["energy_eV"].shape != base.shape:
                        raise ValueError(f"Inconsistent path or band count in {case}/{route}")
                    bands.append(np.sort(data["energy_eV"], axis=1))
            geom, linear, quadratic, full = bands
            shifts = 1000*np.array([linear-geom, full-linear, full-base])
            print(case, "RMS meV (linear, incremental K, full)", np.sqrt(np.mean(shifts**2,axis=(1,2))))
            for i,j in np.ndindex(base.shape):
                writer.writerow([case,k[i,0],j+1,base[i,j],*(b[i,j] for b in bands),*shifts[:,i,j]])


if __name__ == "__main__":
    main()
