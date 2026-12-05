"""Compare the real xx-drive torque vectors of the four tutorial controls."""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    with np.load(root/"0.000/ift/geometry/ift.npz") as ref:
        mu, omega = ref["mu_eV"], ref["omega_eV"]
        base = ref["chi_IFT"][:, :, 0, 0].real
    norm = np.linalg.norm(base, axis=-1)
    with (root/"ift_shifts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["u_A", "mu_eV", "omega_eV", "linear_minus_geometry_pct",
                         "quadratic_minus_geometry_pct", "full_minus_linear_pct", "full_minus_base_pct"])
        for case in ("0.000", "0.001", "0.030", "0.100"):
            vectors = []
            for route in ("geometry", "linear", "quadratic", "full"):
                with np.load(root/case/"ift"/route/"ift.npz") as data:
                    if not (np.array_equal(mu, data["mu_eV"]) and np.array_equal(omega, data["omega_eV"])):
                        raise ValueError(f"Inconsistent energy grid for {case}/{route}")
                    vectors.append(data["chi_IFT"][:, :, 0, 0].real)
            geometry, linear, quadratic, full = vectors
            changes = (linear-geometry, quadratic-geometry, full-linear, full-base)
            for m,w in np.ndindex(norm.shape):
                writer.writerow([case, mu[m], omega[w], *(
                    100*np.linalg.norm(delta[m,w])/norm[m,w] if norm[m,w] else np.nan for delta in changes)])


if __name__ == "__main__":
    main()
