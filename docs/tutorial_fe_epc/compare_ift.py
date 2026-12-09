"""Compare complex Fe torque tensors per atom at matching chemical potentials and frequencies."""
import argparse
import csv
from pathlib import Path

import numpy as np

def scatter_plots(directory, values, mu, omega, diagonal, cases, heating=False):
    from matplotlib.figure import Figure
    colors = ("#475569", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C564B")
    markers = ("o", "s", "^", "D", "v", "P")
    for m, w in np.ndindex(len(mu), len(omega)):
        fig = Figure(figsize=(8, 4.4 if heating else 8), layout="constrained")
        rows = (("Heating shift from T0K", "T0K"),) if heating else (("Total torque", None), ("Displacement shift", "base"))
        axes = fig.subplots(len(rows), 2, squeeze=False)
        for row, (quantity, baseline) in enumerate(rows):
            for col, part in enumerate(("real", "imag")):
                ax = axes[row, col]
                residuals = []
                for i, case in enumerate(cases):
                    if case == baseline or (heating and case =="base"):
                        continue  # zero by definition
                    x, y = (values[route, case][m, w] for route in (".", "cart"))
                    if baseline:
                        x = x - values[".", baseline][m, w]
                        y = y - values["cart", baseline][m, w]
                    x, y = getattr(x, part), getattr(y, part)
                    residuals.append(y - x)
                    ax.scatter(x, y, s=28, alpha=0.75,
                               marker=markers[i % len(markers)], facecolors="none", edgecolors=colors[i % len(colors)], label=case)
                low = min(ax.get_xlim()[0], ax.get_ylim()[0])
                high = max(ax.get_xlim()[1], ax.get_ylim()[1])
                ax.plot([low, high], [low, high], "--", color="0.55", lw=1, zorder=0)
                rms = np.sqrt(np.mean(np.square(residuals)))
                ax.text(0.97, 0.03, f"RMS error {rms:.4g}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=9, backgroundcolor="white")
                ax.set(xlim=(low, high), ylim=(low, high), aspect="equal",
                       xlabel="Direct DFT–Wannier", ylabel="Cartesian EPC",
                       title=f"{quantity} · {'real' if col == 0 else 'imaginary'}")
        axes[0, 0].legend(fontsize=8)
        position = "diagonal" if diagonal else "full"
        fig.suptitle(f"Fe torque per atom · {position} position matrix\n"
                     f"ℏω = {omega[w]:g} eV, μ = {mu[m]:g} eV   |   μB eV/(V/Å)²")
        suffix = "" if len(mu) * len(omega) == 1 else f"_mu{m}_omega{w}"
        stem = "ift_heating_scatter" if heating else "ift_scatter"
        fig.savefig(directory / f"{stem}{suffix}.svg")


def compare(args):
    root=args.data
    with np.load(root / "primitive" / "ift.npz") as data:
        reference_tensor = data["chi_IFT"]
        mu, omega, grid = data["mu_eV"], data["omega_eV"], data["grid"]
        eta, units = data["eta_eV"], data["chi_units"]
        diagonal = bool(data.get("diagonal_position", False))
    shape = (len(mu), len(omega), 3, 3, 3)
    if reference_tensor.shape != shape or not np.isfinite(reference_tensor).all():
        raise ValueError("Invalid reference tensor")
    values = {}
    for case in args.cases:
        for route in (".", "cart"):
            path = root / args.out / route / case / "ift.npz"
            with np.load(path) as data:
                if not (np.array_equal(data["mu_eV"], mu) and np.array_equal(data["omega_eV"], omega)
                        and data["eta_eV"] == eta and data["chi_units"] == units
                        and bool(data.get("diagonal_position", False)) == diagonal):
                    print(f'{data["mu_eV"]=}, {mu=}, {data["omega_eV"]=}, {omega=}, {data["eta_eV"]=}, {eta=}, {data["chi_units"]=}, {units=}, {data.get("diagonal_position", False)=} {diagonal=} ')
                    raise ValueError(f"Incompatible response settings in {path}")
                tensor = data["chi_IFT"]
                if tensor.shape != shape or not np.isfinite(tensor).all():
                    raise ValueError(f"Invalid response tensor in {path}")
                values[route, case] = tensor / args.natoms

    with (root / args.out / "ift_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        quantities = ("primitive", "direct", "cart", "cart_minus_direct", "direct_shift", "cart_shift", "shift_error")
        writer.writerow(["case", "mu_eV", "omega_eV", "drive1", "drive2", "torque_axis",
                         *(f"{q}_{part}" for q in quantities for part in ("real", "imag"))])
        for case in args.cases:
            direct, cart = values[".", case], values["cart", case]
            ds, cs = direct - values[".", "base"], cart - values[".", "base"]
            for idx in np.ndindex(shape):
                m, w, a, b, c = idx
                entries = (reference_tensor[idx], direct[idx], cart[idx], (cart-direct)[idx], ds[idx], cs[idx], (cs-ds)[idx])
                writer.writerow([case, mu[m], omega[w], "xyz"[a], "xyz"[b], "xyz"[c],
                                 *(x for z in entries for x in (z.real, z.imag))])

    with (root / args.out / "ift_norms.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "comparison", "mu_eV", "omega_eV", "reference_norm",
                         "model_norm", "difference_norm", "relative_difference"])
        def record(case, comparison, reference, model):
            for m, w in np.ndindex(len(mu), len(omega)):
                ref = np.linalg.norm(reference[m, w])
                error = np.linalg.norm(model[m, w] - reference[m, w])
                writer.writerow([case, comparison, mu[m], omega[w], ref, np.linalg.norm(model[m, w]),
                                 error, error/ref if ref else ""])
        
        record("base", "primitive_to_folded", reference_tensor, values["cart", "base"])
        record("base", "primitive_to_direct", reference_tensor, values[".", "base"])
        for case in args.cases:
            record(case, "total", values[".", case], values["cart", case])
            if case != "base":
                record(case, "shift", values[".", case] - values[".", "base"],
                       values["cart", case] - values["cart", "base"])
            if args.zg and case in ("T150K", "T300K"):
                record(case, "heating_from_T0K", values[".", case] - values[".", "T0K"],
                       values["cart", case] - values["cart", "T0K"])
    scatter_plots(root / args.out, values, mu, omega, diagonal, args.cases)
    if args.zg:
        scatter_plots(root / args.out, values, mu, omega, diagonal, args.cases, heating=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="The main directory that stores the data tree")
    parser.add_argument("--out", type=Path, help="The output subdirectory, can be relative to the data directory or absolute path")
    parser.add_argument("--cases", nargs="+", default=["base", "L+0.0025", "L+0.005", "L+0.010", "L+0.100", "L+0.150"], help="The cases relevant to comparison")
    parser.add_argument("--natoms", type=int, default=1, help="The number of atoms that the IFTs will be averaged over")
    parser.add_argument("--zg", action="store_true", help="Compare the cubic 16-Fe thermal snapshots")
    args = parser.parse_args()
    compare(args)
