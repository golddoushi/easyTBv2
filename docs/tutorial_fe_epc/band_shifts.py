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


def plot_shifts(path, rows, routes, cases, window):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4.6 * len(routes), 4.6), layout="constrained")
    axes = fig.subplots(1, len(routes), squeeze=False)[0]
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C564B")
    markers = ("s", "^", "D", "v", "P")
    selected = [r for r in rows if window is None or window[0] <= r[-4] <= window[1]]
    limits = [v for r in selected for v in r[-3:-1]]
    low, high = (min(limits), max(limits)) if limits else (-1, 1)
    pad = 0.05 * (high - low) or 1
    bounds = (low - pad, high + pad)
    for ax, route in zip(axes, routes):
        errors = []
        for i, case in enumerate(cases):
            points = [r for r in selected if r[:2] == (case, route)]
            if points:
                x, y, error = zip(*(r[-3:] for r in points))
                errors.extend(error)
                ax.scatter(x, y, s=18, alpha=0.65, facecolors="none",
                           edgecolors=colors[i % len(colors)], marker=markers[i % len(markers)],
                           label=case)
        ax.plot(bounds, bounds, "--", color="0.55", lw=1, zorder=0)
        ax.set(xlim=bounds, ylim=bounds, aspect="equal", xlabel="Direct DFT shift (meV)",
               ylabel="Model shift (meV)", title={"cart": "Cartesian EPC", "ssh": "SSH"}.get(route, route))
        if errors:
            ax.legend(fontsize=8)
            label = f"RMS error {math.sqrt(sum(e*e for e in errors)/len(errors)):.3g} meV"
        else:
            label = "No bands in window"
        ax.text(.97, .03, label, transform=ax.transAxes, ha="right", backgroundcolor="white")
    scope = "all bands" if window is None else f"equilibrium DFT energy [{window[0]:g}, {window[1]:g}] eV"
    fig.suptitle(f"Fe displacement-induced band shifts · {scope}")
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="Native results directory")
    parser.add_argument("--cases", nargs="+", default=["L+0.0025", "L+0.005", "L+0.010", "L+0.100", "L+0.150"])
    parser.add_argument("--routes", nargs="+", default=["cart", "ssh"])
    parser.add_argument("--energy-window", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Inclusive equilibrium DFT energy range in eV for the SVG (default: all bands)")
    args = parser.parse_args()
    if args.energy_window and (not all(map(math.isfinite, args.energy_window))
                               or args.energy_window[0] > args.energy_window[1]):
        parser.error("--energy-window requires finite MIN <= MAX")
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
    plot_shifts(args.native / "band_shifts.svg", rows, args.routes, args.cases, args.energy_window)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
