"""Compare frozen Fe spectra on the path preceding the extra SCF mesh points."""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fileio import EIGENVAL


def spectra(folder, npath):
    direct = EIGENVAL(folder/"EIGENVAL")
    channels = []
    for spin in (1, 2):
        with np.load(folder/f"model_{spin}/bands.npz") as data:
            k = data["k_frac"]
            if k.shape != direct.kpoints.shape:
                raise ValueError(f"{folder}: model and DFT k-point counts differ")
            delta = direct.kpoints-k
            if not np.allclose(delta,np.rint(delta),atol=1e-7,rtol=0):
                raise ValueError(f"{folder}: model and DFT k points differ")
            channels.append(data["energy_eV"][:npath])
    model = np.stack(channels,axis=-1)
    dft = direct.energies[:npath,:model.shape[1]]
    if model.shape != dft.shape or len(k) < npath:
        raise ValueError(f"{folder}: incomplete band comparison")
    return k[:npath], np.sort(dft,axis=1), np.sort(model,axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--temperatures",nargs="+",type=float,default=[0,150,300])
    parser.add_argument("--path-points",type=int,default=9)
    args = parser.parse_args()
    root = args.root
    if args.path_points < 2:
        parser.error("The path requires at least two k points")
    k, d0, m0 = spectra(root/"base",args.path_points)
    k_zero, d_zero, m_zero = spectra(root/"T0K",args.path_points)
    if not np.allclose(k_zero,k,atol=1e-7,rtol=0) or d_zero.shape != d0.shape:
        raise ValueError("Zero-point and pristine spectra have different paths or band counts")
    outcar = (root/"base/OUTCAR").read_text(errors="replace")
    ef = float(re.findall(r"E-fermi\s*:\s*([-+\d.Ee]+)",outcar)[-1])
    near = abs(d0-ef) <= 1
    unique = np.unique(k.round(8),axis=0,return_index=True)[1]
    # Distances are proportional to reciprocal-space length for this cubic cell.
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(k,axis=0),axis=1))]
    fig, axes = plt.subplots(1,len(args.temperatures),squeeze=False,figsize=(4*len(args.temperatures),4))
    with (root/"zg_band_shifts.csv").open("w",newline="") as stream, (root/"zg_summary.csv").open("w",newline="") as summary:
        writer, stats = csv.writer(stream), csv.writer(summary)
        writer.writerow(["T_K","k_index","kx","ky","kz","spin","rank","DFT_base_eV","model_base_eV",
                         "DFT_shift_meV","model_shift_meV","shift_error_meV","within_1eV_of_base_EF",
                         "DFT_change_from_T0K_meV","model_change_from_T0K_meV"])
        stats.writerow(["T_K","spin","count","DFT_shift_RMS_meV","model_shift_RMS_meV","shift_error_RMS_meV","shift_error_mean_meV"])
        for t,ax in zip(args.temperatures,axes[0]):
            points, dft, model = spectra(root/f"T{t:g}K",args.path_points)
            if not np.allclose(points,k,atol=1e-7,rtol=0):
                raise ValueError("Temperature cases have different paths")
            if dft.shape != d0.shape or model.shape != m0.shape:
                raise ValueError("Temperature cases have different band counts")
            ds, ms = 1000*(dft-d0), 1000*(model-m0)
            bands, panels = plt.subplots(1,2,figsize=(9,4),sharey=True)
            for i,b,s in np.ndindex(ds.shape):
                writer.writerow([t,i,*k[i],s+1,b+1,d0[i,b,s],m0[i,b,s],ds[i,b,s],ms[i,b,s],
                                 ms[i,b,s]-ds[i,b,s],int(near[i,b,s]),
                                 1000*(dft[i,b,s]-d_zero[i,b,s]),1000*(model[i,b,s]-m_zero[i,b,s])])
            for s in (0,1):
                spin_name = ("up","down")[s]
                panel = panels[s]
                for energies,color,style,name in ((dft,"0.25","-","DFT"),(model,"tab:orange","--","Cartesian EPC")):
                    lines = panel.plot(distance, energies[:,:,s]-ef, color=color,ls=style,lw=.7)
                    lines[0].set_label(name)
                panel.set(ylim=(-1,1),title=f"{t:g} K, spin {spin_name}",xlabel="Cubic path (fractional distance)")
                if len(k)==9 and np.allclose(k[::2],[[0,0,0],[.5,0,0],[.5,.5,0],[.5,.5,.5],[0,0,0]]):
                    panel.set_xticks(distance[::2],["Γ","X","M","R","Γ"])
                mask = near[unique,:,s]
                x,y = ds[unique,:,s][mask],ms[unique,:,s][mask]
                rms = lambda v: np.sqrt(np.mean(v*v))
                stats.writerow([t,s+1,len(x),rms(x),rms(y),rms(y-x),np.mean(y-x)])
                ax.scatter(x,y,s=8,alpha=.45,label=spin_name)
            panels[0].set_ylabel("Energy relative to pristine DFT Fermi level (eV)")
            panels[1].legend()
            bands.tight_layout()
            bands.savefig(root/f"T{t:g}K"/"bands.png",dpi=180)
            plt.close(bands)
            lo,hi = min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])
            ax.plot([lo,hi],[lo,hi],"k--",lw=.7)
            ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal",title=f"{t:g} K",xlabel="DFT shift (meV)")
    axes[0,0].set_ylabel("Cartesian EPC shift (meV)")
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(root/"zg_shifts.png",dpi=180)


if __name__ == "__main__":
    main()
