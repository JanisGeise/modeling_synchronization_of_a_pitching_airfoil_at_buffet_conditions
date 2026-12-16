"""
    Implements the three-dimensional response surface of the URANS pitching study with mesh
    motion: the lift-coefficient oscillation amplitude (delta c_L, peak-to-peak of the
    fluctuation, as in the notebook analyses) as function of the pitching frequency (normalized
    by the buffet frequency) and the pitching amplitude (normalized by the mean angle of attack).
    The data is taken from the aggregated spectra of the mesh-motion parameter study
    (``run/data/all_cl_and_ffts_scaled_zero_padding.pt``), which contains the
    interpolated lift-coefficient time series of all 135 amplitude-frequency combinations
    (5 amplitudes x 27 frequencies, 3 - 29 Hz).

    The synchronization region around :math:`f_p/f_b = 1` appears as the characteristic
    ridge/plateau structure of the response surface near the resonance.
"""
import numpy as np
import matplotlib.pyplot as plt
import torch as pt

from os import makedirs
from os.path import abspath, dirname, join

# validation @ Ma = 0.73 (as in analyze_synchronization.ipynb)
U_INF = 242.16629  # m/s
ALPHA0 = 3.5  # deg
CHORD = 1  # m
F_B = 14.675  # Hz

ROOT = join(dirname(abspath(__file__)), "..")
CFD_PT = join(ROOT, "run", "data", "all_cl_and_ffts_scaled_zero_padding.pt")

# amplitude keys of the parameter study (in degree) and the save directory
CFD_KEYS = ["0.175", "0.35", "0.525", "0.7", "0.875"]

SAVE_DIR = join(ROOT, "run", "plots", "URANS_blockMesh",
                "synchronization_analysis_mesh_motion", "zero_padding")

# use latex fonts (as in the other post-processing scripts)
plt.style.use("default")
plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42, "figure.dpi": 360})


def main() -> None:
    """
    Load the aggregated lift-coefficient time series, compute the oscillation amplitude
    (delta c_L, peak-to-peak) for every amplitude-frequency combination and plot the
    three-dimensional response surface.

    :return: None
    :rtype: None
    """
    amplitudes = pt.load(CFD_PT, weights_only=False)

    # pitching frequency axis (normalized) and the delta c_L grid (peak-to-peak, as in the notebook)
    f_p = np.asarray(amplitudes[CFD_KEYS[0]]["f_p"], dtype=float) / F_B
    delta_cl = np.zeros((len(CFD_KEYS), len(f_p)))
    for i, key in enumerate(CFD_KEYS):
        cl = np.asarray(amplitudes[key]["cl_inter"], dtype=float)

        # delta c_L of every case: peak-to-peak of the fluctuation
        delta_cl[i] = cl.max(axis=1) - cl.min(axis=1)

    y_amp = np.asarray(CFD_KEYS, dtype=float) / ALPHA0
    y_grid, x_grid = np.meshgrid(y_amp, f_p, indexing="ij")

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x_grid, y_grid, delta_cl, cmap="viridis", rstride=1, cstride=1,
                    linewidth=0.3, edgecolor="black")

    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_zlabel(r"$\Delta c_L \quad [-]$")
    ax.view_init(elev=30, azim=-100)
    fig.tight_layout()
    makedirs(SAVE_DIR, exist_ok=True)
    plt.savefig(join(SAVE_DIR, "response_surface_cfd.png"))
    plt.savefig(join(SAVE_DIR, "response_surface_cfd.pdf"))
    plt.close(fig)
    print(f"saved -> {join(SAVE_DIR, 'response_surface_cfd.png')}")


if __name__ == "__main__":
    main()
