"""
    Implements the three-dimensional response surface of the URANS pitching study with mesh
    motion based on the FFT of the lift coefficient: the amplitude of the buffet-frequency peak
    (a_b, converted back from the energy-scaled spectra to the physical amplitude) as function of
    the pitching frequency (normalized by the buffet frequency) and the pitching amplitude
    (normalized by the mean angle of attack). The data is taken from the aggregated spectra of
    the mesh-motion parameter study (``all_cl_and_ffts_scaled_zero_padding.pt`` on the external
    drive), which contains the interpolated lift-coefficient time series and the energy-scaled
    spectra (Welch periodogram, boxcar window, nperseg = N, 4x zero-padding) of all
    135 amplitude-frequency combinations (5 amplitudes x 27 frequencies, 3 - 29 Hz).

    In contrast to the time-domain response surface (``plot_cl_response_surface.py``, delta c_L),
    the spectral amplitude of the buffet peak collapses in the synchronization region
    (amplitude death of the quasiperiodic motion), so the ridge of the unforced buffet
    disappears where the pitching locks the shedding.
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

# half-width of the window around f_b for the buffet peak (as in classify_synchronization of
# analyze_synchronization_stuart_landau.py)
BUFFET_WINDOW = 8e-2  # Hz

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
    Load the aggregated lift-coefficient time series and spectra, convert the energy-scaled
    buffet-peak amplitude of every amplitude-frequency combination back to the physical amplitude
    and plot the three-dimensional response surface of the FFT results.

    :return: None
    :rtype: None
    """
    amplitudes = pt.load(CFD_PT, weights_only=False)

    # pitching frequency axis (normalized) and the buffet-peak amplitude grid
    f_p = np.asarray(amplitudes[CFD_KEYS[0]]["f_p"], dtype=float) / F_B
    a_b = np.zeros((len(CFD_KEYS), len(f_p)))
    for i, key in enumerate(CFD_KEYS):
        f_cl = np.asarray(amplitudes[key]["f_cl"], dtype=float)
        a_cl = np.asarray(amplitudes[key]["a_cl"], dtype=float)

        for j in range(len(f_p)):
            # energy of the signal and record length, to undo the energy scaling of the spectra
            # (a_cl = PSD / E, hence the physical peak amplitude = sqrt(2 * a_cl * E / T), as in
            # analyze_synchronization_stuart_landau.py)
            cl = np.asarray(amplitudes[key]["cl_inter"][j], dtype=float)
            energy = ((cl - cl.mean())**2).sum()
            t_record = len(cl) * (np.asarray(amplitudes[key]["t_inter"][j], dtype=float)[1]
                                  - np.asarray(amplitudes[key]["t_inter"][j], dtype=float)[0])

            # maximum of the spectrum within the window around the buffet frequency
            idx_buffet = np.abs(f_cl[j] - F_B) < BUFFET_WINDOW
            a_b[i, j] = np.sqrt(2.0 * a_cl[j, idx_buffet].max() * energy / t_record)

    y_amp = np.asarray(CFD_KEYS, dtype=float) / ALPHA0
    y_grid, x_grid = np.meshgrid(y_amp, f_p, indexing="ij")

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x_grid, y_grid, a_b, cmap="viridis", rstride=1, cstride=1,
                    linewidth=0.3, edgecolor="black")

    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_zlabel(r"$a_b \quad [-]$")
    ax.set_title(r"amplitude of the $c_L$ spectrum at the buffet frequency $f_b$")
    ax.view_init(elev=25, azim=-90)
    fig.tight_layout()
    makedirs(SAVE_DIR, exist_ok=True)
    plt.savefig(join(SAVE_DIR, "response_surface_fft_cfd.png"))
    plt.savefig(join(SAVE_DIR, "response_surface_fft_cfd.pdf"))
    plt.close(fig)
    print(f"saved -> {join(SAVE_DIR, 'response_surface_fft_cfd.png')}")


if __name__ == "__main__":
    main()
