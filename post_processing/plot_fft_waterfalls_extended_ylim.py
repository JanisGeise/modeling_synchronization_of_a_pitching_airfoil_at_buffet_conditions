r"""
    Extended-ordinate variant of the FFT waterfalls of the URANS pitching sweep, for BOTH
    FFT variants (zero-padding and no-zero-padding).

    The ``FFTs_vs_pitching_frequency_A*`` waterfalls of
    ``run/plots/URANS_blockMesh/synchronization_analysis_mesh_motion/`` show the
    ordinate :math:`f_{c_L} / f_b` only up to the first lock-in tongue
    (:math:`f_{c_L}/f_b \in [0, 2]`). This script re-plots the same spectra with the ordinate
    extended to :math:`f_{c_L}/f_b = 2.5` (abscissa cropped at :math:`f_p/f_b = 2`), so the
    harmonics of the pitching frequency (:math:`2 f_p, 3 f_p`) and the sideband families around
    the second buffet harmonic (:math:`2 f_b \pm f_p`) become visible.

    Two variants are written, each into its own catalogue directory:

    - ``zero_padding/``: the 4x zero-padded spectra are taken as stored in
      ``run/data/all_cl_and_ffts_scaled_zero_padding.pt`` (the exact
      ``analyze_synchronization.ipynb`` output - nothing is recomputed),
    - ``no_zero_padding/``: the spectra are recomputed from the stored ``c_L`` signals with
      ``zero_padding = 1`` (``nfft = N``, :math:`\Delta f = 1/T \approx 0.46` Hz), the pipeline
      of ``plot_fft_waterfalls_no_padding.py``.

    Both variants keep the DEPLOYED color limits (no colorbar in these figures - the norm is the
    color scale): ``(1e-9, 1e-6)`` for the zero-padding catalogue and ``(4e-9, 4e-6)`` for the
    no-zero-padding catalogue. The extended-ordinate band therefore shows only the stronger
    higher-harmonic lines: above :math:`2 f_b` the energy-scaled lines sit 2-4 decades below the
    main peaks and most of the band stays below the lower limit.

    The whole workflow runs on the local data cache and does NOT need the external drive
    mounted. Output: ``*_log_ylim2.5.png`` + ``.pdf`` (paper variant, black dotted
    :math:`f_{c_L} = f_b` line) and the slidev PNG in the ``slidev/`` sub-directory of each
    variant (white dotted line, visible on the dark styling).
"""
from os.path import abspath, dirname, join
import sys

import numpy as np
import torch as pt

ROOT = join(dirname(abspath(__file__)), "..")
sys.path.insert(0, join(ROOT, "modeling_synchronization"))

from utils import compute_fft
import analyze_synchronization_stuart_landau as sl

# local cache of the aggregated pitching study (the c_L signals of all cases)
CFD_PT = join(ROOT, "run", "data", "all_cl_and_ffts_scaled_zero_padding.pt")
CATALOGUE_DIR = join(ROOT, "run", "plots", "URANS_blockMesh",
                     "synchronization_analysis_mesh_motion")

# analysis window of the deployed figures (only used in the file name)
TSTAR_START, TSTAR_END = 150, 678

# extended ordinate limit, abscissa crop and the color norm of the two catalogue variants
YLIM = 2.5
XLIM = (0.2, 2.0)
NORM_LIMITS_ZP = (1e-9, 1e-6)
NORM_LIMITS_NOPAD = (4e-9, 4e-6)


def spectra_zero_padding(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pitching frequencies and stored (4x zero-padded) energy-scaled spectra of one amplitude.

    :param data: case dictionary of the amplitude (keys ``f_p``, ``f_cl``, ``a_cl``)
    :type data: dict
    :return: pitching frequencies in [Hz], FFT frequencies in [Hz] (2D, one row per case) and
             energy-scaled amplitudes (2D)
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    f_p = np.asarray(data["f_p"], dtype=float)
    order = np.argsort(f_p)
    return f_p[order], np.asarray(data["f_cl"], dtype=float)[order], \
        np.asarray(data["a_cl"], dtype=float)[order]


def spectra_no_zero_padding(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pitching frequencies and no-zero-padding energy-scaled spectra of one amplitude, recomputed
    from the stored :math:`c_L` signals (``nfft = N``), truncated to the plotted ordinate range.

    :param data: case dictionary of the amplitude (keys ``f_p``, ``cl_inter``)
    :type data: dict
    :return: pitching frequencies in [Hz], FFT frequencies in [Hz] and the energy-scaled
             amplitudes, shape (N_cases, N_frequencies_cl), one shared frequency axis
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    f_p = np.asarray(data["f_p"], dtype=float)
    order = np.argsort(f_p)
    f_cl = a_cl = None
    for i in order:
        cl = np.asarray(data["cl_inter"][i], dtype=float)
        cl = cl - cl.mean()
        f, a = compute_fft(cl, sl.DT, zero_padding=1)
        a = a / float((cl ** 2).sum())
        # keep only the plotted ordinate range (up to the ylim, with a small margin)
        m = f <= (YLIM + 0.05) * sl.F_B
        f, a = f[m], a[m]
        if f_cl is None:
            f_cl, a_cl = f, a
        else:
            a_cl = np.vstack([a_cl, a])
    return f_p[order], f_cl, a_cl


def main() -> None:
    """
    Plot all five amplitudes of the pitching sweep with the extended ordinate range, in the
    zero-padding and the no-zero-padding variant.

    :return: None
    :rtype: None
    """
    amplitudes = pt.load(CFD_PT, weights_only=False)
    variants = (("zero_padding", spectra_zero_padding, NORM_LIMITS_ZP),
                ("no_zero_padding", spectra_no_zero_padding, NORM_LIMITS_NOPAD))
    for name, spectra, norm_limits in variants:
        out_dir = join(CATALOGUE_DIR, name)
        slidev_dir = join(out_dir, "slidev")
        for a_str, data in amplitudes.items():
            f_p, f_cl, a_cl = spectra(data)
            base = (f"FFTs_vs_pitching_frequency_A{float(a_str):.3f}_pColorMesh_scaled_"
                    f"tstar_start_{TSTAR_START}_tStar_end_{TSTAR_END}_log_ylim{YLIM:g}")
            sl.plot_waterfall(f_p, f_cl, a_cl, join(out_dir, base + ".png"), overlay=True,
                              slidev=False, norm_limits=norm_limits, ylim=YLIM, xlim=XLIM,
                              fb_color="black")
            sl.plot_waterfall(f_p, f_cl, a_cl, join(slidev_dir, base + ".png"), overlay=True,
                              slidev=True, norm_limits=norm_limits, ylim=YLIM, xlim=XLIM,
                              fb_color="white")
            print(f"[{name}] waterfall written: {base} (+pdf) and the slidev variant")


if __name__ == "__main__":
    main()
