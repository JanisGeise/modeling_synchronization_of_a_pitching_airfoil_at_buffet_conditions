r"""
    V2 of the A0.875 FFT comparison figure (``FFTs_vs_pitching_frequency_A0.875_CFD_comparison_no_lines``)
    with a raised color-scale floor: vmin 5e-9 instead of the deployed 1e-9, everything else
    identical. Created for the vmin comparison; the deployed v1 stays in place.
"""
import sys
import numpy as np
from os import makedirs
from os.path import join, dirname, abspath

ROOT = dirname(dirname(abspath(__file__)))
for _d in (join(ROOT, "modeling_synchronization"), join(ROOT, "post_processing")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import plot_fft_comparison_extended_no_padding as base
import analyze_synchronization_stuart_landau_extended as ext

AMPLITUDE = 0.875
SAVE_PNG = join(ext.FIG_DIR_PADDLED,
                "FFTs_vs_pitching_frequency_A0.875_CFD_comparison_no_lines_v2.png")


def main() -> None:
    makedirs(dirname(SAVE_PNG), exist_ok=True)
    catalogue = ext.pt.load(ext.CFD_PT, weights_only=False)
    data = catalogue["0.875"]
    f_p_cfd = np.asarray(data["f_p"], dtype=float)
    order = np.argsort(f_p_cfd)
    f_p_cfd, f_cfd = f_p_cfd[order], np.asarray(data["f_cl"], dtype=float)[order]
    a_cfd = np.asarray(data["a_cl"], dtype=float)[order]
    d = np.load(join(ext.DATA_DIR,
                     f"spectra_model_{ext.MODEL_TAG}_A{AMPLITUDE:.3f}_scaled.npz"))
    f_model = np.asarray(d["f_cl_cfd"], dtype=float)
    a_model = np.asarray(d["a_cl_cfd_length"], dtype=float)
    amplitudes_deg = [float(a) for a in ext.AMPLITUDES]
    ext.plot_comparison(f_p_cfd, f_cfd, a_cfd,
                        np.asarray(d["f_p"], dtype=float), f_model, a_model,
                        SAVE_PNG, overlay=False, slidev=False,
                        norm_limits=(5e-9, 1e-6))
    print(f"saved {SAVE_PNG} (+pdf)")


if __name__ == "__main__":
    main()
