r"""
    V2 of the mean amplitude-response comparison figure
    (``herrmann_mean_amplitude_response_comparison_no_lines``) normalised by the unforced
    limit-cycle amplitude :math:`r_\star = \sqrt{\lambda}`, analogous to the
    :math:`r/r_0` axis of Herrmann et al. (2020, Fig. 5a,d). Everything else matches the
    deployed no-lines variant (same markers, model window and layout); the deployed v1
    stays in place.
"""
import sys
import numpy as np
from os import makedirs
from os.path import join, dirname, abspath

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau_extended as ext
from analyze_synchronization_stuart_landau import AMPLITUDES

SAVE_PNG = join(ext.FIG_DIR_PADDLED,
                "herrmann_mean_amplitude_response_comparison_no_lines_v2.png")


def main() -> None:
    makedirs(dirname(SAVE_PNG), exist_ok=True)
    amplitudes_cfd = ext.pt.load(ext.CFD_PT, weights_only=False)
    locking_cfd = ext.load_locking_table()
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    cfd_f_p_cases, cfd_sync_cases, cfd_r_line_cases = [], [], []
    model_f_p, model_r_line_cases, model_sync_cases = None, [], []
    r_star = None
    for a_str in AMPLITUDES:
        cfd = amplitudes_cfd[a_str]
        f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
        rows = [locking_cfd[(a_str, float(f_p))] for f_p in f_p_cfd]
        cfd_f_p_cases.append(f_p_cfd)
        cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
        cfd_r_line_cases.append(np.array([row["r_line"] for row in rows], dtype=float))
        d = np.load(join(ext.DATA_DIR,
                         f"spectra_model_{ext.MODEL_TAG}_padding_A{float(a_str):.3f}_scaled.npz"))
        if r_star is None:
            r_star = float(np.sqrt(float(d["lam"])))
            model_f_p = np.asarray(d["f_p"], dtype=float)
        model_r_line_cases.append(np.asarray(d["r_line_cfd"], dtype=float) / r_star)
        model_sync_cases.append(np.asarray(d["locked_cfd"], dtype=bool))
    cfd_r_line_cases = [vals / r_star for vals in cfd_r_line_cases]
    ext.plot_mean_response_comparison(
        cfd_f_p_cases, cfd_r_line_cases, cfd_sync_cases, model_f_p,
        model_r_line_cases, model_sync_cases, amplitudes_deg, SAVE_PNG,
        r"$r_{c_L} \, / \, r_\star \quad [-]$", "Stuart-Landau (extended)",
        reference_lines=False, ylabel_pad=6.0, ylim_top=2.6)
    print(f"saved {SAVE_PNG} (+pdf)")


if __name__ == "__main__":
    main()
