r"""
    Regenerates the no-zero-padding FFT waterfall figures of the URANS pitching sweep in
    ``run/plots/URANS_blockMesh/synchronization_analysis_mesh_motion/no_zero_padding/``
    with the current analysis workflow, replacing the stale window variants:

    - one waterfall per pitching amplitude (all five), for the deployed analysis window
      :math:`\tau \in [150, 678]`, computed WITHOUT zero-padding (``nfft = N``,
      :math:`\Delta f = 1/T \approx 0.45` Hz) and with the catalogue energy scaling
      (:math:`a \leftarrow a / \sum_i (c_{L,i} - \bar{c}_L)^2`, the ``_scaled`` convention),
    - the waterfall color norm is scaled by 4x (the line energy sits in ~4x fewer bins without
      zero-padding, so the peaks are ~4x higher),
    - the stale window variants (``145_485``, ``150_581``) and the retired amplitude-based
      Arnold maps are removed; the deployed Herrmann frequency-locking Arnold map (same window)
      is copied in as the synchronization figure of the directory.

    Run with the pitching venv (local data cache, no external drive needed).
"""
import numpy as np
import torch as pt
import shutil

from os.path import abspath, dirname, join, exists
import sys

ROOT = join(dirname(abspath(__file__)), "..")
sys.path.insert(0, join(ROOT, "modeling_synchronization"))

from utils import compute_fft
import analyze_synchronization_stuart_landau as sl

# catalogue cache with all pitching cases (window tau in [150, 678] already applied)
CFD_PT = join(ROOT, "run", "data",
              "all_cl_and_ffts_scaled_zero_padding.pt")
OUT_DIR = join(ROOT, "run", "plots", "URANS_blockMesh",
               "synchronization_analysis_mesh_motion", "no_zero_padding")
HERRMANN_ARNOLD = join(ROOT, "run", "plots", "urans_locking_classification",
                       "spectral_peak_criterion", "herrmann_arnold_tongues.png")
F_B = sl.F_B
TSTAR_START, TSTAR_END = 150, 678
AMPLITUDES = ["0.175", "0.35", "0.525", "0.7", "0.875"]


def main() -> None:
    """
    Compute the no-zero-padding, energy-scaled spectra of all amplitudes and write the current
    waterfall figures; prune the stale window variants and the retired Arnold maps.

    :return: None
    :rtype: None
    """
    amplitudes_cfd = pt.load(CFD_PT, weights_only=False)
    for a_str in AMPLITUDES:
        data = amplitudes_cfd[a_str]
        f_p_all = np.asarray(data["f_p"])
        order = np.argsort(f_p_all)
        f_p_all = f_p_all[order]
        f_cl = a_cl = None
        for i in order:
            cl = np.asarray(data["cl_inter"][i], dtype=float)
            cl = cl - cl.mean()
            f, a_raw = compute_fft(cl, ext_dt := 1e-6, zero_padding=1)
            energy = float((cl**2).sum())
            a = a_raw / energy
            # restrict to the waterfall range (the axes show 0 - 2 f_b)
            m = f <= 2.05 * F_B
            f, a = f[m], a[m]
            if f_cl is None:
                f_cl, a_cl = f, a
            else:
                a_cl = np.vstack([a_cl, a])
        base = (f"FFTs_vs_pitching_frequency_A{float(a_str):.3f}_pColorMesh_scaled_"
                f"tstar_start_{TSTAR_START}_tStar_end_{TSTAR_END}_log")
        save_path = join(OUT_DIR, base + ".png")
        sl.plot_waterfall(f_p_all, f_cl, a_cl, save_path, overlay=True, slidev=False,
                          norm_limits=(4e-9, 4e-6))
        # slidev variant (replaces the historical _v0 iteration; same name convention)
        slidev_path = join(OUT_DIR, "slidev", base + "_v0.png")
        sl.plot_waterfall(f_p_all, f_cl, a_cl, slidev_path, overlay=True, slidev=True,
                          norm_limits=(4e-9, 4e-6))
        print(f"waterfall written: {save_path} (+pdf) and the slidev variant")

    # the retired amplitude-based Arnold maps and the stale window variants -> replaced/removed
    # (only the Arnold map and the frequency sweeps of the current window remain)
    import os
    for stale in ("Arnold_analysis_tstar_start_145_tStar_end_485.png",
                  "Arnold_analysis_tstar_start_150_tStar_end_581.png",
                  "Arnold_analysis_tstar_start_150_tStar_end_678.png",
                  "FFTs_vs_pitching_frequency_A0.175_pColorMesh_scaled_tstar_start_145_tStar_end_485.png",
                  "FFTs_vs_pitching_frequency_A0.35_pColorMesh_scaled_tstar_start_150_tStar_end_678_log.png",
                  "FFTs_vs_pitching_frequency_A0.35_pColorMesh_scaled_tstar_start_150_tStar_end_678_log.pdf",
                  "FFTs_vs_pitching_frequency_A0.350_pColorMesh_scaled_tstar_start_145_tStar_end_485.png",
                  "FFTs_vs_pitching_frequency_A0.350_pColorMesh_scaled_tstar_start_150_tStar_end_581_log.png",
                  "FFTs_vs_pitching_frequency_A0.525_pColorMesh_scaled_tstar_start_145_tStar_end_485.png",
                  "FFTs_vs_pitching_frequency_A0.525_pColorMesh_scaled_tstar_start_150_tStar_end_581_log.png",
                  "FFTs_vs_pitching_frequency_A0.700_pColorMesh_scaled_tstar_start_145_tStar_end_485.png",
                  "FFTs_vs_pitching_frequency_A0.700_pColorMesh_scaled_tstar_start_150_tStar_end_581_log.png",
                  "FFTs_vs_pitching_frequency_A0.7_pColorMesh_scaled_tstar_start_150_tStar_end_678_log.png",
                  "FFTs_vs_pitching_frequency_A0.7_pColorMesh_scaled_tstar_start_150_tStar_end_678_log.pdf",
                  "FFTs_vs_pitching_frequency_A0.875_pColorMesh_scaled_tstar_start_145_tStar_end_485.png",
                  "FFTs_vs_pitching_frequency_A0.875_pColorMesh_scaled_tstar_start_150_tStar_end_581_log.png"):
        stale_path = join(OUT_DIR, stale)
        if exists(stale_path):
            os.remove(stale_path)
            print(f"removed stale: {stale}")
    # same file name as the zero-padding final (the content is the new Herrmann criterion)
    shutil.copy(HERRMANN_ARNOLD, join(OUT_DIR, f"Arnold_analysis_tstar_start_{TSTAR_START}_tStar_end_{TSTAR_END}.png"))
    shutil.copy(HERRMANN_ARNOLD, join(OUT_DIR, "slidev", f"Arnold_analysis_tstar_start_{TSTAR_START}_tStar_end_{TSTAR_END}.png"))
    # the non-log slidev iterations of the old runs are removed (the zero-padding slidev set has
    # only the _log variants of the current window)
    for a_str in AMPLITUDES:
        for suffix in ("_v0.png",):
            stale_path = join(OUT_DIR, "slidev", f"FFTs_vs_pitching_frequency_A{float(a_str):.3f}"
                                              f"_pColorMesh_scaled_tstar_start_{TSTAR_START}"
                                              f"_tStar_end_{TSTAR_END}{suffix}")
            if exists(stale_path):
                os.remove(stale_path)
                print(f"removed stale slidev: {stale_path}")
    print(f"deployed Herrmann Arnold map copied into {OUT_DIR} (new workflow criterion)")


if __name__ == "__main__":
    main()
