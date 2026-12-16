"""The three-dimensional response surface of the URANS pitching study with mesh motion based
on the FFT of the lift coefficient: the amplitude of the buffet-frequency peak (a_b, converted
back from the energy-scaled spectra to the physical amplitude) as function of the pitching
frequency (normalized by the buffet frequency) and the pitching amplitude (normalized by the
mean angle of attack). The data is taken from the aggregated spectra of the mesh-motion
parameter study (``run/data/all_cl_and_ffts_scaled_zero_padding.pt``), which contains the
interpolated lift-coefficient time series and the energy-scaled spectra (Welch periodogram,
boxcar window, nperseg = N, 4x zero-padding) of all 135 amplitude-frequency combinations
(5 amplitudes x 27 frequencies, 3 - 29 Hz).

In contrast to the time-domain response surface (``plot_cl_response_surface.py``, delta c_L),
the spectral amplitude of the buffet peak collapses in the synchronization region (amplitude
death of the quasiperiodic motion), so the ridge of the unforced buffet disappears where the
pitching locks the shedding.

Outputs: ``<output-root>/URANS_blockMesh/synchronization_analysis_mesh_motion/zero_padding/
response_surface_fft_cfd.{png,pdf}`` plus the slidev variant (transparent PNG, dark theme) in
``slidev/``.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the deployed
``run/plots/`` tree. The shared constants come from ``constants.py``.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
import torch as pt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import analyze_synchronization_stuart_landau as sl

from constants import ALPHA0_DEG, CFD_CACHE_NAME, CHORD, F_B, U_INF, URANS_AMPLITUDES_DEG
from script_interface import DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard, \
    resolve_root

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = join("URANS_blockMesh", "synchronization_analysis_mesh_motion", "zero_padding")
STEM = "response_surface_fft_cfd"

# half-width of the window around f_b for the buffet peak (as in classify_synchronization of
# analyze_synchronization_stuart_landau.py)
BUFFET_WINDOW = 8e-2  # Hz


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the FFT response surface of the CFD study.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the figure (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def compute_buffet_amplitudes(data_root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert the energy-scaled buffet-peak amplitude of every amplitude-frequency combination
    back to the physical amplitude and assemble the grid with the normalized axes.

    :param data_root: the data root holding the CFD cache
    :type data_root: str
    :return: the normalized pitching frequencies, the normalized amplitudes and the buffet-peak
             amplitude grid, shape (N_amplitudes, N_frequencies)
    :rtype: tuple
    """
    amplitudes = pt.load(join(data_root, CFD_CACHE_NAME), weights_only=False)
    keys = [next(k for k in amplitudes if abs(float(k) - a) < 1e-6)
            for a in URANS_AMPLITUDES_DEG]

    # pitching frequency axis (normalized) and the buffet-peak amplitude grid
    f_p = np.asarray(amplitudes[keys[0]]["f_p"], dtype=float) / F_B
    a_b = np.zeros((len(keys), len(f_p)))
    for i, key in enumerate(keys):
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
    y_amp = np.asarray([float(k) for k in keys]) / ALPHA0_DEG
    return f_p, y_amp, a_b


def render_surface(f_p: np.ndarray, y_amp: np.ndarray, a_b: np.ndarray,
                   out_dir: str, slidev: bool = False) -> None:
    """
    Draw and export the three-dimensional response surface. The slidev variant inverts the
    surface edges to white (transparent background, dark theme).

    :param f_p: the normalized pitching frequencies
    :type f_p: np.ndarray
    :param y_amp: the normalized pitching amplitudes
    :type y_amp: np.ndarray
    :param a_b: the buffet-peak amplitude grid
    :type a_b: np.ndarray
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :return: None
    :rtype: None
    """
    sl.apply_style(slidev)
    y_grid, x_grid = np.meshgrid(y_amp, f_p, indexing="ij")

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x_grid, y_grid, a_b, cmap="viridis", rstride=1, cstride=1,
                    linewidth=0.3, edgecolor="white" if slidev else "black")
    if slidev:
        # only the grid lines: the 3D panes stay transparent over the slide background
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.0, 0.0, 0.0, 0.0))

    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(r"$a_b \quad [-]$", rotation=90, labelpad=8)
    ax.set_title(r"amplitude of the $c_L$ spectrum at the buffet frequency $f_b$")
    ax.view_init(elev=35, azim=-120)
    fig.tight_layout()
    stem = join(out_dir, STEM)
    if slidev:
        fig.savefig(stem + ".png", transparent=True)
    else:
        fig.savefig(stem + ".png")
        fig.savefig(stem + ".pdf")
    plt.close(fig)


def main() -> None:
    """
    Resolve the roots, render the FFT response surface and export it, or log the plan in
    the dry run.

    :return: None
    :rtype: None
    """
    args = parse_args()
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, _ = resolve_root(args.data_root, "PITCHING_DATA_ROOT", DEFAULT_DATA_ROOT)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(output_root, output_redirected)
    logger.info("output root: %s", output_root)
    logger.info("data root:   %s", data_root)

    cfd_cache = join(data_root, CFD_CACHE_NAME)
    out_dir = join(output_root, OUTPUT_SUBDIR)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(cfd_cache):
            logger.error("the CFD cache %s does not exist", cfd_cache)
            raise SystemExit(1)
        logger.info("would read the CFD cache %s", cfd_cache)
        logger.info("would write %s", join(out_dir, STEM + ".pdf"))
        logger.info("would write %s", join(out_dir, STEM + ".png"))
        logger.info("would write %s", join(out_dir, "slidev", STEM + ".png"))
        return

    f_p, y_amp, a_b = compute_buffet_amplitudes(data_root)
    makedirs(out_dir, exist_ok=True)
    render_surface(f_p, y_amp, a_b, out_dir)
    logger.info("saved %s.pdf/png to %s", STEM, out_dir)
    slidev_dir = join(out_dir, "slidev")
    makedirs(slidev_dir, exist_ok=True)
    render_surface(f_p, y_amp, a_b, slidev_dir, slidev=True)
    logger.info("saved the slidev variant to %s", slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
