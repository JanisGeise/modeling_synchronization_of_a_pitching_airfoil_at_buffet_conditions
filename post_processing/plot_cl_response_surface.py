"""The three-dimensional response surface of the URANS pitching study with mesh motion: the
lift-coefficient oscillation amplitude (delta c_L, peak-to-peak of the fluctuation, as in the
notebook analyses) as function of the pitching frequency (normalized by the buffet frequency)
and the pitching amplitude (normalized by the mean angle of attack). The data is taken from
the aggregated spectra of the mesh-motion parameter study
(``run/data/all_cl_and_ffts_scaled_zero_padding.pt``), which contains the interpolated
lift-coefficient time series of all 135 amplitude-frequency combinations (5 amplitudes x
27 frequencies, 3 - 29 Hz).

The synchronization region around :math:`f_p/f_b = 1` appears as the characteristic
ridge/plateau structure of the response surface near the resonance.

Outputs: ``<output-root>/URANS_blockMesh/synchronization_analysis_mesh_motion/zero_padding/
response_surface_cfd.{png,pdf}`` plus the slidev variant (transparent PNG, dark theme) in
``slidev/``.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``.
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
STEM = "response_surface_cfd"


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the delta c_L response surface of the CFD study.")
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


def compute_delta_cl(data_root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the delta c_L grid (peak-to-peak of the fluctuation) of every amplitude-frequency
    combination together with the normalized axes.

    :param data_root: the data root holding the CFD cache
    :type data_root: str
    :return: the normalized pitching frequencies, the normalized amplitudes and the delta c_L
             grid, shape (N_amplitudes, N_frequencies)
    :rtype: tuple
    """
    amplitudes = pt.load(join(data_root, CFD_CACHE_NAME), weights_only=False)
    keys = [next(k for k in amplitudes if abs(float(k) - a) < 1e-6)
            for a in URANS_AMPLITUDES_DEG]

    # pitching frequency axis (normalized) and the delta c_L grid (peak-to-peak, as in the notebook)
    f_p = np.asarray(amplitudes[keys[0]]["f_p"], dtype=float) / F_B
    delta_cl = np.zeros((len(keys), len(f_p)))
    for i, key in enumerate(keys):
        cl = np.asarray(amplitudes[key]["cl_inter"], dtype=float)

        # delta c_L of every case: peak-to-peak of the fluctuation
        delta_cl[i] = cl.max(axis=1) - cl.min(axis=1)
    y_amp = np.asarray([float(k) for k in keys]) / ALPHA0_DEG
    return f_p, y_amp, delta_cl


def render_surface(f_p: np.ndarray, y_amp: np.ndarray, delta_cl: np.ndarray,
                   out_dir: str, slidev: bool = False) -> None:
    """
    Draw and export the three-dimensional response surface. The slidev variant inverts the
    surface edges to white (transparent background, dark theme).

    :param f_p: the normalized pitching frequencies
    :type f_p: np.ndarray
    :param y_amp: the normalized pitching amplitudes
    :type y_amp: np.ndarray
    :param delta_cl: the delta c_L grid
    :type delta_cl: np.ndarray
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
    ax.plot_surface(x_grid, y_grid, delta_cl, cmap="viridis", rstride=1, cstride=1,
                    linewidth=0.3, edgecolor="white" if slidev else "black")
    if slidev:
        # only the grid lines: the 3D panes stay transparent over the slide background
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.0, 0.0, 0.0, 0.0))

    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(r"$\Delta c_L \quad [-]$", rotation=90, labelpad=8)
    ax.view_init(elev=30, azim=-100)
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
    Resolve the roots, render the delta c_L response surface and export it, or log the plan
    in the dry run.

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

    f_p, y_amp, delta_cl = compute_delta_cl(data_root)
    makedirs(out_dir, exist_ok=True)
    render_surface(f_p, y_amp, delta_cl, out_dir)
    logger.info("saved %s.pdf/png to %s", STEM, out_dir)
    slidev_dir = join(out_dir, "slidev")
    makedirs(slidev_dir, exist_ok=True)
    render_surface(f_p, y_amp, delta_cl, slidev_dir, slidev=True)
    logger.info("saved the slidev variant to %s", slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
