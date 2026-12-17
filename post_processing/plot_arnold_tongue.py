"""The analytic-overlay Arnold tongue figure of the URANS pitching study: the CFD lock
markers with the analytic model overlay (owner decisions 2026-12-16 and 2026-12-17):

- ``Arnold_tongue_analytic_CFD.{png,pdf}`` - the CFD map with the analytic model overlay:
  the lock-in wedges of the identified model (their Herrmann et al. (2020) Eqs. (7) and (8)
  width relations with the adopted coefficients), drawn beneath the markers.

The figure is exported as PNG and vector PDF plus the slidev variant (transparent PNG,
dark theme) in ``slidev/``, written to the model directory
``<output-root>/synchronization_analysis_4_stuart_landau_extended/s_from_unforced/`` -
the model figures belong in the model directories, so model and CFD stay cleanly
separated (owner decision 2026-12-17, reverting the same-day lock-in-copy experiment).
The CFD-only lock maps per criterion are rendered by
``post_processing/plot_locking_response.py`` into the criterion directories of
``urans_locking_classification/``. The stacked CFD-vs-model comparison figure is
discontinued (single-panel figures only).

The data comes from the persisted stores only: the deployed classification table (the CFD
lock map) and the adopted coefficients (the wedge slopes) - no model calls. The script is
modular: the data loading, the wedge and marker drawing and the two render entry points are
separate functions.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from figure_style import apply_style
from utils import load_locking_table

from constants import (ALPHA0_DEG, CFD_CACHE_NAME, CHORD, EXTENDED_COEFF_CSV_SUBPATH, F_B,
                       URANS_AMPLITUDES_DEG)
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT,
                              check_output_guard, load_coefficients, resolve_root)

logger = logging.getLogger(__name__)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the Arnold tongue figures.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the figures (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def load_arnold_data(data_root: str) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """
    Load the CFD lock map from the classification table under the data root: the pitching
    frequencies, the locking flags and the amplitudes of every catalogue amplitude.

    :param data_root: the data root holding ``model_derived/locking_table/spectral.csv``
    :type data_root: str
    :return: the pitching frequencies in [Hz], the locking flags and the amplitudes in [deg],
             one array/value per amplitude
    :rtype: tuple
    """
    locking = load_locking_table(data_root)
    amplitudes = [float(a) for a in URANS_AMPLITUDES_DEG]
    f_p_cases, sync_cases = [], []
    for a_deg in amplitudes:
        a_str = next(k[0] for k in locking if abs(float(k[0]) - a_deg) < 1e-6)
        f_p_cfd = np.array([float(k[1]) for k in sorted(
            (k for k in locking if k[0] == a_str), key=lambda kv: float(kv[1]))], dtype=float)
        rows = [locking[(a_str, f_p)] for f_p in f_p_cfd]
        f_p_cases.append(f_p_cfd)
        sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
    return f_p_cases, sync_cases, amplitudes


def compute_slopes(data_root: str) -> dict:
    """
    Compute the tongue slopes of the identified model from the fitted coefficients (the
    width relations of Herrmann et al. (2020), Eqs. (7) and (8), with the real-sine Fourier
    component). The fitted parameters are read from the identified-coefficients CSV that the
    model fitting generates.

    :param data_root: the data root holding the identified-coefficients CSV
    :type data_root: str
    :return: the tongue slopes in [Hz/deg] with the keys "1:1", "2:1" and "1:2"
    :rtype: dict
    """
    coef = load_coefficients(join(data_root, EXTENDED_COEFF_CSV_SUBPATH))
    r_star = np.sqrt(coef["lambda"])
    scale = np.sqrt(1.0 + coef["beta"] ** 2)
    return {"1:1": coef["F1_1"] * scale / (4.0 * np.pi * r_star),
            "2:1": coef["F1_2"] * scale / (8.0 * np.pi * r_star),
            "1:2": coef["F2_1"] * scale / (2.0 * np.pi)}


def draw_wedges(ax: plt.Axes, slopes: dict, ylim: float) -> None:
    """
    Draw the analytic lock-in wedges beneath the markers: the shaded wedges plus thin flank
    lines built from the identified tongue slopes (the style of the CFD overlay figure).

    :param ax: axes to draw the wedges on
    :type ax: plt.Axes
    :param slopes: the tongue slopes in [Hz/deg] with the keys "1:1", "2:1" and "1:2"
    :type slopes: dict
    :param ylim: the ordinate limit the wedges span (in A_p/alpha_0 units)
    :type ylim: float
    :return: None
    :rtype: None
    """
    a_deg = np.linspace(0.0, ylim * ALPHA0_DEG, 60)
    tongues = [("1:1", F_B, slopes["1:1"], "tab:blue"),
               ("2:1", F_B / 2.0, slopes["2:1"], "tab:orange"),
               ("1:2", 2.0 * F_B, slopes["1:2"], "tab:green")]
    for name, center, k, color in tongues:
        ax.fill_betweenx(a_deg / ALPHA0_DEG, (center - k * a_deg) / F_B,
                         (center + k * a_deg) / F_B,
                         color=color, alpha=0.30, linewidth=0, zorder=1)
        for sign in (-1.0, 1.0):
            ax.plot((center + sign * k * a_deg) / F_B, a_deg / ALPHA0_DEG, color=color,
                    linewidth=0.8, alpha=0.6, zorder=2)


def draw_markers(ax: plt.Axes, f_p_cases: list[np.ndarray], sync_cases: list[np.ndarray],
                 amplitudes: list[float], label: bool, markersize: float,
                 ylim: float) -> None:
    """
    Draw the lock map markers of one data source on one axes: the synchronization
    classification of every (amplitude, frequency) case scattered over the amplitude-frequency
    plane with the deployed marker convention: blue circles for synchronized cases and red
    crosses for unsynchronized ones.

    :param ax: axes to draw the markers on
    :type ax: plt.Axes
    :param f_p_cases: pitching frequencies of the cases of every amplitude in [Hz]
    :type f_p_cases: list[np.ndarray]
    :param sync_cases: locking flag of the cases of every amplitude
    :type sync_cases: list[np.ndarray]
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param label: attach the legend labels to the markers of the first amplitude
    :type label: bool
    :param markersize: marker size in points$^2$
    :type markersize: float
    :param ylim: the ordinate limit (in A_p/alpha_0 units)
    :type ylim: float
    :return: None
    :rtype: None
    """
    for j, (f_p, sync) in enumerate(zip(f_p_cases, sync_cases)):
        f_p = np.asarray(f_p, dtype=float)
        sync = np.asarray(sync, dtype=bool)
        y = amplitudes[j] / ALPHA0_DEG
        lbl = label and j == 0
        ax.scatter(f_p[sync] / F_B, np.full(int(sync.sum()), y), marker="o", color="C0",
                   s=markersize,
                   label=r"$\mathrm{synchronization}$" if lbl else None)
        ax.scatter(f_p[~sync] / F_B, np.full(int((~sync).sum()), y), marker="x", color="red",
                   s=markersize,
                   label=r"$\mathrm{no~synchronization}$" if lbl else None)
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_xlim(0.2, 2)
    ax.set_ylim(0, ylim)


def render_arnold(f_p_cases: list[np.ndarray], sync_cases: list[np.ndarray],
                  amplitudes: list[float], slopes: dict | None, stem: str,
                  slidev: bool = False, markersize: float = 26.0) -> None:
    """
    Draw and export one Arnold tongue figure: the CFD lock map with (or, without the slopes,
    without) the analytic model overlay. The paper variant is exported as PNG and vector PDF
    with a light styling; the slidev variant as a transparent PNG with the dark styling.

    :param f_p_cases: pitching frequencies of the cases of every amplitude in [Hz]
    :type f_p_cases: list[np.ndarray]
    :param sync_cases: locking flag of the cases of every amplitude
    :type sync_cases: list[np.ndarray]
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param slopes: the tongue slopes for the analytic overlay, or None for the CFD-only version
    :type slopes: dict | None
    :param stem: the output stem without the suffix (the PDF/PNG pair is derived from it)
    :type stem: str
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 1.9))
    ylim = 0.3
    if slopes is not None:
        draw_wedges(ax, slopes, ylim)
    draw_markers(ax, f_p_cases, sync_cases, amplitudes, label=True, markersize=markersize,
                 ylim=ylim)
    fig.tight_layout()
    legend = fig.legend(loc="upper center", ncols=2)
    if slidev and legend is not None:
        # the slidev legend keeps a visible frame edge while its face stays transparent
        legend.get_frame().set_facecolor("none")
        legend.get_frame().set_edgecolor("0.75")

    # dynamic legend-bbox top margin and the bottom margin of the deployed Arnold map
    # (urans_locking_classification): keeps the legend clear of the axes and the x-label unclipped
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.04)
    fig.subplots_adjust(top=top, bottom=0.30)
    if slidev:
        fig.savefig(stem + ".png", transparent=True)
    else:
        fig.savefig(stem + ".png", facecolor="white")
        fig.savefig(stem + ".pdf", facecolor="white", dpi=300)
    plt.close(fig)


def main() -> None:
    """
    Resolve the roots, render the two Arnold tongue versions and export them, or log the
    plan in the dry run.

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

    out_urans = join(output_root, "urans_locking_classification")
    out_model = join(output_root, "synchronization_analysis_4_stuart_landau_extended",
                     "s_from_unforced")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        logger.info("would read the deployed classification table")
        logger.info("would write %s", join(out_model, "Arnold_tongue_analytic_CFD.pdf"))
        logger.info("would write %s", join(out_model, "Arnold_tongue_analytic_CFD.png"))
        logger.info("would write %s", join(out_model, "slidev", "Arnold_tongue_analytic_CFD.png"))
        return

    f_p_cases, sync_cases, amplitudes = load_arnold_data(data_root)
    slopes = compute_slopes(data_root)
    logger.info("the tongue slopes: 1:1 = %.2f, 2:1 = %.2f, 1:2 = %.2f Hz/deg",
                slopes["1:1"], slopes["2:1"], slopes["1:2"])
    makedirs(join(out_model, "slidev"), exist_ok=True)
    render_arnold(f_p_cases, sync_cases, amplitudes, slopes,
                  join(out_model, "Arnold_tongue_analytic_CFD"), slidev=False)
    render_arnold(f_p_cases, sync_cases, amplitudes, slopes,
                  join(out_model, "slidev", "Arnold_tongue_analytic_CFD"), slidev=True)
    logger.info("saved Arnold_tongue_analytic_CFD.{pdf,png} (+ slidev) to %s", out_model)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
