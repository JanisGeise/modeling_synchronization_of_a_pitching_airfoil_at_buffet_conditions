"""Generate the rung-1 figure ``slReconstruction``: the raw unpitched URANS lift record
with the unforced Stuart-Landau reconstruction overlaid.

The figure is the first rung of the model-complexity ladder (the unforced oscillator, no
forcing term): it shows that the identified unforced parameters reproduce the measured
buffet oscillation - amplitude (the limit-cycle radius :math:`r_0 = \\sqrt{\\sigma_r/l_r}`,
the dotted lines) and frequency (the phase-matched overlay) - over the full record
including the initialization transient.

Recipe (the preserved generator; the original ad-hoc script was rebuilt from the deployed
figure and this recipe):

- the raw lift record of the unpitched simulation under the data root, the transient
  included, plotted as the gray line;
- the reconstruction :math:`c_L = \\bar c_L + r_0 \\cos(\\sigma_i (t - t_0) + \\varphi_0)`
  with the identified :math:`\\sigma` and :math:`l` (the coefficients CSV) and the
  phase matched at the settled-window start (the least-squares projection of the settled
  fluctuation onto the identified frequency), back-extrapolated over the full record;
- the dotted lines at :math:`\\bar c_L \\pm r_0` with the white-backed :math:`\\pm r_0`
  annotation at the right edge;
- the legend above the axes (upper center, two entries), the line width 1.4, the limits
  aligned with the data (the y-limits 0.8 to 1.04), the two-format export.

Outputs: ``<output-root>/synchronization_analysis_1_unforced/slReconstruction.{pdf,png}``
(the catalogue home). The report copy is curated by the owner and is no longer written.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). The defaults reproduce the deployed tree. A redirected
run (an explicit output root) refuses to write anywhere under the deployed ``run/plots/``
tree. The coefficients CSV is read from the redirected output root when present there and
from the deployed single-harmonic directory otherwise (a logged warning marks the
fallback). The numerical constants come from ``constants.py``; the loaders and the
style/export helpers come from the model-side ``utils.py`` and ``figure_style.py``.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from figure_style import apply_style
from utils import load_force_coeffs

from constants import CHORD, TAU_FIT_UNPITCHED, U_INF
from script_interface import (DEFAULT_DATA_ROOT, COEFF_CSV_SUBPATH, DEPLOYED_PLOTS_ROOT,
                              UNPITCHED_SUBPATH, check_output_guard, load_coefficients,
                              resolve_coefficients_csv, resolve_root)

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "synchronization_analysis_1_unforced"
LINE_WIDTH = 1.4
Y_LIMS = (0.80, 1.04)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the rung-1 unforced reconstruction figure.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the figure (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def plot_reconstruction(tau: np.ndarray, cy: np.ndarray, c_rec: np.ndarray,
                        c_bar: float, r_star: float, slidev: bool = False) -> plt.Figure:
    """
    Draw the reconstruction figure from the loaded record and the overlay signal. The
    slidev variant inverts the black annotation elements to white (transparent background,
    dark theme).

    :param tau: the convective time of the full unpitched record
    :type tau: np.ndarray
    :param cy: the raw lift record of the unpitched simulation
    :type cy: np.ndarray
    :param c_rec: the reconstruction back-extrapolated over the full record
    :type c_rec: np.ndarray
    :param c_bar: the mean lift of the settled window
    :type c_bar: float
    :param r_star: the identified limit-cycle radius
    :type r_star: float
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :return: the finished figure
    :rtype: plt.Figure
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 3))

    # the raw record, the reconstruction and the limit-cycle amplitude lines
    ax.plot(tau, cy, color="0.6", lw=LINE_WIDTH, label="URANS", zorder=2)
    ax.plot(tau, c_rec, color="C0", lw=LINE_WIDTH, label="Stuart–Landau", zorder=3)
    amplitude_color = "white" if slidev else "k"
    for sign in (+1.0, -1.0):
        ax.axhline(c_bar + sign * r_star, color=amplitude_color, lw=0.8, ls=":", zorder=1)
    # the <-> arrow and the r_star label right outside the axes mark the span where r_star
    # is defined (between the two amplitude lines)
    trans = ax.get_yaxis_transform()
    ax.annotate("", xy=(1.03, c_bar + r_star), xytext=(1.03, c_bar - r_star),
                xycoords=trans, annotation_clip=False,
                arrowprops=dict(arrowstyle="<->", color=amplitude_color, lw=0.8,
                                shrinkA=0.0, shrinkB=0.0))
    text_kwargs = {"ha": "left", "va": "center", "fontsize": 9}
    if slidev:
        ax.text(1.055, c_bar, r"$r_\star$", transform=ax.get_yaxis_transform(),
                color="white", **text_kwargs)
    else:
        ax.text(1.055, c_bar, r"$r_\star$", transform=ax.get_yaxis_transform(),
                **text_kwargs)
    ax.set_xlim(tau[0], tau[-1])
    ax.set_ylim(*Y_LIMS)
    ax.set_xlabel(r"$\tau \quad [-]$")
    ax.set_ylabel(r"$c_L \quad [-]$")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, framealpha=0.8)
    if slidev:
        legend = fig.legends[-1]
        legend.get_frame().set_facecolor("none")
        legend.get_frame().set_edgecolor("0.75")
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    return fig


def main() -> None:
    """
    Resolve the roots, render the reconstruction figure and export it, or log the plan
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

    coeff_csv = resolve_coefficients_csv(output_root, output_redirected)
    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    out_dir = join(output_root, OUTPUT_SUBDIR)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(coeff_csv):
            logger.error("the coefficients CSV %s does not exist", coeff_csv)
            raise SystemExit(1)
        if not exists(unpitched_dir):
            logger.error("the unpitched forces directory %s does not exist", unpitched_dir)
            raise SystemExit(1)
        logger.info("would read the coefficients CSV %s", coeff_csv)
        logger.info("would read the unpitched forces under %s", unpitched_dir)
        logger.info("would write %s", join(out_dir, "slReconstruction.pdf"))
        logger.info("would write %s", join(out_dir, "slReconstruction.png"))
        return

    coef = load_coefficients(coeff_csv)
    lam, omega = coef["lambda"], coef["omega"]
    r_star = np.sqrt(lam)

    # the full unpitched record (the transient included, the raw lift)
    cl_raw = load_force_coeffs(unpitched_dir, usecols=[0, 4], names=["t", "cy"])
    t = np.asarray(cl_raw["t"].values, dtype=float)
    cy = np.asarray(cl_raw["cy"].values, dtype=float)
    tau = t * U_INF / CHORD

    # the settled window: the mean lift and the phase of the fluctuation at its start,
    # projected onto the identified frequency (the least-squares single-frequency fit)
    settled = tau >= TAU_FIT_UNPITCHED
    c_bar = cy[settled].mean()
    t0 = t[settled][0]
    fluct = cy[settled] - c_bar
    projection = 2.0 * np.mean(fluct * np.exp(-1j * omega * (t[settled] - t0)))
    phase0 = np.angle(projection)
    logger.info("the projected amplitude |A| = %.4f vs r_0 = %.4f "
                "(the consistency of the identified amplitude and frequency)",
                np.abs(projection), r_star)

    # the reconstruction back-extrapolated over the full record
    c_rec = c_bar + r_star * np.cos(omega * (t - t0) + phase0)

    fig = plot_reconstruction(tau, cy, c_rec, c_bar, r_star)
    makedirs(out_dir, exist_ok=True)
    fig.savefig(join(out_dir, "slReconstruction.pdf"), bbox_inches="tight")
    fig.savefig(join(out_dir, "slReconstruction.png"), bbox_inches="tight",
                facecolor="white", dpi=300)
    logger.info("saved slReconstruction.pdf/png to %s", out_dir)

    slidev_dir = join(out_dir, "slidev")
    makedirs(slidev_dir, exist_ok=True)
    fig = plot_reconstruction(tau, cy, c_rec, c_bar, r_star, slidev=True)
    fig.savefig(join(slidev_dir, "slReconstruction.png"), transparent=True)
    plt.close(fig)
    logger.info("saved the slidev variant to %s", slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
