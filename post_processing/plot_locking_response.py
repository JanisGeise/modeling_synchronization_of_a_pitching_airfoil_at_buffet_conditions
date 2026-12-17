r"""
    Renderer of the lock-in criterion figures: the mean-frequency response, the Arnold-tongue
    map and the mean-amplitude response of a frequency-locking classification, rendered from
    the persisted locking table (``herrmann_locking_table.csv``) of one criterion directory.

    One renderer serves both deployed criteria — the spectral-peak criterion
    (``urans_locking_classification/spectral_peak_criterion/``, the deployed default) and the
    complementary Hilbert criterion (``hilbert_phase_criterion/``) — because both producers
    write the same 19-column table schema. The figures are written next to the table they were
    rendered from, so the criterion directory stays the one home of criterion, table and
    figures.

    The producers (``criterion_spectral.py``, ``criterion_hilbert.py``)
    persist the table only; this renderer is their single plotting counterpart.

    Outputs per criterion directory: ``mean_frequency_response.{png,pdf}``,
    ``arnold_tongues.{png,pdf}`` (transparent background, the deployed style) and
    ``mean_amplitude_response.{png,pdf}``, plus the slidev variants (transparent PNG
    only, dark theme, the legend frame edge visible) in ``slidev/``. The figure names
    follow the criterion naming (the ``herrmann_`` prefix was dropped with the
    2026-12-17 rename; the locking table keeps its deployed name).

    Interface: ``--criterion`` (spectral or hilbert; selects the persisted table and the
    criterion directory), ``--data-root`` (the home of the model-derived locking table;
    default the deployed ``run/data``), ``--output-root`` (the plots root; default the
    deployed ``run/plots``), explicit ``--table``/``--output-dir`` overrides, and
    ``--dry-run`` (``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere
    under the deployed ``run/data/`` or ``run/plots/`` trees.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
from csv import DictReader
from matplotlib.lines import Line2D

from argparse import ArgumentParser, Namespace
from os import makedirs, environ
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
POST_DIR = join(ROOT, "post_processing")
for path in (POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from constants import ALPHA0_DEG
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              resolve_root)

logger = logging.getLogger(__name__)

FIGURE_STEMS = ("mean_frequency_response", "arnold_tongues",
                "mean_amplitude_response")

CRITERION_DIRS = {"spectral": "spectral_peak_criterion", "hilbert": "hilbert_phase_criterion"}
TABLE_SUBDIR = join("model_derived", "locking_table")


def apply_style(slidev: bool) -> None:
    """
    Apply the figure style of the two variants, matching the deployed criterion figures: the
    paper variant keeps the default light style with LaTeX fonts (no further rcParams - the
    dynamic legend-bbox layout depends on the default figure dpi), the slidev variant applies
    the dark theme with transparent legend frames.

    :param slidev: whether to apply the dark slidev styling
    :type slidev: bool
    :return: None
    :rtype: None
    """
    if slidev:
        plt.style.use("dark_background")
        # transparent legend frames for the slide exports (savefig(transparent=True) does not
        # touch the legend patch, which would stay white on the dark slide background)
        plt.rcParams.update({"legend.facecolor": "none", "legend.edgecolor": "none"})
    else:
        plt.style.use("default")
    plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42})


def load_rows(table_path: str) -> list[dict]:
    """
    Load the locking table into the row dictionaries the three figure types consume (only the
    plotted fields are kept; the ratio columns are precomputed in the table, so the renderer
    needs no physical constants).

    :param table_path: the path of the locking-table CSV
    :type table_path: str
    :return: the rows, one per sweep case
    :rtype: list[dict]
    """
    rows = []
    with open(table_path, newline="") as f_stream:
        for row in DictReader(f_stream):
            rows.append({
                "amp_deg": float(row["amp_deg"]),
                "A_p_over_alpha0": float(row["A_p_over_alpha0"]),
                "f_p_over_f_b": float(row["f_p_over_f_b"]),
                "omega_osc_over_f_b": float(row["omega_osc_over_f_b"]),
                "r_line": float(row["r_line"]),
                "locked": row["locked"] == "True",
            })
    return rows


def k_reference_lines(ax, x, slidev: bool) -> None:
    """
    Draw the k f_p reference lines and the f_b line of the mean-frequency panels. The f_b line
    is black in the paper variant and white in the slidev variant (the dark theme).

    :param ax: the axes to draw on
    :type ax: matplotlib.axes.Axes
    :param x: the abscissa samples for the lines
    :type x: np.ndarray
    :param slidev: whether the slidev styling is active
    :type slidev: bool
    :return: None
    :rtype: None
    """
    for k in (0.5, 1.0, 2.0, 3.0):
        ax.plot(x, k * x, color="tab:red", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(1.0, color="black" if not slidev else "white", linestyle=":", linewidth=0.8,
               zorder=1)


def dynamic_top(fig, legend, gap=0.04) -> None:
    """
    Dynamic legend-bbox top margin (preprint gotcha 8) - keeps the legend clear of the axes.

    :param fig: the figure to adjust
    :type fig: matplotlib.figure.Figure
    :param legend: the figure legend whose bbox sets the top margin
    :type legend: matplotlib.legend.Legend
    :param gap: the gap between the legend bottom and the axes top, in figure fraction
    :type gap: float
    :return: None
    :rtype: None
    """
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - gap)
    fig.subplots_adjust(top=top)


def slidev_legend_frame(legend) -> None:
    """
    Keep the legend frame edge visible while its face stays transparent (the slidev
    convention; savefig(transparent=True) does not touch the legend patch).

    :param legend: the legend to adjust
    :type legend: matplotlib.legend.Legend
    :return: None
    :rtype: None
    """
    legend.get_frame().set_facecolor("none")
    legend.get_frame().set_edgecolor("0.75")


def plot_mean_frequency(rows, out_dir: str, slidev: bool) -> None:
    """
    Render the mean-frequency response: one panel per amplitude with the locked (circles) and
    unlocked (crosses) cases over the k f_p reference lines.

    :param rows: the classification rows from the locking table
    :type rows: list[dict]
    :param out_dir: the criterion output directory
    :type out_dir: str
    :param slidev: whether the slidev styling is active
    :type slidev: bool
    :return: None
    :rtype: None
    """
    amps = sorted({row["amp_deg"] for row in rows})
    # explicit margins: all five axes boxes share the same width (tight_layout
    # would shrink the first panel to fit the ylabel inside its layout box)
    fig, axes = plt.subplots(1, len(amps), figsize=(13, 3.4), sharey=True, sharex=True,
                             gridspec_kw={"left": 0.07, "right": 0.995, "bottom": 0.16,
                                          "top": 0.80, "wspace": 0.26})
    x_ref = np.linspace(0.2, 2.0, 50)
    for ax, amp in zip(axes, amps):
        sub = [row for row in rows if row["amp_deg"] == amp]
        k_reference_lines(ax, x_ref, slidev)
        for row in sub:
            if row["locked"]:
                ax.plot(row["f_p_over_f_b"], row["omega_osc_over_f_b"], marker="o",
                        color="C0", markersize=5, linestyle="none", zorder=3)
            elif np.isfinite(row["omega_osc_over_f_b"]):
                ax.plot(row["f_p_over_f_b"], row["omega_osc_over_f_b"], marker="x",
                        color="red", markersize=4, linestyle="none", zorder=2)
        ax.set_title(rf"$A_p/\alpha_0={amp/ALPHA0_DEG:.2f}$", fontsize=9)
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, 2.2)
    axes[0].set_ylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    handles = [Line2D([], [], marker="o", color="C0", linestyle="none", label=r"$\mathrm{synchronization}$"),
               Line2D([], [], marker="x", color="red", linestyle="none", label=r"$\mathrm{no~synchronization}$")]
    legend = fig.legend(handles=handles, loc="upper center", ncols=2, fontsize=9,
                        bbox_to_anchor=(0.5, 0.955))
    # title-band gap 0.10; the legend anchored at 0.955 keeps a ~4.5 % margin
    # above it at 3.4 in figure height
    dynamic_top(fig, legend, gap=0.10)
    if slidev:
        slidev_legend_frame(legend)
        fig.savefig(join(out_dir, "mean_frequency_response.png"), dpi=300,
                    transparent=True)
    else:
        for ext in ("png", "pdf"):
            fig.savefig(join(out_dir, f"mean_frequency_response.{ext}"), dpi=300)
    plt.close(fig)


def plot_arnold_map(rows, out_dir: str, slidev: bool) -> None:
    """
    Render the Arnold-tongue map in the exact style of the deployed preprint Arnold figure
    (notebook cell 8 + the approved 2026-11-17 re-render patches, worklog sections 5/9):
    6x1.9 in, ylim (0, 0.3), scatter markers C0 circles / red crosses, upright legend labels
    top center ncol=2 via the dynamic legend-bbox top with gap 0.04, bottom=0.26, transparent
    background.

    :param rows: the classification rows from the locking table
    :type rows: list[dict]
    :param out_dir: the criterion output directory
    :type out_dir: str
    :param slidev: whether the slidev styling is active
    :type slidev: bool
    :return: None
    :rtype: None
    """
    fig, ax = plt.subplots(figsize=(6, 1.9))
    for amp in sorted({row["amp_deg"] for row in rows}):
        sub = [row for row in rows if row["amp_deg"] == amp]
        sync = [row for row in sub if row["locked"]]
        no_sync = [row for row in sub if not row["locked"]]
        first = amp == min({row["amp_deg"] for row in rows})
        if first:
            ax.scatter([row["f_p_over_f_b"] for row in sync],
                       [row["A_p_over_alpha0"] for row in sync],
                       marker="o", color="C0", label=r"$\mathrm{synchronization}$")
            ax.scatter([row["f_p_over_f_b"] for row in no_sync],
                       [row["A_p_over_alpha0"] for row in no_sync],
                       marker="x", color="red", label=r"$\mathrm{no~synchronization}$")
        else:
            ax.scatter([row["f_p_over_f_b"] for row in sync],
                       [row["A_p_over_alpha0"] for row in sync],
                       marker="o", color="C0")
            ax.scatter([row["f_p_over_f_b"] for row in no_sync],
                       [row["A_p_over_alpha0"] for row in no_sync],
                       marker="x", color="red")
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_xlim(0.2, 2)
    ax.set_ylim(0, 0.3)
    fig.tight_layout()
    legend = fig.legend(loc="upper center", ncols=2)
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.04)
    fig.subplots_adjust(top=top, bottom=0.26)
    if slidev:
        slidev_legend_frame(legend)
        fig.savefig(join(out_dir, "arnold_tongues.png"), dpi=300, transparent=True)
    else:
        # the paper PNG is fully opaque (figure AND axes): transparent=True had left the
        # axes patch transparent, so the plot area looked dark in dark-background viewers
        # while the PDF page stayed light (owner directive: both light)
        fig.savefig(join(out_dir, "arnold_tongues.png"), dpi=300, facecolor="white",
                    transparent=False)
        fig.savefig(join(out_dir, "arnold_tongues.pdf"), dpi=300, transparent=True)
    plt.close(fig)


def plot_mean_amplitude(rows, out_dir: str, slidev: bool) -> None:
    """
    Render the mean-amplitude response: the r_line resonance-curve diagnostic per amplitude.

    :param rows: the classification rows from the locking table
    :type rows: list[dict]
    :param out_dir: the criterion output directory
    :type out_dir: str
    :param slidev: whether the slidev styling is active
    :type slidev: bool
    :return: None
    :rtype: None
    """
    amps = sorted({row["amp_deg"] for row in rows})
    r_vals = [row["r_line"] for row in rows if np.isfinite(row["r_line"])]
    r_max = max(r_vals) if r_vals else 1.0
    y_top = float(f"{np.ceil(r_max * 50) / 50:.2f}")   # round top up to 2 decimals
    # explicit margins, same alignment as the frequency figure
    fig, axes = plt.subplots(1, len(amps), figsize=(13, 3.4), sharey=True, sharex=True,
                             gridspec_kw={"left": 0.07, "right": 0.995, "bottom": 0.16,
                                          "top": 0.88, "wspace": 0.26})
    for ax, amp in zip(axes, amps):
        sub = sorted((row for row in rows if row["amp_deg"] == amp),
                     key=lambda row: row["f_p_over_f_b"])
        ax.plot([row["f_p_over_f_b"] for row in sub], [row["r_line"] for row in sub],
                marker="o", color="C0", markersize=4, linewidth=1)
        ax.set_title(rf"$A_p/\alpha_0={amp/ALPHA0_DEG:.2f}$", fontsize=9)
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, y_top)
    axes[0].set_ylabel(r"$r_{c_L} \quad [-]$")
    if slidev:
        fig.savefig(join(out_dir, "mean_amplitude_response.png"), dpi=300,
                    transparent=True)
    else:
        for ext in ("png", "pdf"):
            fig.savefig(join(out_dir, f"mean_amplitude_response.{ext}"), dpi=300)
    plt.close(fig)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots, the criterion selection and the
             dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the criterion figures from a persisted locking "
                                        "table.")
    parser.add_argument("--criterion", choices=("spectral", "hilbert"), default="spectral",
                        help="which criterion's locking table to render and which criterion "
                             "directory to write (default: spectral)")
    parser.add_argument("--data-root", default=None,
                        help="data root holding the model-derived locking table (default: "
                             "the deployed run/data; environment fallback "
                             "PITCHING_DATA_ROOT)")
    parser.add_argument("--table", default=None,
                        help="explicit locking-table CSV override (default: "
                             "<data-root>/model_derived/locking_table/<criterion>.csv)")
    parser.add_argument("--output-root", default=None,
                        help="plots root for the criterion directory (default: the deployed "
                             "run/plots; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--output-dir", default=None,
                        help="explicit directory for the figures (default: "
                             "<output-root>/urans_locking_classification/<criterion dir>)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved paths and the planned figures without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def main() -> None:
    """
    Resolve the table and the output directory, render the three criterion figures in the paper
    and slidev styles — or log the plan in the dry run.

    :return: None
    :rtype: None
    """
    args = parse_args()
    data_root, _ = resolve_root(args.data_root, "PITCHING_DATA_ROOT", DEFAULT_DATA_ROOT)
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    table = (abspath(args.table) if args.table is not None
             else join(data_root, TABLE_SUBDIR, args.criterion + ".csv"))
    output_dir = (abspath(args.output_dir) if args.output_dir is not None
                  else join(output_root, "urans_locking_classification",
                            CRITERION_DIRS[args.criterion]))
    redirected = output_redirected or args.output_dir is not None
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(output_dir, redirected)
    logger.info("table:      %s", table)
    logger.info("output dir: %s", output_dir)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(table):
            logger.error("the locking table %s does not exist", table)
            raise SystemExit(1)
        for stem in FIGURE_STEMS:
            logger.info("would write %s", join(output_dir, stem + ".png"))
            logger.info("would write %s", join(output_dir, stem + ".pdf"))
            logger.info("would write %s", join(output_dir, "slidev", stem + ".png"))
        return

    rows = load_rows(table)
    makedirs(output_dir, exist_ok=True)
    slidev_dir = join(output_dir, "slidev")
    makedirs(slidev_dir, exist_ok=True)

    apply_style(slidev=False)
    plot_mean_frequency(rows, output_dir, slidev=False)
    plot_arnold_map(rows, output_dir, slidev=False)
    plot_mean_amplitude(rows, output_dir, slidev=False)
    logger.info("saved the paper figures to %s", output_dir)

    apply_style(slidev=True)
    plot_mean_frequency(rows, slidev_dir, slidev=True)
    plot_arnold_map(rows, slidev_dir, slidev=True)
    plot_mean_amplitude(rows, slidev_dir, slidev=True)
    logger.info("saved the slidev variants to %s", slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
