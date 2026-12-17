"""The identification map of the extended Stuart-Landau analysis: the URANS lock map with
the cases of every identification step circled, solid where the case determines the
coefficient and dashed where it only enters the classification loss (legend entry
"L computation only"). The map is rendered with ``by_step=True``; the plain
``identification_map`` is discontinued (owner decision 2026-12-16).

The figure is written as ``identificationMapByStep.{png,pdf}`` (the ``_v2`` suffix is
dropped, owner decision 2026-12-16) into the catalogue home
``<output-root>/urans_locking_classification/``, with the slidev variant (transparent PNG,
dark theme) in ``urans_locking_classification/slidev/``. The report copy is curated by the
owner and is no longer written.

The case sets are the persisted identification data of the configuration (the producer
``stuart_landau_model_extended.py`` writes them to
``model_derived/stuart_landau_extended/<configuration>/identification/``): the 1:1 width
extremes are the upper tongue-boundary cases only, and the growth route identifies ``s``
from the unforced start-up (no relaxation-calibration ring, so the legend loses one
column). The hidden model calls (the classification-match re-runs of the interim renderer)
are dropped: the map is rendered from the persisted case sets and match reports.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree.
"""
from json import load
import logging
import sys

import numpy as np

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Ellipse

from analyze_synchronization_stuart_landau import (draw_arnold_tongue,
                                                   export_figure)  # the temporary: re-wired at the rung-3 untracking
from plot_locking_response import apply_style

from constants import ALPHA0_DEG, F_B
from script_interface import DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard, resolve_root

logger = logging.getLogger(__name__)

# the rendered configuration, the catalogue home and the legend layout per configuration
# (the relaxation-calibration ring of the resonant-balance route adds one legend column; the
# ring presence itself comes from the persisted case sets)
CONFIG = "s_from_unforced"
OUTPUT_SUBDIR = "urans_locking_classification"
STEM = "identificationMapByStep"

CONFIGS = {
    "s_from_unforced": {"ncols": 4},
    "s_from_resonant_balance": {"ncols": 5},
}


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the identification map by step.")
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


class _HandlerDashedCircle(HandlerPatch):
    r"""
    Legend handler that renders a dashed open circle for the generic "loss only" entry of the
    identification map. A plain line handle would draw a dash segment through the marker, and a
    scatter marker cannot carry a dashed edge, so the legend entry is drawn as a circle patch.

    :return: None
    :rtype: None
    """

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize,
                       trans):
        r"""
        Create the dashed circle artist for the legend handle box.

        :param legend: the legend that owns the handle
        :param orig_handle: the handle artist that carries the style (edge color, line width,
                            dash pattern)
        :param xdescent: horizontal offset of the handle box in [px]
        :param ydescent: vertical offset of the handle box in [px]
        :param width: handle box width in [px]
        :param height: handle box height in [px]
        :param fontsize: font size of the legend in [pt]
        :param trans: transform of the handle box
        :return: the artists that draw the handle
        :rtype: list
        """
        # 9 pt diameter, i.e. the marker size of the parameter ring handles in the legend (the
        # handle box coordinates are in points)
        diameter = 9.0
        ellipse = Ellipse((0.5 * width - 0.5 * xdescent, 0.5 * height - 0.5 * ydescent),
                          width=diameter, height=diameter, facecolor="none",
                          edgecolor=orig_handle.get_edgecolor(),
                          linewidth=orig_handle.get_linewidth(),
                          linestyle=orig_handle.get_linestyle())
        ellipse.set_transform(trans)
        return [ellipse]


def plot_arnold_identification_map(sets: dict, cfd_f_p_cases: list, cfd_sync_cases: list,
                                   amplitudes: list, save_path: str, slidev: bool = False,
                                   by_step: bool = False, ncols: int = 5) -> None:
    r"""
    The Arnold tongue diagram of the URANS sweep (the deployed marker convention) with the
    identification cases circled. by_step=False circles the fitted cases. by_step=True colors
    the rings by identification step (1:1 width extremes, 2:1 constraint bounds and match scan,
    1:2 constraint-interval bounds, sideband calibration, relaxation calibration) and
    distinguishes the cases that determine the coefficient (solid rings) from the cases that
    only enter the classification loss without changing the selected candidate (dashed rings,
    supplied as ``loss_only_12`` and ``loss_only_21``). For the consistent 1:2 interval only the
    locked and unlocked bound-setting cases enter ``match21`` (solid green rings), with no
    dashed loss-only rings.

    :param sets: dict with the case sets (extremes11, match12, match21, nonres, calib_s,
                 degenerate, validation, and optionally ``loss_only_12``/``loss_only_21``),
                 each a set of (amplitude in deg, f_p in Hz); the ``loss_only_*`` sets hold the
                 scan cases that enter the loss without determining the coefficient
    :type sets: dict
    :param cfd_f_p_cases: the URANS pitching frequencies of every amplitude in [Hz]
    :type cfd_f_p_cases: list
    :param cfd_sync_cases: the deployed locking flag of every URANS case
    :type cfd_sync_cases: list
    :param amplitudes: the pitching amplitudes in [deg]
    :type amplitudes: list
    :param save_path: path of the PNG export
    :type save_path: str
    :param slidev: whether to export the dark slidev variant (transparent background)
    :type slidev: bool
    :param by_step: color the rings by identification step instead of one style for all
    :type by_step: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    # the catalogue export resolution of the extended-model family (the deployed baseline
    # renders at 360 dpi; export_figure derives the PNG size from the figure dpi)
    plt.rcParams["figure.dpi"] = 360
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    draw_arnold_tongue(ax, cfd_f_p_cases, cfd_sync_cases, amplitudes, label=True,
                       markersize=25)

    fitted = (sets["extremes11"] | sets["match12"] | sets["match21"]
              | sets["calib_s"] | sets["calib_f01"])
    inert = {tuple(item) for item in sets.get("inert", [])}
    if not by_step:
        ring_groups = [
            (fitted - inert, "black" if not slidev else "white", "-", 1.6, 1.0, 190,
             "used for coefficient fit"),
        ]
    else:
        steps = [
            (sets["extremes11"], "tab:orange", 190, r"$\hat F^{11}$", set()),
            (sets["match12"], "tab:blue", 190, r"$\hat F^{12}$",
             sets.get("loss_only_12", set())),
            (sets["match21"], "tab:green", 190, r"$\hat F^{21}$",
             sets.get("loss_only_21", set())),
            (sets["calib_f01"], "tab:brown", 330, r"$\hat F^{01}$", set()),
            (sets["calib_s"], "tab:red", 190, r"$s$", set()),
            (sets.get("nonres", set()), "tab:purple", 190, r"$\hat F^{00}$", set()),
        ]
        ring_groups = []
        for cases, color, size, label, loss_only in steps:
            # solid rings mark the cases that determine the coefficient, dashed rings the scan
            # cases that only enter the loss (every candidate classifies them identically)
            loss_only = {tuple(item) for item in loss_only}
            exc = cases & loss_only
            normal = cases - exc
            if normal:
                ring_groups.append((normal, color, "-", 1.6, 1.0, size, label))
            elif exc:
                # keep label once even if all shown cases are loss-only cases
                ring_groups.append((exc, color, "--", 1.6, 1.0, size, label))
                exc = set()
            if exc:
                ring_groups.append((exc, color, "--", 1.6, 1.0, size, None))
    ax.set_xlim(0.15, 2.03)
    ax.set_ylim(0, 0.3)

    handles, labels = ax.get_legend_handles_labels()
    ring_handles = [Line2D([0], [0], marker="o", color=c if ls == "--" else "none",
                           markerfacecolor="none", markeredgecolor=c, linestyle=ls,
                           markersize=9, markeredgewidth=lw, alpha=alpha, label=l)
                    for _, c, ls, lw, alpha, _, l in ring_groups if l is not None]
    # one generic entry documents the dashed rings (loss-only scan cases): a dashed circle at
    # full opacity, without the dash segment through the marker that a line handle would draw
    all_handles = handles + ring_handles
    handler_map = {}
    if any(ls == "--" for _, _, ls, _, _, _, _ in ring_groups):
        dashed_handle = Ellipse((0, 0), width=1.0, height=1.0, facecolor="none",
                                edgecolor="0.35", linewidth=1.4, linestyle=(0, (2.2, 1.4)),
                                label=r"$\mathcal{L}$ computation only")
        all_handles = all_handles + [dashed_handle]
        handler_map[dashed_handle] = _HandlerDashedCircle()
    legend = fig.legend(all_handles, [h.get_label() for h in all_handles], loc="upper center",
                        bbox_to_anchor=(0.5, 0.99), ncols=ncols, frameon=True,
                        handletextpad=0.4, columnspacing=1.2, handler_map=handler_map)

    # keep the legend clear of the axes without hand-tuned margins (same construction as the
    # Arnold tongue figures), then fix the axes geometry before the rings are drawn
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = min(0.86, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.03)
    fig.subplots_adjust(left=0.09, right=0.985, top=top, bottom=0.16)

    # widen the left margin until the y-label is fully inside the canvas (the label is clipped
    # otherwise, since the export has no bbox_inches="tight")
    fig.canvas.draw()
    tight = ax.get_tightbbox(fig.canvas.get_renderer())
    left = 0.09 + max(0.0, (0.0 - tight.x0) / (fig.dpi * fig.get_figwidth())) + 0.008
    fig.subplots_adjust(left=min(left, 0.22), right=0.985, top=top, bottom=0.16)

    # display-space scale factors: a marker of ``size`` pt^2 has the radius 0.5*sqrt(size) pt,
    # which has to be converted to data units separately for x and y to obtain a round ring
    x0, y0 = ax.transData.transform((0.0, 0.0))
    x1, y1 = ax.transData.transform((1.0, 1.0))
    scale_x = abs(x1 - x0)
    scale_y = abs(y1 - y0)
    for cases, color, ls, lw, alpha, size, _ in ring_groups:
        if not cases:
            continue
        xs = [f / F_B for _, f in sorted(cases)]
        ys = [a / ALPHA0_DEG for a, _ in sorted(cases)]
        if ls == "--":
            # dashed rings as ellipse patches with a display-space round shape (a scatter marker
            # cannot carry a dashed edge, and data-space radii would give flat ellipses)
            r_px = 0.55 * np.sqrt(size) * fig.dpi / 72.0
            rx = r_px / scale_x
            ry = r_px / scale_y
            for x, y in zip(xs, ys):
                ax.add_patch(Ellipse((x, y), width=2.0 * rx, height=2.0 * ry,
                                     facecolor="none", edgecolor=color, linewidth=lw,
                                     linestyle=(0, (2.2, 1.4)), alpha=0.5, zorder=6))
        else:
            ax.scatter(xs, ys, s=size, facecolors="none", edgecolors=color, linewidth=lw,
                       alpha=alpha, zorder=4)

    export_figure(save_path, slidev)
    plt.close(fig)


def load_identification_data(config_name: str, data_root: str) -> tuple[dict, list, list, list]:
    """
    Read the configuration's persisted identification data (the case sets, the early CFD cases
    of the deployed classification and the amplitudes) that the producer writes with the
    coefficient outputs.

    :param config_name: the configuration name (:data:`CONFIGS`)
    :type config_name: str
    :param data_root: the data root with the model-derived products
    :type data_root: str
    :return: the case sets (tuples), the CFD pitching frequencies per amplitude, the CFD
             locking flags per amplitude and the amplitudes in [deg]
    :rtype: tuple[dict, list, list, list]
    """
    report_path = join(data_root, "model_derived", "stuart_landau_extended", config_name,
                       "identification", "identification_data.json")
    with open(report_path) as f_in:
        data = load(f_in)
    sets = {key: {tuple(case) for case in cases} for key, cases in data["ident_sets"].items()}
    cfd_f_p_cases = [np.array(values, dtype=float) for values in data["cfd_f_p_cases_early"]]
    cfd_sync_cases = [np.array(values, dtype=bool) for values in data["cfd_sync_cases_early"]]
    amplitudes_deg = sorted({float(amplitude) for amplitude, _ in sets["validation"]})
    return sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg


def render(config_name: str, out_dir: str, slidev_dir: str, data_root: str) -> None:
    """
    Render the identification map (paper PNG+PDF and the slidev PNG) from the configuration's
    persisted identification data; the hidden model calls of the interim renderer are dropped.

    :param config_name: the configuration name (:data:`CONFIGS`)
    :type config_name: str
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :param slidev_dir: the slidev output directory (transparent PNG, dark theme)
    :type slidev_dir: str
    :param data_root: the data root with the model-derived products
    :type data_root: str
    :return: None
    :rtype: None
    """
    sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg = load_identification_data(config_name,
                                                                                   data_root)
    ncols = CONFIGS[config_name]["ncols"]

    with TemporaryDirectory() as tmp:
        png = Path(tmp) / f"{STEM}.png"
        plot_arnold_identification_map(sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg,
                                       str(png), slidev=False, by_step=True, ncols=ncols)
        copy(png.with_suffix(".pdf"), join(out_dir, f"{STEM}.pdf"))
        copy(png, join(out_dir, f"{STEM}.png"))
        png_slidev = Path(tmp) / f"{STEM}_slidev.png"
        plot_arnold_identification_map(sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg,
                                       str(png_slidev), slidev=True, by_step=True, ncols=ncols)
        copy(png_slidev, join(slidev_dir, f"{STEM}.png"))


def main() -> None:
    """
    Resolve the roots, render the identification map and export it, or log the plan in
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

    out_dir = join(output_root, OUTPUT_SUBDIR)
    slidev_dir = join(out_dir, "slidev")
    data_path = join(data_root, "model_derived", "stuart_landau_extended", CONFIG,
                     "identification", "identification_data.json")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(data_path):
            logger.error("the persisted identification data %s does not exist (run the "
                         "producer first)", data_path)
            raise SystemExit(1)
        logger.info("would render the %s configuration map from the persisted identification "
                    "data", CONFIG)
        logger.info("would write %s", join(out_dir, f"{STEM}.pdf"))
        logger.info("would write %s", join(out_dir, f"{STEM}.png"))
        logger.info("would write %s", join(slidev_dir, f"{STEM}.png"))
        return

    makedirs(slidev_dir, exist_ok=True)
    render(CONFIG, out_dir, slidev_dir, data_root)
    logger.info("saved %s.pdf/png to %s and the slidev variant to %s", STEM, out_dir,
                slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
