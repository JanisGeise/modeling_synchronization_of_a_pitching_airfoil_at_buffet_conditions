"""The mean-response comparison figures of the extended Stuart-Landau analysis in the style
of Herrmann et al. (2020, Fig. 5a-d): one panel per pitching amplitude with the CFD markers
(locked cases as blue circles, unsynchronized as red crosses) and the model response as a
continuous line over its dense frequency grid. Inside a lock-on tongue the response sticks
to the rational line (plateau); far from the tongues it returns to f_b.

The rendered variants (written to the selected padding-variant directories under
``<output-root>/synchronization_analysis_4_stuart_landau_extended/s_from_unforced/``; the
figures are padding-independent, so ``--variants`` selects where they are catalogued, both
by default):

- ``mean_frequency_response_comparison{,_no_lines}`` - the mean frequency response
  (f_c_L/f_b) with and without the rational lock-on reference lines.
- ``mean_amplitude_response_comparison`` - the amplitude response scaled with the unforced
  limit-cycle amplitude r_star (1x5 row), without the reference lines.

Each variant is exported as PNG and vector PDF plus the slidev variant (transparent PNG,
dark theme, the model line inverted to white) in ``slidev/``.

The data comes from the persisted stores only: the classification table (the CFD values)
and the re-plot caches of the configuration (the model values) - no model calls.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, ``--variants``
(``zero_padding`` | ``no_zero_padding`` | ``both``; default ``both``) and ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``.
"""
import json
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

from constants import ALPHA0_DEG, F_B, S_FROM_UNFORCED, URANS_AMPLITUDES_DEG
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, EXTENDED_CONFIGURATIONS,
                              check_output_guard, model_cache_path, resolve_root)

logger = logging.getLogger(__name__)

# the rendered configuration; the model-cache tag is the configuration name
CONFIG = "s_from_unforced"
OUTPUT_SUBDIR_BASE = join("synchronization_analysis_4_stuart_landau_extended", CONFIG)
# the mean-response figures are padding-independent (the response curves come from the
# classification fields, not from the spectra), so the catalogue can hold them in both
# variant directories: zero_padding and no_zero_padding
VARIANT_DIRS = ("zero_padding", "no_zero_padding")

MODEL_LABEL = "Stuart-Landau (extended)"


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the mean-response comparison figures.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the figures (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--variants", choices=("zero_padding", "no_zero_padding", "both"),
                        default="both",
                        help="which padding-variant directories receive the figures "
                             "(default: both)")
    parser.add_argument("--configuration", choices=EXTENDED_CONFIGURATIONS,
                        default=S_FROM_UNFORCED,
                        help="extended configuration (default: s_from_unforced)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def load_mean_responses(data_root: str, configuration: str = S_FROM_UNFORCED) -> dict:
    """
    Load the mean-response data of the configuration: the CFD values from the deployed
    classification table and the model values from the re-plot caches.

    :param data_root: the data root holding the re-plot caches (the classification table is
                      read from the deployed plots tree)
    :type data_root: str
    :return: the CFD and model mean-response data (the frequencies, the values, the locking
             flags per amplitude, plus the model frequency grid and r_star)
    :rtype: dict
    """
    amplitudes = [float(a) for a in URANS_AMPLITUDES_DEG]
    tag = configuration   # the model-cache tag is the configuration name
    locking = load_locking_table(data_root)

    cfd_f_p_cases, cfd_sync_cases, cfd_omega_cases, cfd_r_line_cases = [], [], [], []
    for a_deg in amplitudes:
        a_str = next(k[0] for k in locking if abs(float(k[0]) - a_deg) < 1e-6)
        f_p_cfd = np.array([float(k[1]) for k in sorted(
            (k for k in locking if k[0] == a_str), key=lambda kv: float(kv[1]))], dtype=float)
        rows = [locking[(a_str, f_p)] for f_p in f_p_cfd]
        cfd_f_p_cases.append(f_p_cfd)
        cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
        cfd_omega_cases.append(np.array([row["omega_osc"] / F_B for row in rows], dtype=float))
        cfd_r_line_cases.append(np.array([row["r_line"] for row in rows], dtype=float))

    # the model values from the re-plot caches of the configuration
    model_f_p, model_omega_cases, model_r_line_cases, model_sync_cases = None, [], [], []
    r_star = None
    for a_deg in amplitudes:
        d = np.load(model_cache_path(
            data_root, f"spectra_model_{tag}_A{a_deg:.3f}_scaled_zero_padding.npz"))
        if r_star is None:
            r_star = float(np.sqrt(float(d["lam"])))
            model_f_p = np.asarray(d["f_p"], dtype=float)
        model_omega_cases.append(np.asarray(d["omega_cfd"], dtype=float) / F_B)
        model_r_line_cases.append(np.asarray(d["r_line_cfd"], dtype=float))
        model_sync_cases.append(np.asarray(d["locked_cfd"], dtype=bool))
    return {"amplitudes": amplitudes, "cfd_f_p_cases": cfd_f_p_cases,
            "cfd_sync_cases": cfd_sync_cases, "cfd_omega_cases": cfd_omega_cases,
            "cfd_r_line_cases": cfd_r_line_cases, "model_f_p": model_f_p,
            "model_omega_cases": model_omega_cases, "model_r_line_cases": model_r_line_cases,
            "model_sync_cases": model_sync_cases, "r_star": r_star,
            "cfd_r_line_star_cases": [vals / r_star for vals in cfd_r_line_cases],
            "model_r_line_star_cases": [vals / r_star for vals in model_r_line_cases]}


def _k_reference_lines(ax: plt.Axes, x: np.ndarray) -> None:
    """
    Reference lines of the mean-response figures: the rational lock-on lines
    :math:`f_{c_L} = k f_p` (:math:`k = 0.5, 1, 2, 3`, red dotted) and :math:`f_{c_L} = f_b`
    (black dotted), as in the CFD mean-frequency response figure.

    :param ax: axes to draw the reference lines on
    :type ax: plt.Axes
    :param x: the abscissa span of the diagonal reference lines
    :type x: np.ndarray
    :return: None
    :rtype: None
    """
    for k in (0.5, 1.0, 2.0, 3.0):
        ax.plot(x, k * x, color="tab:red", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, zorder=1)


def render_mean_response_comparison(data: dict, stem: str, ylabel: str,
                                    reference_lines: bool = True, slidev: bool = False,
                                    ylabel_pad: float = 0.0,
                                    ylim_top: float | None = None,
                                    value_key_cfd: str = "cfd_omega_cases",
                                    value_key_model: str = "model_omega_cases") -> None:
    """
    Draw and export one mean-response comparison figure. The slidev variant keeps a visible
    legend frame edge with a transparent face and inverts the model line to white.

    :param data: the mean-response data of :func:`load_mean_responses`
    :type data: dict
    :param stem: the output stem without the suffix (the PDF/PNG pair is derived from it)
    :type stem: str
    :param ylabel: y-axis label of the panels
    :type ylabel: str
    :param reference_lines: draw the rational lock-on reference lines
    :type reference_lines: bool
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :param ylabel_pad: extra horizontal padding between the shared y-label and the tick labels
                       in points
    :type ylabel_pad: float
    :param ylim_top: explicit upper y-limit; defaults to the next 0.02 step above the data maximum
    :type ylim_top: float or None
    :param value_key_cfd: the data key of the CFD value cases
    :type value_key_cfd: str
    :param value_key_model: the data key of the model value cases
    :type value_key_model: str
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    model_color = "white" if slidev else "black"
    amplitudes = data["amplitudes"]
    fig, axes = plt.subplots(1, len(amplitudes), figsize=(12.5, 2.8), sharey=True,
                             sharex=True)
    x_ref = np.linspace(0.2, 2.0, 50)
    finite = [v for vals in list(data[value_key_cfd]) + list(data[value_key_model])
              for v in np.asarray(vals, dtype=float) if np.isfinite(v)]
    y_top = (float(f"{np.ceil(max(finite) * 50) / 50:.2f}") if ylim_top is None
             else ylim_top)
    for j, (ax, amplitude) in enumerate(zip(axes, amplitudes)):
        if reference_lines:
            _k_reference_lines(ax, x_ref)
        f_p_cfd = np.asarray(data["cfd_f_p_cases"][j], dtype=float)
        val_cfd = np.asarray(data[value_key_cfd][j], dtype=float)
        sync_cfd = np.asarray(data["cfd_sync_cases"][j], dtype=bool)
        ax.plot(f_p_cfd[sync_cfd] / F_B, val_cfd[sync_cfd], marker="o", color="tab:blue",
                markersize=5, linestyle="none", zorder=3)
        ax.plot(f_p_cfd[~sync_cfd] / F_B, val_cfd[~sync_cfd], marker="x", color="red",
                markersize=4, linestyle="none", zorder=2)
        f_p_mod = np.asarray(data["model_f_p"], dtype=float)
        val_mod = np.asarray(data[value_key_model][j], dtype=float)
        ax.plot(f_p_mod / F_B, val_mod, color=model_color, linewidth=1.0, zorder=4)
        ax.set_title(rf"$A_p/\alpha_0={amplitude / ALPHA0_DEG:.2f}$", fontsize=9)
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, y_top)
    # Figure.supylabel has no labelpad option: its default anchor is x = 0.02 of the figure
    # width, so shift the anchor left by the requested padding in points.
    ylabel_x = 0.02 - ylabel_pad / (72.0 * fig.get_figwidth())
    fig.supylabel(ylabel, x=ylabel_x)
    handles = [plt.Line2D([], [], marker="o", color="C0", linestyle="none",
                          label=r"$\mathrm{synchronization}$"),
               plt.Line2D([], [], marker="x", color="red", linestyle="none",
                          label=r"$\mathrm{no~synchronization}$"),
               plt.Line2D([], [], color=model_color, linewidth=1.0, label=MODEL_LABEL)]
    fig.tight_layout(w_pad=1.2)
    fig.subplots_adjust(wspace=0.30, left=0.06)
    legend = fig.legend(handles=handles, loc="upper center", ncols=3, fontsize=9,
                        bbox_to_anchor=(0.5, 0.97))
    if slidev and legend is not None:
        # the slidev legend keeps a visible frame edge while its face stays transparent
        legend.get_frame().set_facecolor("none")
        legend.get_frame().set_edgecolor("0.75")
    # dynamic legend-bbox top margin (keeps the legend clear of the axes and the panel titles)
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.09)
    fig.subplots_adjust(top=top)
    if slidev:
        fig.savefig(stem + ".png", transparent=True)
    else:
        fig.savefig(stem + ".png", facecolor="white")
        fig.savefig(stem + ".pdf", facecolor="white", dpi=300)
    plt.close(fig)


def main() -> None:
    """
    Resolve the roots, render the mean-response comparison figures and export them, or log
    the plan in the dry run.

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
    variants = {"zero_padding": ("zero_padding",),
                "no_zero_padding": ("no_zero_padding",),
                "both": VARIANT_DIRS}[args.variants]
    configuration = args.configuration
    output_subdir_base = join("synchronization_analysis_4_stuart_landau_extended",
                              configuration)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        logger.info("would read the deployed classification table and the re-plot caches of "
                    "the %s configuration", configuration)
        logger.info("requested padding variants: %s", variants)
        for variant in variants:
            out_dir = join(output_root, output_subdir_base, variant)
            slidev_dir = join(out_dir, "slidev")
            for stem in ("mean_frequency_response_comparison",
                         "mean_frequency_response_comparison_no_lines",
                         "mean_amplitude_response_comparison"):
                logger.info("would write %s", join(out_dir, stem + ".pdf"))
                logger.info("would write %s", join(out_dir, stem + ".png"))
                logger.info("would write %s", join(slidev_dir, stem + ".png"))
        return

    # the response curves come from the classification fields, not from the spectra; the
    # model-side fields are read from the zero-padding stores of the configuration
    missing = [a for a in URANS_AMPLITUDES_DEG if not exists(model_cache_path(
        data_root, f"spectra_model_{configuration}_A{float(a):.3f}_scaled_zero_padding.npz"))]
    if missing:
        logger.warning("the zero-padding stores of A%s are missing under %s - the "
                       "mean-response figures are skipped", missing, data_root)
        return
    data = load_mean_responses(data_root, configuration)
    for variant in variants:
        out_dir = join(output_root, output_subdir_base, variant)
        slidev_dir = join(out_dir, "slidev")
        makedirs(slidev_dir, exist_ok=True)
        for reference_lines in (True, False):
            suffix = "" if reference_lines else "_no_lines"
            render_mean_response_comparison(
                data, join(out_dir, f"mean_frequency_response_comparison{suffix}"),
                r"$f_{c_L} \, / \, f_b \quad [-]$", reference_lines=reference_lines,
                slidev=False)
            render_mean_response_comparison(
                data, join(slidev_dir, f"mean_frequency_response_comparison{suffix}"),
                r"$f_{c_L} \, / \, f_b \quad [-]$", reference_lines=reference_lines,
                slidev=True)
        # the amplitude response: the version scaled with the unforced limit-cycle amplitude
        # r_star (the 1x5 row), without reference lines
        render_mean_response_comparison(
            data, join(out_dir, "mean_amplitude_response_comparison"),
            r"$r_{c_L} \, / \, r_\star \quad [-]$", reference_lines=False, slidev=False,
            ylabel_pad=6.0, ylim_top=2.6, value_key_cfd="cfd_r_line_star_cases",
            value_key_model="model_r_line_star_cases")
        render_mean_response_comparison(
            data, join(slidev_dir, "mean_amplitude_response_comparison"),
            r"$r_{c_L} \, / \, r_\star \quad [-]$", reference_lines=False, slidev=True,
            ylabel_pad=6.0, ylim_top=2.6, value_key_cfd="cfd_r_line_star_cases",
            value_key_model="model_r_line_star_cases")
        logger.info("the mean-response figures rendered into %s (+ slidev)", out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
