"""The shared single-spectrum figure: the frequency-domain URANS-vs-model comparison in
the forces-notebook style (log-log PSD against Sr, the 1-2-5 x-ticks, the legend above the
axes). One script per figure type: the rendered cases are defined in ``CASES``, each case
has an FFT utility below that loads its data, computes the spectra and assembles the
figure description (the spectrum entries, the legend entries, the reference lines and the
style settings), and :func:`render_spectrum` turns any such description into the exported
figure without doing computation itself.

Rendered cases (the deployed catalogue homes):

- ``unforced_spectrum`` - the rung-1 ``unforcedSpectrum``: the settled unpitched record's
  spectrum against the single-line model prediction at :math:`f_{LC}`, with the
  :math:`2 f_b` and :math:`3 f_b` harmonics marked (the multi-mode content a one-mode
  model does not represent). The comparison runs on the settled window (the amplitude
  constant, the lines sharp - the full record's amplitude growth broadens the lines and
  buries the harmonics).
- ``linear_ode_spectrum`` - the rung-2 ``linearOdeSpectrum``: the linear forced-oscillator
  spectrum of the f_p/f_b = 0.27 case, peak-normalized, overlaid with the URANS spectrum
  of the same case (both peak-normalized).

Further single-spectrum cases (the extended single-case comparisons of rung 4) are added
to ``CASES`` at their ladder turn.

Outputs: ``<output-root>/<case subdir>/<figure stem>.{pdf,png}`` (the catalogue homes).
The report copies are curated by the owner and are no longer written.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``; the
numerical helpers (``load_cl``, ``compute_fft``, ``apply_style``) still come from the
single-harmonic module until the model pass extracts them into ``sl_model.py`` and the
model-side ``utils.py``.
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

from constants import (CASE_F_P, CFD_CACHE_NAME, CHORD, DT, F_B, LINEAR_ODE_CACHE_NAME,
                       TAU_START, UNPITCHED_SUBPATH, U_INF)
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              load_coefficients, resolve_coefficients_csv, resolve_root)

logger = logging.getLogger(__name__)

# the cases rendered by this script, in render order; comment a case out to skip it
CASES = ("unforced_spectrum", "linear_ode_spectrum")

# the catalogue home of each case (the dry-run logging reads this static map; the compute
# functions carry the same values in their figure descriptions)
CASE_OUTPUTS = {
    "unforced_spectrum": ("synchronization_analysis_1_unforced", "unforcedSpectrum"),
    "linear_ode_spectrum": ("synchronization_analysis_2_linear_ode", "linearOdeSpectrum"),
}

XTICK_LABELS = {0.01: r"$\mathdefault{0.01}$", 0.02: r"$\mathdefault{0.02}$",
                0.05: r"$\mathdefault{0.05}$", 0.1: r"$\mathdefault{0.1}$",
                0.2: r"$\mathdefault{0.2}$", 0.4: r"$\mathdefault{0.4}$",
                0.5: r"$\mathdefault{0.5}$"}


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the shared FFT spectrum figures.")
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


# ----------------------------------------------------------------- the FFT utilities

def compute_unforced_spectrum(coeff_csv: str, unpitched_dir: str) -> dict:
    """
    FFT utility of the ``unforced_spectrum`` case: the settled unpitched record's spectrum
    against the model's single-line prediction.

    :param coeff_csv: the path of the identified coefficients CSV
    :type coeff_csv: str
    :param unpitched_dir: the directory of the unpitched force records
    :type unpitched_dir: str
    :return: the figure description consumed by :func:`render_spectrum`
    :rtype: dict
    """
    coef = load_coefficients(coeff_csv)

    # the interpolated record from the simulation start: the uniform grid the spectrum
    # requires, the transient included
    t, cl_fluc = sl.load_cl(unpitched_dir, 0.0)
    tau = t * U_INF / CHORD
    # the 32-cycle URANS window: tau_start = 150 to the record end (tau = 678.09); a cut at
    # exactly TAU_END = 678.0 would drop the last 370 samples and shift every FFT bin
    window = tau >= TAU_START
    f_ax, a = sl.compute_fft(cl_fluc[window], DT, zero_padding=1)
    sr = f_ax * CHORD / U_INF
    sr_lc = coef["omega"] / (2.0 * np.pi) * CHORD / U_INF
    ymax = a[1:].max()

    return {
        "stem": "unforcedSpectrum",
        "subdir": "synchronization_analysis_1_unforced",
        "figsize": (6, 3),
        "spectra": [
            {"x": sr[1:], "y": a[1:], "color": "0.6", "lw": 1.0, "label": "URANS"},
        ],
        "vlines": [
            {"x": sr_lc, "color": "C0", "lw": 1.4, "label": "Stuart-Landau"},
            {"x": 2.0 * sr_lc, "color": "C3", "lw": 0.8, "ls": ":", "zorder": 1},
            {"x": 3.0 * sr_lc, "color": "C3", "lw": 0.8, "ls": ":", "zorder": 1},
        ],
        "annotations": [
            {"x": 2.0 * sr_lc, "y": 0.4 * ymax, "text": r"$2 f_b$", "fontsize": 8,
             "color": "C3", "ha": "left", "rotation": 90},
            {"x": 3.0 * sr_lc, "y": 0.4 * ymax, "text": r"$3 f_b$", "fontsize": 8,
             "color": "C3", "ha": "left", "rotation": 90},
        ],
        "scale_first": True,
        "xscale": "log",
        "yscale": "log",
        "xlim": (0.005, 0.85),
        "ylim": (1e-9, 1e-1),
        "xlabel": r"$Sr \quad [-]$",
        "ylabel": r"PSD",
        "xticks": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
        "xticklabels": [XTICK_LABELS[tick] for tick in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)],
        "legend": {"ncols": 2, "fontsize": 8, "framealpha": 0.8, "top": 0.91},
        "save": {"pdf": {"bbox_inches": "tight"},
                 "png": {"dpi": 300, "facecolor": "white", "bbox_inches": "tight"}},
    }


def compute_linear_ode_spectrum(data_root: str) -> dict:
    """
    FFT utility of the ``linear_ode_spectrum`` case: the linear forced-oscillator spectrum
    of the f_p/f_b = 0.27 case against the URANS spectrum of the same case, both
    peak-normalized.

    :param data_root: the data root holding the linear-ODE spectra cache and the CFD cache
    :type data_root: str
    :return: the figure description consumed by :func:`render_spectrum`
    :rtype: dict
    """
    sl.apply_style(False)

    d = np.load(join(data_root, LINEAR_ODE_CACHE_NAME))
    f_p_all, f_cl, a_cl = d["f_p"], d["f_cl"], d["a_cl"]
    i = int(np.argmin(np.abs(f_p_all - CASE_F_P)))
    f_lin = np.asarray(f_cl, dtype=float)
    a_lin = np.asarray(a_cl[i], dtype=float)
    sr_lin = f_lin * CHORD / U_INF
    a_lin_n = a_lin / a_lin.max()

    amplitudes_cfd = pt.load(join(data_root, CFD_CACHE_NAME), weights_only=False)
    cfd = amplitudes_cfd["0.35"]
    j = int(np.argmin(np.abs(np.asarray(cfd["f_p"], dtype=float) - CASE_F_P)))
    # the FULL no-padding amplitude spectrum (the forces notebook's exact call)
    f_ur, a_ur = sl.compute_fft(np.asarray(cfd["cl_inter"], dtype=float)[j],
                                DT, zero_padding=1)
    sr_ur = np.asarray(f_ur, dtype=float) * CHORD / U_INF
    a_ur = np.asarray(a_ur, dtype=float)
    a_ur_n = a_ur / a_ur.max()

    return {
        "stem": "linearOdeSpectrum",
        "subdir": "synchronization_analysis_2_linear_ode",
        "figsize": (6, 3),
        "spectra": [
            {"x": sr_lin, "y": a_lin_n, "color": "C0", "label": "linear ODE"},
            {"x": sr_ur, "y": a_ur_n, "color": "C1", "label": "URANS"},
        ],
        "vlines": [
            {"x": F_B * CHORD / U_INF, "ls": ":", "color": "black",
             "label": r"$f_b$"},
            {"x": CASE_F_P * CHORD / U_INF, "ls": "--", "color": "black",
             "label": r"$f_p$"},
        ],
        "annotations": [],
        "scale_first": False,
        "xscale": "log",
        "yscale": "log",
        "xlim": (1e-2, 0.4),
        "ylim": (1e-8, 3),
        "xlabel": r"$Sr$ $[\mathrm{-}]$",
        "ylabel": r"$\mathrm{PSD}$",
        "xticks": [0.01, 0.02, 0.05, 0.1, 0.2, 0.4],
        "xticklabels": [XTICK_LABELS[tick] for tick in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4)],
        "grid": {"major": {"visible": True, "which": "major", "linestyle": "-",
                           "alpha": 0.45, "color": "black", "axis": "x"},
                 "minorticks_on": True,
                 "minor_tick_bottom": False,
                 "minor": {"visible": True, "which": "minor", "linestyle": "--",
                           "alpha": 0.35, "color": "black", "axis": "x"}},
        "legend": {"ncols": 4, "fontsize": 8, "top": "auto"},
        "save": {"pdf": {"facecolor": "white"}, "png": {"facecolor": "white"}},
    }


# ------------------------------------------------------------------ the rendering

def render_spectrum(spec: dict, out_dir: str, slidev: bool = False) -> None:
    """
    Draw and export one single-spectrum figure from a prepared description. The function
    does no computation: the spectra, the legend entries, the reference lines, the
    annotations and the style settings all come from the description. The slidev variant
    is exported as a transparent PNG with the dark theme (the black reference lines
    inverted to white).

    :param spec: the figure description assembled by one of the FFT utilities
    :type spec: dict
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :return: None
    :rtype: None
    """
    sl.apply_style(slidev)
    fig, ax = plt.subplots(figsize=spec["figsize"])
    if spec.get("scale_first") and (spec.get("xscale") or spec.get("yscale")):
        if spec.get("xscale"):
            ax.set_xscale(spec["xscale"])
        if spec.get("yscale"):
            ax.set_yscale(spec["yscale"])
    for entry in spec["spectra"]:
        entry_kwargs = {"color": entry["color"]}
        if entry.get("lw") is not None:
            entry_kwargs["lw"] = entry["lw"]
        if entry.get("label") is not None:
            entry_kwargs["label"] = entry["label"]
        ax.plot(entry["x"], entry["y"], **entry_kwargs)
    for line in spec["vlines"]:
        line_kwargs = {"color": line["color"], "ls": line.get("ls", "-"),
                       "zorder": line.get("zorder", 2)}
        if slidev and line["color"] == "black":
            line_kwargs["color"] = "white"
        if line.get("lw") is not None:
            line_kwargs["lw"] = line["lw"]
        if line.get("label") is not None:
            line_kwargs["label"] = line["label"]
        ax.axvline(line["x"], **line_kwargs)
    for ann in spec["annotations"]:
        ax.text(ann["x"], ann["y"], ann["text"], fontsize=ann["fontsize"],
                color=ann["color"], ha=ann["ha"], rotation=ann.get("rotation", 0))

    if not spec.get("scale_first") and (spec.get("xscale") or spec.get("yscale")):
        if spec.get("xscale"):
            ax.set_xscale(spec["xscale"])
        if spec.get("yscale"):
            ax.set_yscale(spec["yscale"])
    ax.set_xlim(*spec["xlim"])
    ax.set_ylim(*spec["ylim"])
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(spec["ylabel"])
    if spec.get("xticks") is not None:
        ax.set_xticks(spec["xticks"])
        ax.set_xticklabels(spec["xticklabels"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())

    grid = spec.get("grid")
    if grid:
        if grid.get("major"):
            ax.grid(**grid["major"])
        if grid.get("minorticks_on"):
            ax.minorticks_on()
        if grid.get("minor_tick_bottom") is False:
            ax.tick_params(axis="x", which="minor", bottom=False)
        if grid.get("minor"):
            ax.grid(**grid["minor"])

    legend = spec["legend"]
    fig.tight_layout()
    legend_kwargs = {"loc": "upper center", "ncols": legend["ncols"],
                     "fontsize": legend["fontsize"]}
    if legend.get("framealpha") is not None:
        legend_kwargs["framealpha"] = legend["framealpha"]
    leg = fig.legend(**legend_kwargs)
    if slidev and leg is not None:
        # the slidev legend keeps a visible frame edge while its face stays transparent
        leg.get_frame().set_facecolor("none")
        leg.get_frame().set_edgecolor("0.75")
    if legend["top"] == "auto":
        fig.canvas.draw()
        bbox = leg.get_window_extent()
        fig.subplots_adjust(top=max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.01))
    else:
        fig.subplots_adjust(top=legend["top"])

    if slidev:
        fig.savefig(join(out_dir, f"{spec['stem']}.png"), transparent=True)
    else:
        for suffix, save_kwargs in spec["save"].items():
            fig.savefig(join(out_dir, f"{spec['stem']}.{suffix}"), **save_kwargs)
    plt.close(fig)


# --------------------------------------------------------------------- the driver

def main() -> None:
    """
    Resolve the roots, render every case of ``CASES`` and export it, or log the plan in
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

    coeff_csv = resolve_coefficients_csv(output_root, output_redirected)
    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    linear_ode_npz = join(data_root, LINEAR_ODE_CACHE_NAME)

    builders = {
        "unforced_spectrum": lambda: compute_unforced_spectrum(coeff_csv, unpitched_dir),
        "linear_ode_spectrum": lambda: compute_linear_ode_spectrum(data_root),
    }
    unknown = [case for case in CASES if case not in builders]
    if unknown:
        logger.error("unknown case(s) in CASES: %s", ", ".join(unknown))
        raise SystemExit(1)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if "unforced_spectrum" in CASES:
            if not exists(coeff_csv):
                logger.error("the coefficients CSV %s does not exist", coeff_csv)
                raise SystemExit(1)
            if not exists(unpitched_dir):
                logger.error("the unpitched forces directory %s does not exist",
                             unpitched_dir)
                raise SystemExit(1)
            logger.info("would read the coefficients CSV %s", coeff_csv)
            logger.info("would read the unpitched forces under %s", unpitched_dir)
        if "linear_ode_spectrum" in CASES:
            cfd_cache = join(data_root, CFD_CACHE_NAME)
            if not exists(linear_ode_npz):
                logger.error("the linear-ODE spectra cache %s does not exist",
                             linear_ode_npz)
                raise SystemExit(1)
            if not exists(cfd_cache):
                logger.error("the CFD cache %s does not exist", cfd_cache)
                raise SystemExit(1)
            logger.info("would read the linear-ODE spectra cache %s", linear_ode_npz)
            logger.info("would read the CFD cache %s", cfd_cache)
        for case in CASES:
            subdir, stem = CASE_OUTPUTS[case]
            logger.info("would write %s", join(output_root, subdir, f"{stem}.pdf"))
            logger.info("would write %s", join(output_root, subdir, f"{stem}.png"))
        return

    for case in CASES:
        spec = builders[case]()
        out_dir = join(output_root, spec["subdir"])
        makedirs(out_dir, exist_ok=True)
        render_spectrum(spec, out_dir)
        logger.info("saved %s.pdf/png to %s", spec["stem"], out_dir)
        slidev_dir = join(out_dir, "slidev")
        makedirs(slidev_dir, exist_ok=True)
        render_spectrum(spec, slidev_dir, slidev=True)
        logger.info("saved the slidev variant of %s to %s", spec["stem"], slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
