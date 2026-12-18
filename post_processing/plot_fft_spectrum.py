"""The shared single-spectrum figure: the frequency-domain URANS-vs-model comparison in
the forces-notebook style (log-log PSD against Sr, the 1-2-5 x-ticks, the legend above the
axes). One script per figure type: the rendered cases are defined in ``CASES``, each case
has an FFT utility below that loads its data, computes the spectra and assembles the
figure description (the spectrum entries, the legend entries, the reference lines and the
style settings), and :func:`render_spectrum` turns any such description into the exported
figure without doing computation itself.

Rendered cases:

- ``unforced_spectrum`` - the ``unforcedSpectrum`` figure: the settled unpitched record's
  spectrum against the single-line model prediction at :math:`f_{LC}`, with the
  :math:`2 f_b` and :math:`3 f_b` harmonics marked (the multi-mode content a one-mode
  model does not represent). The comparison runs on the settled window (the amplitude
  constant, the lines sharp - the full record's amplitude growth broadens the lines and
  buries the harmonics).
- ``linear_ode_spectrum`` - the ``linearOdeSpectrum`` figure: the linear forced-oscillator
  spectrum of the f_p/f_b = 0.27 case, peak-normalized, overlaid with the URANS spectrum
  of the same case (both peak-normalized).

- ``fft_comparison_*`` - the single-case FFT comparisons: the raw no-padding spectra of
  the URANS case against the extended model on the window matched to the URANS record
  length, in the ``results_fft`` style (the triadic markers on both curves). The model
  spectra come from the persisted single-case spectra; the coefficients come from the
  identified-coefficients CSV. The rendered cases are ``FFT_comparison_fp0.27_A0.350``
  (the ``fbpm2fp`` case) and ``FFT_comparison_fp1.70_A0.350``.

Further single-spectrum cases are added to ``CASES``.

Outputs: ``<output-root>/<case subdir>/<figure stem>.{pdf,png}`` (the catalogue homes).

The driven comparison cases are catalogued in the ``no_zero_padding`` variant directory;
``--variants zero_padding`` renders only the cases outside that catalogue directory.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, ``--variants``
(``zero_padding`` | ``no_zero_padding`` | ``both``; default ``both``) and ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``; the
numerical helpers (``load_cl``, ``compute_fft``) come from the model-side ``utils.py``, the
style helper (``apply_style``) from ``figure_style.py``.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
import torch as pt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join
from scipy.signal import detrend

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from figure_style import apply_style
from utils import compute_fft, load_cl

from constants import (CASE_F_P, CFD_CACHE_NAME, CFD_KEY, CHORD, DT, F_B,
                       LINEAR_ODE_CACHE_NAME, S_FROM_UNFORCED, TAU_START, TSTAR_CFD_END,
                       UNPITCHED_SUBPATH, U_INF)
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, EXTENDED_CONFIGURATIONS,
                              check_output_guard, load_coefficients, resolve_coefficients_csv,
                              resolve_root)

logger = logging.getLogger(__name__)

# the cases rendered by this script, in render order; comment a case out to skip it
CASES = ("unforced_spectrum", "linear_ode_spectrum", "fft_comparison_fbpm2fp",
         "fft_comparison_fp1p70")

# the single-case FFT comparison cases: the model spectra come from the persisted driven
# trajectories (the producer's single-case master series)
COMPARISON_CONFIGURATION = "s_from_unforced"
COMPARISON_SUBDIR = join("synchronization_analysis_4_stuart_landau_extended",
                         COMPARISON_CONFIGURATION, "no_zero_padding")
COMPARISON_AMPLITUDE = 0.35  # deg, the catalogue amplitude of the single-case comparisons
COMPARISON_CASES = (
    {"f_p": 4.0, "tag": "fbpm2fp", "label": r"$f_p / f_b = 0.27$", "kind": "fbpm2fp",
     "stem": "FFT_comparison_fp0.27_A0.350"},
    {"f_p": 25.0, "tag": "fp1.70", "label": r"$f_p / f_b = 1.70$", "kind": "fp1p70",
     "stem": "FFT_comparison_fp1.70_A0.350"},
)

# the catalogue home of each case (the dry-run logging reads this static map; the compute
# functions carry the same values in their figure descriptions)
CASE_OUTPUTS = {
    "unforced_spectrum": ("synchronization_analysis_1_unforced", "unforcedSpectrum"),
    "linear_ode_spectrum": ("synchronization_analysis_2_linear_ode", "linearOdeSpectrum"),
    "fft_comparison_fbpm2fp": (COMPARISON_SUBDIR, "FFT_comparison_fp0.27_A0.350"),
    "fft_comparison_fp1p70": (COMPARISON_SUBDIR, "FFT_comparison_fp1.70_A0.350"),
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
    parser.add_argument("--variants", choices=("zero_padding", "no_zero_padding", "both"),
                        default="both",
                        help="which catalogue variants to render: the driven comparison "
                             "cases are part of no_zero_padding (default: both)")
    parser.add_argument("--configuration", choices=EXTENDED_CONFIGURATIONS,
                        default=S_FROM_UNFORCED,
                        help="extended configuration of the comparison cases "
                             "(default: s_from_unforced)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


# ----------------------------------------------------------------- the FFT utilities

def _mark_triadic_sites(ax: plt.Axes, f: np.ndarray, a: np.ndarray, targets: dict,
                        color: str, label_sets: bool = True) -> None:
    """
    Mark the local spectral maxima nearest to the expected triadic sites, following the marker
    convention of ``analyze_forces.ipynb`` (``results_fft`` cells): each target frequency is
    matched to the maximum within 1.5 bin spacings on the given spectrum and drawn as an open
    marker in the curve color.

    :param ax: axes to draw on
    :type ax: plt.Axes
    :param f: frequencies of the spectrum (normalized or in Hz, matching the targets)
    :type f: np.ndarray
    :param a: spectral amplitudes (PSD)
    :type a: np.ndarray
    :param targets: marker groups, one dict entry per (marker, label): list of target frequencies
    :type targets: dict
    :param color: marker edge color (the color of the curve)
    :type color: str
    :param label_sets: attach the legend labels (only for the first curve; the second curve reuses
                       the same shapes without duplicating the legend entries)
    :type label_sets: bool
    :return: None
    :rtype: None
    """
    df = f[1] - f[0]
    for (marker, label), freqs_target in targets.items():
        idx = [int(np.argmax(np.where(np.abs(f - ft) < 1.5 * df, a, 0.0))) for ft in freqs_target]
        idx = [i for i in idx if a[i] > 0.0]
        lbl = label if label_sets else None
        if marker == "x":
            ax.scatter(f[idx], a[idx], marker=marker, zorder=5, s=28, facecolors=color,
                       edgecolors=color, label=lbl)
        else:
            ax.scatter(f[idx], a[idx], marker=marker, zorder=5, s=28, facecolors="none",
                       edgecolors=color, linewidths=0.9, label=lbl)


def universal_comparison_subdir(configuration: str) -> str:
    """Return the comparison catalogue directory of an extended configuration."""
    return join("synchronization_analysis_4_stuart_landau_extended", configuration,
                "no_zero_padding")


def compute_fft_comparison_case(case: dict, data_root: str,
                                configuration: str = S_FROM_UNFORCED) -> dict:
    """
    FFT utility of one single-case FFT comparison case: the raw no-padding spectrum of the
    stored URANS case against the extended model on the window matched to the URANS record
    length (the model series comes from the persisted driven trajectory of the case).

    :param case: the case entry of :data:`COMPARISON_CASES`
    :type case: dict
    :param data_root: the data root holding the CFD cache
    :type data_root: str
    :return: the figure description consumed by :func:`render_spectrum`
    :rtype: dict
    """
    f_p, f_b = case["f_p"], F_B
    trajectory = np.load(join(data_root, "model_derived", "stuart_landau_extended",
                              configuration, "integration",
                              f"driven_trajectory_A{COMPARISON_AMPLITUDE:.3f}_f{f_p:g}.npz"))
    cl_master = np.asarray(trajectory["cl"], dtype=float)
    tau_settle = int(trajectory["tau_settle"])
    f_lc = float(trajectory["omega"]) / (2.0 * np.pi)
    sr = CHORD / U_INF

    cfd = pt.load(join(data_root, CFD_CACHE_NAME), weights_only=False)[CFD_KEY]
    f_p_cfd = np.asarray(cfd["f_p"])
    i = int(np.argmin(np.abs(f_p_cfd - f_p)))
    cl = np.asarray(cfd["cl_inter"][i], dtype=float)
    cl = cl - cl.mean()
    f_cfd, a_cfd = compute_fft(cl, DT, zero_padding=1)
    n_match = (len(f_cfd) - 1) * 2

    # the record-matched model window: the last n_match samples before the CFD-length
    # window's end on the trajectory's 1 MHz grid (the master grid extends the same arange)
    tau_master = np.arange(len(cl_master)) * float(trajectory["dt"]) * U_INF / CHORD
    tau_end = TSTAR_CFD_END + tau_settle
    idx_end = int(np.searchsorted(tau_master, tau_end, side="right"))
    cl_model = detrend(cl_master[idx_end - int(n_match):idx_end], type="linear")
    cl_model = cl_model - cl_model.mean()
    f_model, a_model = compute_fft(cl_model, DT, zero_padding=1)

    if case["kind"] == "base":
        targets_cfd = targets_model = {
            ("x", r"$n\,f_p$"): [sr * n * f_p for n in (1, 2)],
            ("o", r"$n\,f_b$"): [sr * n * f_b for n in (1, 2, 3)],
            ("d", r"$n\,f_b \pm f_p$"): [sr * (f_b - f_p), sr * (f_b + f_p),
                                         sr * (2 * f_b - f_p), sr * (2 * f_b + f_p)],
            ("s", r"$f_b - 2\,f_p$"): [sr * (f_b - 2 * f_p)],
        }
    elif case["kind"] == "fbpm2fp":
        targets_cfd = {
            ("x", r"$n\,f_p$"): [sr * n * f_p for n in (1, 2)],
            ("o", r"$n\,f_b$"): [sr * n * f_b for n in (1, 2, 3)],
            ("d", r"$n\,f_b \pm f_p$"): [sr * (f_b - f_p), sr * (f_b + f_p),
                                         sr * (2 * f_b - f_p), sr * (2 * f_b + f_p)],
            ("s", r"$f_b \pm 2\,f_p$"): [sr * (f_b - 2 * f_p), sr * (f_b + 2 * f_p)],
        }
        targets_model = {
            ("x", r"$n\,f_p$"): [sr * n * f_p for n in range(1, 5)],
            ("o", r"$n\,f_b$"): [sr * f_b],
            ("d", r"$n\,f_b \pm f_p$"): [sr * (f_b - f_p), sr * (f_b + f_p)],
            ("s", r"$f_b \pm 2\,f_p$"): [sr * (f_b - 2 * f_p), sr * (f_b + 2 * f_p)],
        }
    else:  # fp1p70
        targets_cfd = {
            ("x", r"$n\,f_p$"): [sr * f_p],
            ("o", r"$n\,f_b$"): [sr * f_b, sr * 2 * f_b, sr * 3 * f_b],
            ("d", r"$n\,f_b \pm f_p$"): [sr * abs(f_b - f_p), sr * (f_b + f_p),
                                         sr * abs(2 * f_b - f_p), sr * abs(3 * f_b - f_p)],
        }
        targets_model = {
            ("x", r"$n\,f_p$"): [sr * f_p, sr * 2 * f_p],
            ("o", r"$n\,f_b$"): [sr * f_b],
            ("d", r"$n\,f_b \pm f_p$"): [sr * abs(f_lc - f_p), sr * (f_lc + f_p),
                                         sr * abs(2 * f_lc - f_p), sr * abs(3 * f_lc - f_p)],
        }
    return {
        "kind": "fft_comparison",
        "stem": case["stem"],
        "subdir": universal_comparison_subdir(configuration),
        "figsize": (6, 3),
        "f_cfd": f_cfd, "a_cfd": a_cfd, "f_model": f_model, "a_model": a_model,
        "label": case["label"],
        "targets_cfd": targets_cfd, "targets_model": targets_model,
        "xlim": (0.01, 0.4), "ylim": (1e-8, 2e-2),
        "xticks": [0.01, 0.02, 0.05, 0.1, 0.2, 0.4],
        "xticklabels": [XTICK_LABELS[tick] for tick in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4)],
    }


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
    t, cl_fluc = load_cl(unpitched_dir, 0.0)
    tau = t * U_INF / CHORD
    # the 32-cycle URANS window: tau_start = 150 to the record end (tau = 678.09); a cut at
    # exactly TAU_END = 678.0 would drop the last 370 samples and shift every FFT bin
    window = tau >= TAU_START
    f_ax, a = compute_fft(cl_fluc[window], DT, zero_padding=1)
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
    apply_style(False)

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
    f_ur, a_ur = compute_fft(np.asarray(cfd["cl_inter"], dtype=float)[j],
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
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=spec["figsize"])
    if spec.get("kind") == "fft_comparison":
        # the results_fft style of the single-case comparisons: log-log PSD vs Sr with the
        # fixed limits, the 1-2-5 ticks, the triadic markers on both curves (the legend
        # labels attached only to the first set) and the theme-dependent grid color
        sr = CHORD / U_INF
        ax.plot(spec["f_cfd"] * sr, spec["a_cfd"], label=spec["label"])
        ax.plot(spec["f_model"] * sr, spec["a_model"],
                label=r"$\mathrm{Stuart{-}Landau~(extended)}$")
        _mark_triadic_sites(ax, spec["f_cfd"] * sr, spec["a_cfd"], spec["targets_cfd"],
                            "red", label_sets=True)
        _mark_triadic_sites(ax, spec["f_model"] * sr, spec["a_model"], spec["targets_model"],
                            "red", label_sets=False)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel(r"$Sr$ $[\mathrm{-}]$")
        ax.set_ylabel(r"$\mathrm{PSD}$")
        ax.set_xlim(*spec["xlim"])
        ax.set_ylim(*spec["ylim"])
        ax.set_xticks(spec["xticks"])
        ax.set_xticklabels(spec["xticklabels"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        grid_color = "white" if slidev else "black"
        ax.grid(visible=True, which="major", linestyle="-", alpha=0.45, color=grid_color,
                axis="x")
        ax.minorticks_on()
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.grid(visible=True, which="minor", linestyle="--", alpha=0.35, color=grid_color,
                axis="x")
        fig.tight_layout()
        leg = fig.legend(ncols=3, loc="upper center", columnspacing=1.0, handletextpad=0.4)
        if slidev and leg is not None:
            leg.get_frame().set_facecolor("none")
            leg.get_frame().set_edgecolor("0.75")
        fig.subplots_adjust(top=0.80)
        stem = spec["stem"]
        if slidev:
            fig.savefig(join(out_dir, stem + ".png"), transparent=True)
        else:
            fig.savefig(join(out_dir, stem + ".png"), facecolor="white")
            fig.savefig(join(out_dir, stem + ".pdf"), facecolor="white", dpi=300)
        plt.close(fig)
        return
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
    with_no_zero_padding = args.variants in ("no_zero_padding", "both")
    cases = tuple(case for case in CASES
                  if with_no_zero_padding or not case.startswith("fft_comparison"))

    coeff_csv = resolve_coefficients_csv(data_root)
    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    linear_ode_npz = join(data_root, LINEAR_ODE_CACHE_NAME)
    cfd_cache = join(data_root, CFD_CACHE_NAME)

    configuration = args.configuration
    builders = {
        "unforced_spectrum": lambda: [compute_unforced_spectrum(coeff_csv, unpitched_dir)],
        "linear_ode_spectrum": lambda: [compute_linear_ode_spectrum(data_root)],
        "fft_comparison_fbpm2fp": lambda: [compute_fft_comparison_case(COMPARISON_CASES[0],
                                                                       data_root, configuration)],
        "fft_comparison_fp1p70": lambda: [compute_fft_comparison_case(COMPARISON_CASES[1],
                                                                      data_root, configuration)],
    }
    unknown = [case for case in cases if case not in builders]
    if unknown:
        logger.error("unknown case(s) in CASES: %s", ", ".join(unknown))
        raise SystemExit(1)

    if "unforced_spectrum" in cases and not exists(coeff_csv):
        logger.error("the coefficients CSV %s does not exist", coeff_csv)
        raise SystemExit(1)
    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        logger.info("requested padding variants: %s", args.variants)
        if "unforced_spectrum" in cases:
            if not exists(unpitched_dir):
                logger.error("the unpitched forces directory %s does not exist",
                             unpitched_dir)
                raise SystemExit(1)
            logger.info("would read the coefficients CSV %s", coeff_csv)
            logger.info("would read the unpitched forces under %s", unpitched_dir)
        if "linear_ode_spectrum" in cases:
            if not exists(linear_ode_npz):
                logger.error("the linear-ODE spectra cache %s does not exist",
                             linear_ode_npz)
                raise SystemExit(1)
            if not exists(cfd_cache):
                logger.error("the CFD cache %s does not exist", cfd_cache)
                raise SystemExit(1)
            logger.info("would read the linear-ODE spectra cache %s", linear_ode_npz)
            logger.info("would read the CFD cache %s", cfd_cache)
        if any(case.startswith("fft_comparison") for case in cases):
            if not exists(cfd_cache):
                logger.error("the CFD cache %s does not exist", cfd_cache)
                raise SystemExit(1)
            logger.info("would read the driven trajectories and the CFD cache %s", cfd_cache)
        for case in cases:
            subdir, stem = CASE_OUTPUTS[case]
            if case.startswith("fft_comparison"):
                subdir = universal_comparison_subdir(configuration)
            logger.info("would write %s", join(output_root, subdir, f"{stem}.pdf"))
            logger.info("would write %s", join(output_root, subdir, f"{stem}.png"))
        return

    for case in cases:
        for spec in builders[case]():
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
