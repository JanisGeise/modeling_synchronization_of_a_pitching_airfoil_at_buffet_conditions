"""The frequency-sweep figure ``FFTs_vs_pitching_frequency_A{amp}``: the energy-scaled
spectra over the pitching-frequency grid as a pcolormesh image against the normalized
pitching and lift frequencies, with (and without) the overlay lines of the synchronization
phenomenology, plus the two-panel CFD comparison variants.

One script per figure type; the rendered modes are defined in ``MODES``.

- ``linear_ode``: the linear forced-oscillator sweep from the persisted cache of
  ``linear_oscillator_model.py`` (PNG only).
- ``extended``: the extended Stuart-Landau sweep from the persisted re-plot caches of the
  configured extended configuration. The default configuration ``s_from_unforced`` reads
  the ``s_growth`` caches and writes the catalogue structure
  ``synchronization_analysis_4_stuart_landau_extended/s_from_unforced/``; the complementary
  ``s_from_resonant_balance`` reads the ``resonant_balance`` caches. The CFD panels come
  from the read-only inputs: the 4x-padded catalogue spectra of the ``.pt`` cache and the
  raw-resolution spectra derived from the catalogue's interpolated lift series. The paper
  variants are exported as PNG and vector PDF. The extrapolation figures carry the
  interpolation label at the arrows' height and are written under the plain catalogue
  names.

The pcolormesh cells use explicit flat edges: the interior edges sit at the grid
midpoints, and the right edge is extended to the abscissa limit, so no white column
remains at the domain edge (model grids that already overshoot the limit are left
untouched).

A missing per-amplitude store is tolerated: only the figures whose inputs are available are
rendered, and the figures of the missing store or of a missing CFD cache are skipped.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, ``--variants``
(``zero_padding`` | ``no_zero_padding`` | ``both``; default ``both``) and ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``; the style
helper (``apply_style``) comes from ``figure_style.py``.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
import torch as pt
from matplotlib.colors import LogNorm

from argparse import ArgumentParser, Namespace
from glob import glob
from os import environ, makedirs
from os.path import abspath, basename, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from figure_style import apply_style

# the no-padding CFD spectra derivation uses the FFT helper of the model-side utils
from utils import compute_fft

from constants import (CFD_CACHE_NAME, CFD_RANGE_HZ, DT, F_B, LINEAR_ODE_CACHE_NAME,
                       S_FROM_UNFORCED)
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, EXTENDED_CONFIGURATIONS,
                              check_output_guard, model_cache_listing, model_cache_path,
                              resolve_root)

logger = logging.getLogger(__name__)

# the modes rendered by this script, in render order
MODES = ("linear_ode", "extended")

# the extended configuration and the mapping to the deployed cache tags
EXTENDED_CONFIG = "s_from_unforced"
EXTENDED_SUBDIR = join("synchronization_analysis_4_stuart_landau_extended", EXTENDED_CONFIG)
LINEAR_ODE_SUBDIR = "synchronization_analysis_2_linear_ode"
LINEAR_ODE_AMPLITUDE = 0.35  # deg, the sweep amplitude of the linear-ODE producer

# the overlay lines of the linear-ODE mode in the normalized (f_p/f_b, f_c_L/f_b) plane:
# (x0, y0, x1, y1, color, linestyle, label); the lines are drawn to x = 2.5 so that they
# cover the complete plot up to an ordinate limit of 2.5 (the axes clip them); the
# unlabeled lines stay out of the legend
LINEAR_ODE_LINES = [
    {"x": [0.0, 2.5], "y": [0.0, 2.5], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [0.0, 5.0], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [0.0, 10.0], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [0.0, 7.5], "color": "red", "ls": "--",
     "label": r"$f_{c_L} = n f_p$"},
    {"x": [0.0, 2.5], "y": [0.0, 12.5], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [1.0, 3.5], "color": "orange", "ls": "-.",
     "label": r"$f_{c_L} = f_p \pm f_b$"},
    {"x": [0.0, 2.5], "y": [-1.0, 1.5], "color": "orange", "ls": "-.", "label": None},
    {"x": [0.0, 2.5], "y": [1.0, -1.5], "color": "yellow", "ls": "--",
     "label": r"$f_{c_L} = -f_p + n f_b$"},
    {"x": [0.0, 2.5], "y": [2.0, -0.5], "color": "yellow", "ls": "--", "label": None},
]

# the overlay lines of the extended mode (the sweep figures of the extended and
# single-harmonic analyses): the buffet fundamental (dotted), the forcing harmonics (red,
# dashed), the sum sideband of the buffet fundamental (orange, dash-dotted) and the
# difference sidebands around the buffet harmonics (blue, dashed, n = 1, 2, 3); the lines
# are drawn to x = 2.5 so that they cover the complete plot up to an ordinate limit of 2.5
# (the axes clip them)
EXTENDED_AXHLINES = [{"y": 1.0, "color": "white", "ls": ":", "label": "$f_{c_L} = f_b$"}]
EXTENDED_LINES = [
    {"x": [0.0, 2.5], "y": [0.0, 2.5], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [0.0, 5.0], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [0.0, 10.0], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [0.0, 7.5], "color": "red", "ls": "--",
     "label": r"$f_{c_L} = n f_p$"},
    {"x": [0.0, 2.5], "y": [0.0, 12.5], "color": "red", "ls": "--", "label": None},
    {"x": [0.0, 2.5], "y": [1.0, 3.5], "color": "orange", "ls": "-.",
     "label": r"$f_{c_L} = f_b + f_p$"},
    {"x": [0.0, 1.0, 2.5], "y": [1.0, 0.0, 1.5], "color": "blue", "ls": "--",
     "label": r"$f_{c_L} = |n f_b - f_p|$"},
    {"x": [0.0, 1.0, 2.5], "y": [2.0, 1.0, 0.5], "color": "blue", "ls": "--",
     "label": None},
    {"x": [0.0, 1.0, 2.5], "y": [3.0, 2.0, 0.5], "color": "blue", "ls": "--",
     "label": None},
]

WATERFALL_NORM_PADDED = (5e-9, 1e-6)      # the padded model waterfall color scale
COMPARISON_NORM_PADDED = (1e-9, 1e-6)     # the padded comparison color scale
WATERFALL_NORM_NOPAD = (2e-8, 4e-6)       # the no-padding waterfall color scale (4x)
COMPARISON_NORM_NOPAD = (4e-9, 4e-6)      # the no-padding comparison color scale (4x)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the frequency-sweep figures.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the figures (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--variants", choices=("zero_padding", "no_zero_padding", "both"),
                        default="both",
                        help="which padding variants of the extended sweep to render "
                             "(default: both)")
    parser.add_argument("--configuration", choices=EXTENDED_CONFIGURATIONS,
                        default=S_FROM_UNFORCED,
                        help="extended configuration (default: s_from_unforced)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def _mesh_edges(f_p_norm: np.ndarray, f_cl_norm: np.ndarray, xlim: tuple) -> tuple:
    """
    Build the explicit pcolormesh cell edges: the interior edges at the grid midpoints and
    the right edge extended to the abscissa limit, so no white column remains at the domain
    edge. A grid that already overshoots the limit keeps its own edge (the axes clip it).

    :param f_p_norm: the pitching frequencies normalized by f_b (the mesh column centers)
    :type f_p_norm: np.ndarray
    :param f_cl_norm: the spectral frequencies normalized by f_b (the mesh row centers)
    :type f_cl_norm: np.ndarray
    :param xlim: the abscissa limits
    :type xlim: tuple
    :return: the cell-edge arrays of shape (N+1,) and (M+1,)
    :rtype: tuple
    """
    edges_p = np.empty(f_p_norm.size + 1)
    edges_p[1:-1] = 0.5 * (f_p_norm[1:] + f_p_norm[:-1])
    edges_p[0] = f_p_norm[0] - 0.5 * (f_p_norm[1] - f_p_norm[0])
    edges_p[-1] = max(f_p_norm[-1] + 0.5 * (f_p_norm[-1] - f_p_norm[-2]), xlim[1])
    edges_f = np.empty(f_cl_norm.size + 1)
    edges_f[1:-1] = 0.5 * (f_cl_norm[1:] + f_cl_norm[:-1])
    edges_f[0] = f_cl_norm[0] - 0.5 * (f_cl_norm[1] - f_cl_norm[0])
    edges_f[-1] = f_cl_norm[-1] + 0.5 * (f_cl_norm[-1] - f_cl_norm[-2])
    return edges_p, edges_f


def _draw_panel(ax: plt.Axes, f_p: np.ndarray, f_cl: np.ndarray, a_cl: np.ndarray,
                spec: dict, label: bool) -> None:
    """
    Draw one pcolormesh panel with the overlay lines of the description.

    :param ax: the axes of the panel
    :type ax: plt.Axes
    :param f_p: the pitching frequencies of the sweep in [Hz]
    :type f_p: np.ndarray
    :param f_cl: the spectral frequencies in [Hz], 1-D or one identical row per case
    :type f_cl: np.ndarray
    :param a_cl: the amplitude matrix, shape (N_frequencies_pitching, N_frequencies_cl)
    :type a_cl: np.ndarray
    :param spec: the figure description holding the normalization, the limits and the lines
    :type spec: dict
    :param label: attach the legend labels to the overlay lines
    :type label: bool
    :return: None
    :rtype: None
    """
    f_cl_1d = np.asarray(f_cl, dtype=float)
    if f_cl_1d.ndim == 2:
        f_cl_1d = f_cl_1d[0]
    f_p_norm = np.asarray(f_p, dtype=float) / spec["f_b"]
    f_cl_norm = f_cl_1d / spec["f_b"]
    edges_p, edges_f = _mesh_edges(f_p_norm, f_cl_norm, spec["xlim"])
    vmin, vmax = spec["norm"]
    # the amplitude matrix is (N_frequencies_pitching, N_frequencies_cl): the flat shading
    # consumes the transpose (columns = the pitching axis) with the matching edge arrays
    # rasterized=True: the mesh is embedded as ONE controlled-resolution raster in the PDF
    # (keeps the PDF compact and free of visible quad seams)
    ax.pcolormesh(edges_p, edges_f, np.asarray(a_cl).T,
                  norm=LogNorm(vmin=vmin, vmax=vmax, clip=True), rasterized=True)
    for line in spec.get("axhlines", []):
        ax.axhline(y=line["y"], color=line["color"], linestyle=line["ls"],
                   label=line.get("label") if label else None)
    for line in spec.get("lines", []):
        ax.plot(line["x"], line["y"], color=line["color"], linestyle=line["ls"],
                label=line.get("label") if label else None)
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    ax.set_ylim(*spec["ylim"])
    ax.set_xlim(*spec["xlim"])


def _adjust_top(fig: plt.Figure, legend, kind: str, spec: dict) -> None:
    """
    Apply the post-layout margins: a fixed top margin if the description carries one (the
    linear-ODE convention), otherwise the dynamic legend-bbox top margin for the overlay
    variants and the fixed top margin for the no-lines variants, plus the comparison-panel
    spacing.

    :param fig: the finished figure
    :type fig: plt.Figure
    :param legend: the figure legend, or None for the no-lines variants
    :type legend: plt.Legend | None
    :param kind: the figure kind ("waterfall" or "comparison")
    :type kind: str
    :param spec: the figure description (an optional fixed "top" overrides the dynamic one)
    :type spec: dict
    :return: None
    :rtype: None
    """
    if spec.get("top") is not None:
        top = spec["top"]
    elif legend is not None:
        fig.canvas.draw()
        bbox = legend.get_window_extent()
        top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.03)
    else:
        top = 0.94 if kind == "waterfall" else 0.95
    if kind == "comparison":
        fig.subplots_adjust(top=top, hspace=0.12, left=0.13)
    else:
        fig.subplots_adjust(top=top)


def render_sweep(spec: dict, out_dir: str, slidev: bool = False) -> None:
    """
    Draw and export one frequency-sweep figure (waterfall or two-panel CFD comparison)
    from a prepared description. The function does no computation: the arrays, the
    normalization, the overlay lines and the style settings all come from the description.
    The paper variant is exported as PNG and vector PDF; the slidev variant is exported as
    a transparent PNG with the dark theme (the black annotation elements inverted to
    white).

    :param spec: the figure description assembled by one of the mode functions
    :type spec: dict
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    kind = spec["kind"]
    if kind == "comparison":
        fig, axes = plt.subplots(2, 1, figsize=(6, 6.6), sharex=True, sharey=True)
        for j, (ax, panel) in enumerate(zip(axes, spec["panels"])):
            _draw_panel(ax, panel["f_p"], panel["f_cl"], panel["a_cl"], spec,
                        label=ax is axes[0])
            # shared axes, no panel titles: one supylabel for both panels and the shared
            # x-label on the bottom panel (notebook convention)
            ax.set_xlabel("")
            ax.set_ylabel("")
        axes[1].set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        fig.supylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    else:
        fig, ax = plt.subplots(figsize=(6, 3))
        _draw_panel(ax, spec["f_p"], spec["f_cl"], spec["a_cl"], spec, label=True)

    legend = fig.legend(loc="upper center", ncols=4) if spec.get("legend") else None
    if slidev and legend is not None:
        # the slidev legend keeps a visible frame edge while its face stays transparent
        # (the rcParams of the dark theme would leave it frameless)
        legend.get_frame().set_facecolor("none")
        legend.get_frame().set_edgecolor("0.75")
    if spec.get("bands"):
        # the CFD-identified range vs the extrapolated regions, cropped to the sweep's data
        # range; the two-sided arrows above the axes frame mark the regions (the identified
        # range in between stays unlabeled unless the description carries its label)
        bands = spec["bands"]
        ax = fig.axes[0]
        f_p_norm = np.asarray(spec["f_p"], dtype=float) / spec["f_b"]
        x_lo_data, x_hi_data = f_p_norm.min(), f_p_norm.max()
        cfd_lo, cfd_hi = bands["cfd_range"][0] / spec["f_b"], bands["cfd_range"][1] / spec["f_b"]
        ax.axvspan(x_lo_data, cfd_lo, color="tab:orange", alpha=0.10, zorder=0)
        ax.axvspan(cfd_hi, x_hi_data, color="tab:orange", alpha=0.10, zorder=0)
        ax.axvspan(cfd_lo, cfd_hi, color="tab:blue", alpha=0.05, zorder=0)
        ax.axvline(cfd_lo, color="white", linestyle="--", linewidth=0.8)
        ax.axvline(cfd_hi, color="white", linestyle="--", linewidth=0.8)
        trans = ax.get_xaxis_transform()
        y_arrow, tick = 1.03, 0.012
        band_color = "white" if slidev else "black"
        regions = [(x_lo_data, cfd_lo), (cfd_hi, x_hi_data)]
        labels = list(bands["labels"])
        if len(labels) == len(regions) + 1:
            regions.insert(1, (cfd_lo, cfd_hi))
        for (x_lo, x_hi), lbl in zip(regions, labels):
            ax.annotate("", xy=(x_lo, y_arrow), xytext=(x_hi, y_arrow), xycoords=trans,
                        arrowprops=dict(arrowstyle="<->", color=band_color, lw=0.8,
                                        shrinkA=0.0, shrinkB=0.0), annotation_clip=False)
            for x_end in (x_lo, x_hi):
                ax.plot([x_end, x_end], [y_arrow - tick, y_arrow + tick],
                        color=band_color, lw=0.8, transform=trans, clip_on=False)
            ax.annotate(r"$\mathrm{" + lbl + "}$",
                        ((x_lo + x_hi) / 2.0, y_arrow + 2.5 * tick), xycoords=trans,
                        ha="center", va="bottom", color=band_color,
                        annotation_clip=False)
        ax.set_xlim(x_lo_data, x_hi_data)
    fig.tight_layout()
    _adjust_top(fig, legend, kind, spec)

    stem = spec["stem"]
    if slidev:
        fig.savefig(join(out_dir, stem + ".png"), transparent=True)
    else:
        fig.savefig(join(out_dir, stem + ".png"), facecolor="white")
        fig.savefig(join(out_dir, stem + ".pdf"), facecolor="white", dpi=300)
    plt.close(fig)


def compute_linear_ode_sweep(data_root: str) -> list[dict]:
    """
    Assemble the two figure descriptions of the linear-ODE mode from the persisted sweep
    spectra: the overlay variant and the no-lines variant (PNG only in the catalogue).

    :param data_root: the data root holding the linear-ODE spectra cache
    :type data_root: str
    :return: the figure descriptions consumed by :func:`render_sweep` (empty when the cache
             is absent)
    :rtype: list[dict]
    """
    path = join(data_root, LINEAR_ODE_CACHE_NAME)
    if not exists(path):
        logger.warning("the linear-ODE spectra cache %s does not exist - the linear-ODE "
                       "sweep figures are skipped", path)
        return []
    d = np.load(path)
    f_p, f_cl, a_cl = d["f_p"], d["f_cl"], d["a_cl"]
    logger.info("the linear-ODE sweep cache holds %d pitching frequencies, "
                "%d spectral bins", f_p.size, f_cl.size)

    stem = f"FFTs_vs_pitching_frequency_A{LINEAR_ODE_AMPLITUDE:.3f}"
    base = {
        "kind": "waterfall",
        "subdir": LINEAR_ODE_SUBDIR,
        "figsize": (6, 3),
        "f_p": f_p,
        "f_cl": f_cl,
        "a_cl": a_cl,
        "f_b": F_B,
        "norm": (1e-9, 1e-6),
        "xlim": (0.2, 2.02),
        "ylim": (0, 2),
    }
    with_lines = dict(base, stem=stem, axhlines=[
        {"y": 1.0, "color": "white", "ls": ":", "label": "$f_{c_L} = f_b$"},
    ], lines=LINEAR_ODE_LINES, legend={"ncols": 4}, top=0.86)
    without_lines = dict(base, stem=stem + "_no_lines", axhlines=[], lines=[],
                         legend=None, top=0.94)
    return [with_lines, without_lines]


def _cache_amplitudes(data_root: str, tag: str, variant: str) -> list[float]:
    """
    List the amplitudes of one extended configuration from its re-plot caches of one
    padding variant.

    :param data_root: the data root holding the model-spectra caches
    :type data_root: str
    :param tag: the cache tag of the configuration ("s_from_unforced" or
                "s_from_resonant_balance")
    :type tag: str
    :param variant: the padding variant ("zero_padding" or "no_zero_padding")
    :type variant: str
    :return: the amplitudes in [deg], sorted ascending
    :rtype: list[float]
    """
    amplitudes = []
    pattern = f"spectra_model_{tag}_A*_scaled_{variant}.npz"
    flat_suffix = ("_scaled.npz" if variant == "zero_padding"
                   else "_no_zero_padding.npz")
    for path in model_cache_listing(data_root, pattern):
        name = basename(path)
        for prefix, suffix in ((f"spectra_model_{tag}_A", f"_scaled_{variant}.npz"),
                               (f"spectra_model_{tag}_padding_A", flat_suffix)):
            if name.startswith(prefix) and name.endswith(suffix):
                amplitudes.append(float(name[len(prefix):-len(suffix)]))
                break
    return sorted(amplitudes)


def cfd_nopad_panels(amplitudes_cfd: dict) -> dict:
    """
    Derive the raw-resolution (no zero-padding) energy-scaled spectra of the URANS cases from
    the catalogue cache's interpolated lift series (the cache's stored spectra are 4x
    zero-padded). One entry per amplitude key: the pitching frequencies sorted, the frequency
    grid sliced to 2.05 f_b and the amplitude spectra, shape (N_cases, N_frequencies) - the
    CFD panels of the no-zero-padding comparison figures.

    :param amplitudes_cfd: the loaded catalogue cache (per amplitude: ``f_p``, ``cl_inter``)
    :type amplitudes_cfd: dict
    :return: per amplitude key the tuple (f_p sorted, frequency grid, amplitude spectra)
    :rtype: dict
    """
    panels = {}
    for key, data in amplitudes_cfd.items():
        f_p_all = np.asarray(data["f_p"], dtype=float)
        order = np.argsort(f_p_all)
        grids, amps = None, []
        for i in order:
            cl = np.asarray(data["cl_inter"][i], dtype=float)
            cl = cl - cl.mean()
            f, a_raw = compute_fft(cl, DT, zero_padding=1)
            energy = float((cl**2).sum())
            a = a_raw / energy
            m = f <= 2.05 * F_B
            if grids is None:
                grids = f[m]
            amps.append(a[m])
        panels[key] = (f_p_all[order], grids, np.stack(amps))
    return panels


def compute_extended_sweep(data_root: str, variants: tuple[str, ...],
                           configuration: str = S_FROM_UNFORCED) -> list[dict]:
    """
    Assemble the figure descriptions of the extended mode for every available amplitude of
    the configured configuration and the requested padding variants: the padded and/or
    no-padding waterfalls, extrapolation demonstrations and CFD comparison variants. The
    model arrays come from the persisted re-plot caches, the CFD panels from the read-only
    inputs (the 4x-padded catalogue spectra of the ``.pt`` cache and the raw-resolution
    spectra derived from the catalogue's interpolated lift series). Missing stores or a
    missing CFD cache skip only the affected figures.

    :param data_root: the data root holding the model-spectra caches and the CFD inputs
    :type data_root: str
    :param variants: the padding variants to render ("zero_padding" and/or
                     "no_zero_padding")
    :type variants: tuple[str, ...]
    :return: the figure descriptions consumed by :func:`render_sweep`
    :rtype: list[dict]
    """
    tag = configuration   # the model-cache tag is the configuration name
    extended_subdir = join("synchronization_analysis_4_stuart_landau_extended", configuration)
    amplitudes = sorted({
        a for variant in variants for a in _cache_amplitudes(data_root, tag, variant)})
    if not amplitudes:
        logger.warning("no re-plot caches for the tag %s and the requested variants %s under "
                       "%s - the extended sweep figures are skipped", tag, variants, data_root)
        return []
    logger.info("the extended configuration %s (cache tag %s) holds %d amplitudes for the "
                "requested variants %s: %s", configuration, tag, len(amplitudes), variants,
                amplitudes)

    cfd_path = join(data_root, CFD_CACHE_NAME)
    amplitudes_cfd = (pt.load(cfd_path, weights_only=False) if exists(cfd_path) else None)
    if amplitudes_cfd is None:
        logger.warning("the CFD cache %s does not exist - the CFD comparison panels are "
                       "skipped", cfd_path)
    cfd_nopad = (cfd_nopad_panels(amplitudes_cfd)
                 if amplitudes_cfd is not None and "no_zero_padding" in variants else None)

    specs = []
    for amplitude in amplitudes:
        padded_path = model_cache_path(
            data_root, f"spectra_model_{tag}_A{amplitude:.3f}_scaled_zero_padding.npz")
        nopad_path = model_cache_path(
            data_root, f"spectra_model_{tag}_A{amplitude:.3f}_scaled_no_zero_padding.npz")
        padded = (np.load(padded_path)
                  if "zero_padding" in variants and exists(padded_path) else None)
        nopad = (np.load(nopad_path)
                 if "no_zero_padding" in variants and exists(nopad_path) else None)
        if padded is None and "zero_padding" in variants:
            logger.warning("the zero-padding store %s does not exist - the zero-padding "
                           "figures of A%.3f are skipped", padded_path, amplitude)
        if nopad is None and "no_zero_padding" in variants:
            logger.warning("the no-zero-padding store %s does not exist - the no-zero-padding "
                           "figures of A%.3f are skipped", nopad_path, amplitude)
        if padded is None and nopad is None:
            continue
        stem = f"FFTs_vs_pitching_frequency_A{amplitude:.3f}"
        base = {
            "f_b": F_B,
            "xlim": (0.2, 2.02),
            "ylim": (0, 2),
        }
        if padded is not None:
            waterfall = dict(base, kind="waterfall", figsize=(6, 3),
                             subdir=join(extended_subdir, "zero_padding"),
                             f_p=padded["f_p"], f_cl=padded["f_cl"],
                             a_cl=padded["a_cl_extended"], norm=WATERFALL_NORM_PADDED,
                             axhlines=EXTENDED_AXHLINES, lines=EXTENDED_LINES,
                             legend={"ncols": 4})
            specs += [dict(waterfall, stem=stem),
                      dict(waterfall, stem=stem + "_no_lines", axhlines=[], lines=[],
                           legend=None)]
        if nopad is not None:
            waterfall_nopad = dict(base, kind="waterfall", figsize=(6, 3),
                                   subdir=join(extended_subdir, "no_zero_padding"),
                                   f_p=nopad["f_p"], f_cl=nopad["f_cl"],
                                   a_cl=nopad["a_cl_extended"], norm=WATERFALL_NORM_NOPAD,
                                   axhlines=EXTENDED_AXHLINES, lines=EXTENDED_LINES,
                                   legend={"ncols": 4})
            specs += [dict(waterfall_nopad, stem=stem),
                      dict(waterfall_nopad, stem=stem + "_no_lines", axhlines=[], lines=[],
                           legend=None)]

        # the extrapolation demonstration figures: the extended grid with the CFD-identified
        # range marked vs the extrapolated regions and the identified range labeled as
        # "interpolation" at the arrows' height (written under the plain catalogue names;
        # produced for every amplitude, with or without a CFD counterpart)
        extrapolation = dict(base, kind="extrapolation", figsize=(6, 3), top=0.84,
                             norm=(5e-11, 4e-6), legend=None,
                             bands={"cfd_range": CFD_RANGE_HZ,
                                    "labels": ["extrapolation", "interpolation",
                                               "extrapolation"]})
        ext_stem = f"frequency_sweep_extrapolation_A{amplitude:.3f}"
        if padded is not None:
            extrapolation_padded = dict(extrapolation,
                                        subdir=join(extended_subdir, "zero_padding",
                                                    "extrapolation"),
                                        f_p=padded["f_p"], f_cl=padded["f_cl"],
                                        a_cl=padded["a_cl_extended"])
            specs += [dict(extrapolation_padded, stem=ext_stem,
                           axhlines=EXTENDED_AXHLINES, lines=EXTENDED_LINES),
                      dict(extrapolation_padded, stem=ext_stem + "_no_lines", axhlines=[],
                           lines=[])]
        if nopad is not None:
            extrapolation_nopad = dict(extrapolation,
                                       subdir=join(extended_subdir, "no_zero_padding",
                                                   "extrapolation"),
                                       f_p=nopad["f_p"], f_cl=nopad["f_cl"],
                                       a_cl=nopad["a_cl_extended"])
            specs += [dict(extrapolation_nopad, stem=ext_stem,
                           axhlines=EXTENDED_AXHLINES, lines=EXTENDED_LINES),
                      dict(extrapolation_nopad, stem=ext_stem + "_no_lines", axhlines=[],
                           lines=[])]

        # the CFD comparison panels: the extrapolated sweep amplitudes have no URANS
        # counterpart and skip the comparison panels
        if amplitudes_cfd is None:
            continue
        key = next((k for k in amplitudes_cfd if abs(float(k) - amplitude) < 1e-6), None)
        if key is None:
            logger.warning("no CFD counterpart for A%.3f - the comparison panels are skipped",
                           amplitude)
            continue
        if padded is not None:
            comparison = dict(base, kind="comparison", figsize=(6, 6.6),
                              subdir=join(extended_subdir, "zero_padding"),
                              panels=[{"f_p": np.asarray(amplitudes_cfd[key]["f_p"], dtype=float),
                                       "f_cl": np.asarray(amplitudes_cfd[key]["f_cl"], dtype=float),
                                       "a_cl": np.asarray(amplitudes_cfd[key]["a_cl"], dtype=float)},
                                      {"f_p": padded["f_p"], "f_cl": padded["f_cl_cfd"],
                                       "a_cl": padded["a_cl_cfd_length"]}],
                              norm=COMPARISON_NORM_PADDED, axhlines=EXTENDED_AXHLINES,
                              lines=EXTENDED_LINES, legend={"ncols": 4})
            specs += [dict(comparison, stem=stem + "_CFD_comparison"),
                      dict(comparison, stem=stem + "_CFD_comparison_no_lines", axhlines=[],
                           lines=[], legend=None)]
            if abs(amplitude - 0.875) < 1e-9:
                # the vmin-comparison variant: the A0.875 no-lines comparison with the raised
                # color-scale floor (vmin 5e-9 instead of 1e-9)
                specs.append(dict(comparison, stem=stem + "_CFD_comparison_no_lines_v2",
                                  axhlines=[], lines=[], legend=None,
                                  norm=WATERFALL_NORM_PADDED))
        if nopad is not None and cfd_nopad is not None:
            comparison_nopad = dict(base, kind="comparison", figsize=(6, 6.6),
                                    subdir=join(extended_subdir, "no_zero_padding"),
                                    panels=[{"f_p": cfd_nopad[key][0],
                                             "f_cl": cfd_nopad[key][1],
                                             "a_cl": cfd_nopad[key][2]},
                                            {"f_p": nopad["f_p"], "f_cl": nopad["f_cl_cfd"],
                                             "a_cl": nopad["a_cl_cfd_length"]}],
                                    norm=COMPARISON_NORM_NOPAD, axhlines=EXTENDED_AXHLINES,
                                    lines=EXTENDED_LINES, legend={"ncols": 4})
            specs += [dict(comparison_nopad, stem=stem + "_CFD_comparison"),
                      dict(comparison_nopad, stem=stem + "_CFD_comparison_no_lines",
                           axhlines=[], lines=[], legend=None)]
    return specs


def main() -> None:
    """
    Resolve the roots, render every mode of ``MODES`` and export it, or log the plan in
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
    variants = {"zero_padding": ("zero_padding",),
                "no_zero_padding": ("no_zero_padding",),
                "both": ("zero_padding", "no_zero_padding")}[args.variants]

    configuration = args.configuration
    builders = {"linear_ode": lambda: compute_linear_ode_sweep(data_root),
                "extended": lambda: compute_extended_sweep(data_root, variants, configuration)}
    unknown = [mode for mode in MODES if mode not in builders]
    if unknown:
        logger.error("unknown mode(s) in MODES: %s", ", ".join(unknown))
        raise SystemExit(1)

    linear_ode_npz = join(data_root, LINEAR_ODE_CACHE_NAME)
    cfd_cache = join(data_root, CFD_CACHE_NAME)
    tag = configuration   # the model-cache tag is the configuration name
    extended_caches = model_cache_listing(data_root, f"spectra_model_{tag}_A*_scaled_zero_padding.npz")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if "linear_ode" in MODES:
            if exists(linear_ode_npz):
                logger.info("would read the linear-ODE spectra cache %s", linear_ode_npz)
            else:
                logger.warning("the linear-ODE spectra cache %s does not exist - the "
                               "linear-ODE sweep figures would be skipped", linear_ode_npz)
        if "extended" in MODES:
            logger.info("requested padding variants: %s", variants)
            if not extended_caches:
                logger.warning("no padded re-plot caches for the tag %s under %s - the "
                               "extended sweep figures would be skipped", tag, data_root)
            else:
                logger.info("would read %d extended re-plot caches", len(extended_caches))
            if exists(cfd_cache):
                logger.info("would read the CFD cache %s", cfd_cache)
            else:
                logger.warning("the CFD cache %s does not exist - the CFD comparison panels "
                               "would be skipped", cfd_cache)
        for mode in MODES:
            specs = builders[mode]()
            subdirs = sorted({spec["subdir"] for spec in specs})
            if specs:
                logger.info("would render %d %s figures into %s",
                            len(specs), mode, ", ".join(subdirs))
            else:
                logger.info("no %s figures to render", mode)
        return

    for mode in MODES:
        specs = builders[mode]()
        for spec in specs:
            out_dir = join(output_root, spec["subdir"])
            makedirs(out_dir, exist_ok=True)
            render_sweep(spec, out_dir)
            slidev_dir = join(out_dir, "slidev")
            makedirs(slidev_dir, exist_ok=True)
            render_sweep(spec, slidev_dir, slidev=True)
        logger.info("the %s mode rendered %d figures", mode, len(specs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
