r"""
    Version 3 of the URANS vs. extended Stuart--Landau spectrum comparison: the marker
    families are drawn in the color of the curve they mark (URANS markers in the URANS color,
    model markers in the model color), and each family appears in the legend only once.

    Content is the same as ``plot_fft_comparison_extended_no_padding_fbpm2fp.py``:
    the second-order sideband family of the URANS spectrum is marked as
    :math:`f_b \pm 2 f_p` (open squares), the model's visible peaks are marked as
    :math:`n f_p` (crosses, all visible harmonics), :math:`f_b` (circles),
    :math:`f_b \pm f_p` (diamonds) and :math:`n f_p \pm f_{LC}` (open triangles, the
    combination tones that exist only in the model).

    The legend entries refer to the URANS set (blue) for the shared families and to the model
    color for the model-only combination-tone family; the model's own copies of the shared
    shapes are drawn without duplicate legend entries.

    The original figure is NOT overwritten: the outputs carry the ``_fbpm2fp_v3`` suffix.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from os.path import join, dirname, abspath

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import plot_fft_comparison_extended_no_padding as base
import analyze_synchronization_stuart_landau_extended as ext

# case: catalogue grid case at f_p / f_b = 0.27 (identical to the original figure)
F_P = base.F_P
AMPLITUDE = base.AMPLITUDE
F_B = base.F_B

SUFFIX = "_fbpm2fp_v3"
SAVE_PNG = join(ext.FIG_DIR_NOPAD,
                f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A{AMPLITUDE:.3f}{SUFFIX}.png")
SLIDEV_PNG = join(ext.SLIDEV_DIR_NOPAD,
                  f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A{AMPLITUDE:.3f}{SUFFIX}.png")


def plot_comparison_v3(f_cfd: np.ndarray, a_cfd: np.ndarray, f_model: np.ndarray,
                       a_model: np.ndarray, save_path: str, slidev: bool = False) -> None:
    r"""
    Plot the raw URANS and extended-model spectra with curve-colored marker families and one
    legend entry per family.

    :param f_cfd: URANS frequencies in [Hz]
    :type f_cfd: np.ndarray
    :param a_cfd: raw URANS spectral amplitudes (PSD)
    :type a_cfd: np.ndarray
    :param f_model: model frequencies in [Hz]
    :type f_model: np.ndarray
    :param a_model: raw model spectral amplitudes (PSD)
    :type a_model: np.ndarray
    :param save_path: path of the PNG export
    :type save_path: str
    :param slidev: whether to export the dark slidev variant (transparent background)
    :type slidev: bool
    :return: None
    :rtype: None
    """
    ext.apply_style(slidev)

    # triadic marker groups, converted from frequencies in Hz to the abscissa Strouhal number
    sr = ext.CHORD / ext.U_INF
    f_lc = base.load_identified_coefficients()["omega"] / (2.0 * np.pi)
    targets = {
        ("x", r"$n\,f_p$"): [sr * n * F_P for n in (1, 2)],
        ("o", r"$n\,f_b$"): [sr * n * F_B for n in (1, 2, 3)],
        ("d", r"$n\,f_b \pm f_p$"): [sr * (F_B - F_P), sr * (F_B + F_P),
                                      sr * (2 * F_B - F_P), sr * (2 * F_B + F_P)],
        ("s", r"$f_b \pm 2\,f_p$"): [sr * (F_B - 2 * F_P), sr * (F_B + 2 * F_P)],
    }
    # model: only sites with an actual peak (all visible harmonics, buffet line, first-order
    # sidebands, combination tones); no squared second-order sidebands, no floored 2 f_b/3 f_b
    model_targets = {
        ("x", r"$n\,f_p$"): [sr * n * F_P for n in range(1, 8)],
        ("o", r"$n\,f_b$"): [sr * F_B],
        ("d", r"$n\,f_b \pm f_p$"): [sr * (F_B - F_P), sr * (F_B + F_P)],
        ("v", r"$n\,f_p \pm f_{LC}$"): [sr * (f_lc + 2 * F_P), sr * (f_lc + 3 * F_P),
                                       sr * abs(2 * F_P - f_lc), sr * abs(3 * F_P - f_lc)],
    }

    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    line_cfd, = ax.plot(f_cfd * ext.CHORD / ext.U_INF, a_cfd, label=r"$f_p / f_b = 0.27$")
    line_model, = ax.plot(f_model * ext.CHORD / ext.U_INF, a_model,
                          label=r"$\mathrm{Stuart{-}Landau~(extended)}$")
    color_cfd = line_cfd.get_color()
    color_model = line_model.get_color()
    # markers in the curve color; legend labels only from the URANS set (one entry per family)
    base._mark_triadic_sites(ax, f_cfd * ext.CHORD / ext.U_INF, a_cfd, targets, color_cfd,
                             label_sets=True)
    base._mark_triadic_sites(ax, f_model * ext.CHORD / ext.U_INF, a_model, model_targets,
                             color_model, label_sets=False)

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"$Sr$ $[\mathrm{-}]$")
    ax.set_ylabel(r"$\mathrm{PSD}$")
    ax.set_xlim(0.01, 0.4)     # notebook limits of the results_fft_low_frequency figures (x)
    ax.set_ylim(1e-8, 2e-2)    # notebook limits of the results_fft_low_frequency figures (y)

    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels([r"$\mathdefault{0.01}$", r"$\mathdefault{0.02}$", r"$\mathdefault{0.05}$",
                        r"$\mathdefault{0.1}$", r"$\mathdefault{0.2}$", r"$\mathdefault{0.4}$"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    grid_color = "white" if slidev else "black"
    ax.grid(visible=True, which="major", linestyle="-", alpha=0.45, color=grid_color, axis="x")
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.grid(visible=True, which="minor", linestyle="--", alpha=0.35, color=grid_color, axis="x")

    fig.tight_layout()
    # the model-only combination-tone family has no label from the scatter calls; add a proxy
    # handle in the model color so it appears once in the legend
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker="v", markersize=5.3,
                          markerfacecolor="none", markeredgecolor=color_model,
                          markeredgewidth=0.9))
    labels.append(r"$n\,f_p \pm f_{LC}$")
    fig.legend(handles=handles, labels=labels, ncol=4, loc="upper center",
               columnspacing=1.0, handletextpad=0.4)
    fig.subplots_adjust(top=0.80)
    ext.export_figure(save_path, slidev)
    plt.close(fig)


def main() -> None:
    """
    Compute the two raw spectra and plot the v3 variant (paper PNG + PDF, slidev PNG).

    :return: None
    :rtype: None
    """
    f_cfd, a_cfd = base.cfd_spectrum(F_P)
    n_match = (len(f_cfd) - 1) * 2
    f_model, a_model = base.model_spectrum(F_P, AMPLITUDE, n_match=n_match)

    print(f"v3: A_p = {AMPLITUDE} deg, f_p = {F_P} Hz (f_p / f_b = {F_P / F_B:.3f}); "
          f"curve-colored markers, one legend entry per family")
    plot_comparison_v3(f_cfd, a_cfd, f_model, a_model, SAVE_PNG, slidev=False)
    plot_comparison_v3(f_cfd, a_cfd, f_model, a_model, SLIDEV_PNG, slidev=True)
    print(f"saved {SAVE_PNG} (+pdf) and the slidev variant")


if __name__ == "__main__":
    main()
