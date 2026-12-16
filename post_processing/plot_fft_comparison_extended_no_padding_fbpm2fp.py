r"""
    Variant of ``plot_fft_comparison_extended_no_padding.py`` with the second-order sideband
    family of the URANS spectrum marked as :math:`f_b \pm 2 f_p` (two open squares) instead of
    the single difference sideband :math:`f_b - 2 f_p`.

    The marker convention follows ``results_fft_low_frequency_v5_unscaled.png`` of the URANS
    single-case comparison (``run/plots/URANS_blockMesh/
    synchronization_analysis_mesh_motion/no_zero_padding/comparison_single_cases/``): the
    squares sit on the local maxima of the URANS spectrum within 1.5 bin spacings of
    :math:`f_b - 2 f_p = 6.68` Hz and :math:`f_b + 2 f_p = 22.68` Hz.

    The squares are drawn on the URANS curve ONLY. The extended model's peaks near these
    frequencies are different lines (the cubic combinations :math:`2 f_p - f_{LC}` at
    :math:`6.79` Hz and :math:`f_{LC} + 2 f_p` at :math:`22.5` Hz), not second-order triadic
    sidebands, so marking them with the sideband squares would misattribute them.

    On the model curve only the sites where the model actually has a peak are marked: the
    forced lines :math:`n f_p` (visible harmonics marked up to :math:`n = 4`), the buffet line
    :math:`f_b` and the first-order sidebands :math:`f_b \pm f_p`. The higher buffet harmonics
    :math:`2 f_b`, :math:`3 f_b` and their sidebands :math:`2 f_b \pm f_p` lie on the model's
    numerical floor (no spectral peak there), so their markers are omitted on the model curve;
    they remain marked on the URANS curve, where they are real peaks.

    The model-only lines that the single-mode nonlinearity builds by mixing the forced
    components with the limit cycle are marked with open triangles,
    :math:`n f_p \pm f_{LC}`: the difference tones :math:`2 f_p - f_{LC}` and
    :math:`3 f_p - f_{LC}` and the upper combinations :math:`f_{LC} + 2 f_p` and
    :math:`f_{LC} + 3 f_p`. They are deterministic model artefacts without a URANS
    counterpart and are therefore drawn on the model curve only.

    The original figure is NOT overwritten: the outputs carry the ``_fbpm2fp`` suffix
    (paper PNG + PDF and slidev PNG).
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

SUFFIX = "_fbpm2fp"
SAVE_PNG = join(ext.FIG_DIR_NOPAD,
                f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A{AMPLITUDE:.3f}{SUFFIX}.png")
SLIDEV_PNG = join(ext.SLIDEV_DIR_NOPAD,
                  f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A{AMPLITUDE:.3f}{SUFFIX}.png")


def plot_comparison_fbpm2fp(f_cfd: np.ndarray, a_cfd: np.ndarray, f_model: np.ndarray,
                            a_model: np.ndarray, save_path: str, slidev: bool = False) -> None:
    r"""
    Plot the raw URANS and extended-model spectra with the second-order sideband family
    :math:`f_b \pm 2 f_p` marked on the URANS curve (two open squares), everything else as in
    ``plot_fft_comparison_extended_no_padding.plot_comparison``.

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

    # triadic marker groups (cf. the results_fft cells of analyze_forces.ipynb and the v5
    # single-case figure), converted from frequencies in Hz to the Strouhal number of the abscissa
    sr = ext.CHORD / ext.U_INF
    targets = {
        ("x", r"$n\,f_p$"): [sr * n * F_P for n in (1, 2)],
        ("o", r"$n\,f_b$"): [sr * n * F_B for n in (1, 2, 3)],
        ("d", r"$n\,f_b \pm f_p$"): [sr * (F_B - F_P), sr * (F_B + F_P),
                                      sr * (2 * F_B - F_P), sr * (2 * F_B + F_P)],
        ("s", r"$f_b \pm 2\,f_p$"): [sr * (F_B - 2 * F_P), sr * (F_B + 2 * F_P)],
    }
    # the second-order sideband family marks the URANS signature only; the model's peaks at
    # these frequencies are cubic combination tones, so they stay unmarked by the squares. The
    # higher buffet harmonics 2 f_b, 3 f_b and their sidebands 2 f_b +/- f_p have no peak in
    # the model (numerical floor), so they are not marked on the model curve either. The model
    # curve gets all its visible forced harmonics and the combination tones n f_p +/- f_LC.
    # the model cascade is marked up to 4 f_p (the 5 f_p marker is removed; the higher
    # harmonics sit close to the spectral floor). The model reproduces the second-order
    # sideband frequencies f_b +- 2 f_p (the 2 f_p forced line mixed with the carrier f_LC;
    # f_LC - f_b = 0.036 Hz puts them in the same bins), so the squares are marked on the
    # model curve as well; the combination-tone triangles are dropped as duplicates.
    f_lc = base.load_identified_coefficients()["omega"] / (2.0 * np.pi)
    model_targets = {
        ("x", r"$n\,f_p$"): [sr * n * F_P for n in range(1, 5)],
        ("o", r"$n\,f_b$"): [sr * F_B],
        ("d", r"$n\,f_b \pm f_p$"): [sr * (F_B - F_P), sr * (F_B + F_P)],
        ("s", r"$f_b \pm 2\,f_p$"): [sr * (F_B - 2 * F_P), sr * (F_B + 2 * F_P)],
    }

    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    line_cfd, = ax.plot(f_cfd * ext.CHORD / ext.U_INF, a_cfd, label=r"$f_p / f_b = 0.27$")
    line_model, = ax.plot(f_model * ext.CHORD / ext.U_INF, a_model,
                          label=r"$\mathrm{Stuart{-}Landau~(extended)}$")
    # mark the triadic sites on the curves in red; the legend labels are attached only to the
    # first (URANS) set, so each shape appears once in the legend
    base._mark_triadic_sites(ax, f_cfd * ext.CHORD / ext.U_INF, a_cfd, targets, "red",
                             label_sets=True)
    base._mark_triadic_sites(ax, f_model * ext.CHORD / ext.U_INF, a_model, model_targets, "red",
                             label_sets=False)

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"$Sr$ $[\mathrm{-}]$")
    ax.set_ylabel(r"$\mathrm{PSD}$")
    ax.set_xlim(0.01, 0.4)     # notebook limits of the results_fft_low_frequency figures (x)
    ax.set_ylim(1e-8, 2e-2)    # notebook limits of the results_fft_low_frequency figures (y)

    # plain 1-2-5 x ticks with math-mode labels (as in the notebook cell)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels([r"$\mathdefault{0.01}$", r"$\mathdefault{0.02}$", r"$\mathdefault{0.05}$",
                        r"$\mathdefault{0.1}$", r"$\mathdefault{0.2}$", r"$\mathdefault{0.4}$"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    # grid style of the results_fft figures (major solid, minor dashed, along the abscissa)
    grid_color = "white" if slidev else "black"
    ax.grid(visible=True, which="major", linestyle="-", alpha=0.45, color=grid_color, axis="x")
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.grid(visible=True, which="minor", linestyle="--", alpha=0.35, color=grid_color, axis="x")

    fig.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, ncol=3, loc="upper center",
               columnspacing=1.0, handletextpad=0.4)
    fig.subplots_adjust(top=0.80)
    ext.export_figure(save_path, slidev)
    plt.close(fig)


def main() -> None:
    """
    Compute the two raw spectra and plot the fb +/- 2 fp variant (paper PNG + PDF, slidev PNG).

    :return: None
    :rtype: None
    """
    f_cfd, a_cfd = base.cfd_spectrum(F_P)
    n_match = (len(f_cfd) - 1) * 2
    f_model, a_model = base.model_spectrum(F_P, AMPLITUDE, n_match=n_match)

    sr = ext.CHORD / ext.U_INF
    df = f_cfd[1] - f_cfd[0]
    print(f"case: A_p = {AMPLITUDE} deg, f_p = {F_P} Hz (f_p / f_b = {F_P / F_B:.3f}); "
          f"df = {df:.3f} Hz, model window matched to the URANS record ({n_match} samples)")
    for label, f_target in (("f_b - 2 f_p", F_B - 2 * F_P), ("f_b + 2 f_p", F_B + 2 * F_P)):
        m = np.abs(f_cfd - f_target) < 1.5 * df
        k = int(np.argmax(np.where(m, a_cfd, 0.0)))
        print(f"{label}: target {f_target:.3f} Hz (Sr = {f_target * sr:.5f}) -> "
              f"marked {f_cfd[k]:.3f} Hz (Sr = {f_cfd[k] * sr:.5f}), a = {a_cfd[k]:.3e}")

    plot_comparison_fbpm2fp(f_cfd, a_cfd, f_model, a_model, SAVE_PNG, slidev=False)
    plot_comparison_fbpm2fp(f_cfd, a_cfd, f_model, a_model, SLIDEV_PNG, slidev=True)
    print(f"saved {SAVE_PNG} (+pdf) and the slidev variant")


if __name__ == "__main__":
    main()
