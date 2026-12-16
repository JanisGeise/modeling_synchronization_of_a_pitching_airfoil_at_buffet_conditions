r"""
    Single-case PSD comparison at the off-resonant case $f_p/f_b = 1.70$ ($f_p = 25$ Hz,
    $A_p/\alpha_0 = 0.1$), the companion of ``plot_fft_comparison_extended_no_padding_fbpm2fp``.
    Both the URANS case and the model are quasiperiodic here, and the dominant lines agree:
    the buffet line, the forced harmonics and the first-order sidebands appear in both, while
    in the energy-scaled sweep representation the sidebands are hardly visible.

    Marker convention as in the fbpm2fp variant, restricted to the sites with genuine peaks at
    this case (peak audit 2026-12-12): crosses $n f_p$ (the model $n = 1, 2$; the URANS $n = 1$),
    circles $n f_b$ (the model $n = 1$; the URANS $n = 1, 2$), diamonds $n f_b \pm f_p$ (both
    curves). The second-order sites $f_b \pm 2 f_p$ carry no peaks in either curve and stay
    unmarked.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

from os.path import join, dirname, abspath

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import plot_fft_comparison_extended_no_padding as base
import plot_fft_comparison_extended_no_padding_fbpm2fp as v
import analyze_synchronization_stuart_landau_extended as ext

F_P = 25.0        # Hz (f_p / f_b = 1.70, off-resonant quasiperiodic case)
F_LC = base.load_identified_coefficients()["omega"] / (2.0 * np.pi)
AMPLITUDE = base.AMPLITUDE
F_B = base.F_B

SAVE_PNG = join(ext.FIG_DIR_NOPAD,
                f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp1.70_A{AMPLITUDE:.3f}.png")
SLIDEV_PNG = join(ext.SLIDEV_DIR_NOPAD,
                  f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp1.70_A{AMPLITUDE:.3f}.png")


def plot_comparison_fp1p77(f_cfd: np.ndarray, a_cfd: np.ndarray, f_model: np.ndarray,
                           a_model: np.ndarray, save_path: str, slidev: bool = False) -> None:
    r"""
    Plot the raw URANS and extended-model spectra at the off-resonant case with the marker
    convention of ``plot_comparison_fbpm2fp``, restricted to the genuine-peak sites.
    """
    ext.apply_style(slidev)
    sr = ext.CHORD / ext.U_INF
    # per-curve marker sets: only the sites where the respective curve carries a genuine peak
    # (peak audit 2026-12-12): the model cascade reaches 2 f_p, the URANS carries 2 f_b and 3 f_b;
    # the difference-sideband family n f_b - f_p (n = 1..3, the model counterpart n f_LC - f_p)
    # peaks in both curves; the difference targets need abs() since f_p > f_b here. The
    # second-order sites f_b +- 2 f_p (the model counterpart 2 f_p +- f_LC, the same bins) stay
    # unmarked: their peaks sit at the spectral floor in both curves and are not really visible
    targets_cfd = {
        ("x", r"$n\,f_p$"): [sr * F_P],
        ("o", r"$n\,f_b$"): [sr * F_B, sr * 2 * F_B, sr * 3 * F_B],
        ("d", r"$n\,f_b \pm f_p$"): [sr * abs(F_B - F_P), sr * (F_B + F_P),
                                      sr * abs(2 * F_B - F_P), sr * abs(3 * F_B - F_P)],
    }
    targets_model = {
        ("x", r"$n\,f_p$"): [sr * F_P, sr * 2 * F_P],
        ("o", r"$n\,f_b$"): [sr * F_B],
        ("d", r"$n\,f_b \pm f_p$"): [sr * abs(F_LC - F_P), sr * (F_LC + F_P),
                                      sr * abs(2 * F_LC - F_P), sr * abs(3 * F_LC - F_P)],
    }
    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    line_cfd, = ax.plot(f_cfd * sr, a_cfd, label=r"$f_p / f_b = 1.70$")
    line_model, = ax.plot(f_model * sr, a_model,
                          label=r"$\mathrm{Stuart{-}Landau~(extended)}$")
    base._mark_triadic_sites(ax, f_cfd * sr, a_cfd, targets_cfd, "red", label_sets=True)
    base._mark_triadic_sites(ax, f_model * sr, a_model, targets_model, "red", label_sets=False)

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"$Sr$ $[\mathrm{-}]$")
    ax.set_ylabel(r"$\mathrm{PSD}$")
    ax.set_xlim(0.01, 0.4)
    ax.set_ylim(1e-8, 2e-2)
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
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, ncol=3, loc="upper center",
               columnspacing=1.0, handletextpad=0.4)
    fig.subplots_adjust(top=0.80)
    ext.export_figure(save_path, slidev)
    plt.close(fig)


def main() -> None:
    f_cfd, a_cfd = base.cfd_spectrum(F_P)
    n_match = (len(f_cfd) - 1) * 2
    f_model, a_model = base.model_spectrum(F_P, AMPLITUDE, n_match=n_match)
    df = f_cfd[1] - f_cfd[0]
    print(f"case: A_p = {AMPLITUDE} deg, f_p = {F_P} Hz (f_p / f_b = {F_P / F_B:.3f}); "
          f"df = {df:.3f} Hz, model window matched to the URANS record ({n_match} samples)")
    plot_comparison_fp1p77(f_cfd, a_cfd, f_model, a_model, SAVE_PNG, slidev=False)
    plot_comparison_fp1p77(f_cfd, a_cfd, f_model, a_model, SLIDEV_PNG, slidev=True)
    print(f"saved {SAVE_PNG} (+pdf) and the slidev variant")


if __name__ == "__main__":
    main()
