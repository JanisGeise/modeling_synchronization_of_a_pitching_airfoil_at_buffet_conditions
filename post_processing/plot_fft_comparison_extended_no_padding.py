r"""
    Single-spectrum comparison of the extended Stuart-Landau model against one URANS pitching
    case at :math:`f_p/f_b \approx 0.27` (:math:`A_p = 0.35` deg, :math:`f_p = 4` Hz; the
    catalogue case of the low-frequency triadic region).

    Both spectra are computed WITHOUT zero-padding (``nfft = N``, raw resolution
    :math:`\Delta f = 1/T \approx 0.45` Hz) and WITHOUT energy scaling (raw Welch amplitudes of
    the mean-subtracted :math:`c_L` signals, in physical units) - i.e. the "no zero-padding,
    unscaled" variant of the catalogue spectra, compared directly. The URANS case is the stored
    analysis window (:math:`\tau \in [150, 678]`); the model is evaluated on the CFD-length
    window (:math:`\tau \in (143, 678]`) with the identified coefficients of the extended model
    (``identified_coefficients.csv``).

    The figure marks the expected spectral content: the pitching line :math:`f_p`, the buffet
    line :math:`f_b`, the first-order sidebands :math:`f_b \pm f_p` and the harmonics of
    :math:`f_p`. It shows what the single-mode model reproduces (the buffet line, the forced and
    second-harmonic lines, the sidebands) and what it cannot (the sideband families around the
    harmonics of :math:`f_b`, :math:`n f_b \pm f_p`, present in the URANS spectrum because the
    real lift waveform is not sinusoidal).

    Output (paper PNG + PDF and slidev PNG) goes to the extended-model directory
    ``run/plots/synchronization_analysis_4_stuart_landau_extended``.
"""
import sys
import numpy as np
import torch as pt
import matplotlib.pyplot as plt

from csv import DictReader
from scipy.signal import detrend
from os.path import join, dirname, abspath

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from utils import compute_fft
import analyze_synchronization_stuart_landau_extended as ext

# case: catalogue grid case at f_p / f_b = 0.27
F_P = 4.0        # Hz (f_p / f_b = 0.2726, cf. the 0.27 of the triadic-region discussion)
AMPLITUDE = 0.35  # deg, A_p / alpha_0 = 0.1
F_B = ext.F_B

# output files: the no-zero-padding variant directory of the extended-model analysis
SAVE_PNG = join(ext.FIG_DIR_NOPAD, f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A{AMPLITUDE:.3f}.png")
SLIDEV_PNG = join(ext.SLIDEV_DIR_NOPAD, f"FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A{AMPLITUDE:.3f}.png")


def load_identified_coefficients() -> dict:
    """
    Read the identified coefficients of the extended model from the persisted CSV.

    :return: coefficients keyed by symbol
    :rtype: dict
    """
    return {row["symbol"]: float(row["value"])
            for row in DictReader(open(join(ext.SAVE_DIR, "identified_coefficients.csv")))}


def cfd_spectrum(f_p: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Raw (unscaled, no zero-padding) spectrum of the stored URANS case closest to the pitching
    frequency ``f_p``.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :return: frequencies in [Hz] and raw spectral amplitudes
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    cfd = pt.load(ext.CFD_PT, weights_only=False)[ext.CFD_KEY]
    f_p_cfd = np.asarray(cfd["f_p"])
    i = int(np.argmin(np.abs(f_p_cfd - f_p)))
    cl = np.asarray(cfd["cl_inter"][i], dtype=float)
    cl = cl - cl.mean()
    f_cl, a_cl = compute_fft(cl, ext.DT, zero_padding=1)
    return f_cl, a_cl


def model_spectrum(f_p: float, amplitude: float, n_match: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Raw (unscaled, no zero-padding) spectrum of the extended Stuart-Landau model on the
    settled CFD-length window (shifted by the settling discard tau_settle, so the drive-on
    transient is excluded - matching the catalogue figures). With ``n_match`` the window is
    the last ``n_match`` samples instead, matching the stored URANS record length so both
    spectra share the bin grid and the buffet line sits on-bin for both.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :param amplitude: pitching amplitude in [deg]
    :type amplitude: float
    :param n_match: window length in samples matching the URANS record; None uses the
                    tau-based CFD-length window
    :type n_match: int | None
    :return: frequencies in [Hz] and raw spectral amplitudes
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    coeffs = load_identified_coefficients()
    tau_settle = int(coeffs.get("tau_settle", 348))
    t_eval = np.arange(0.0, (ext.TSTAR_CFD_END + tau_settle) * ext.CHORD / ext.U_INF, ext.DT)
    tau = t_eval * ext.U_INF / ext.CHORD
    if n_match is not None:
        window = np.zeros(len(t_eval), dtype=bool)
        window[len(t_eval) - int(n_match):] = True
    else:
        window = ((tau > ext.TSTAR_START + tau_settle) & (tau <= ext.TSTAR_CFD_END + tau_settle))
    cl = ext.solve_case(f_p, t_eval, coeffs["lambda"], coeffs["omega"], coeffs["beta"],
                        coeffs["F1_1"], coeffs["F1_2"], coeffs["F0_1"], coeffs["F2_1"],
                        coeffs["F0_0"], coeffs["s"], amplitude)
    cl = detrend(cl[window], type="linear")
    cl = cl - cl.mean()
    f_cl, a_cl = compute_fft(cl, ext.DT, zero_padding=1)
    return f_cl, a_cl


def _mark_triadic_sites(ax: plt.Axes, f: np.ndarray, a: np.ndarray, targets: dict,
                        color: str, label_sets: bool = True) -> None:
    """
    Mark the local spectral maxima nearest to the expected triadic sites, following the marker
    convention of ``analyze_forces.ipynb`` (``results_fft`` cells): each target frequency is
    matched to the maximum within 1.5 bin spacings on the given spectrum and drawn as an open
    marker in the curve color.

    :param ax: axes to draw on
    :type ax: plt.Axes
    :param f: frequencies of the spectrum in [Hz]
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


def plot_comparison(f_cfd: np.ndarray, a_cfd: np.ndarray, f_model: np.ndarray,
                    a_model: np.ndarray, save_path: str, slidev: bool = False) -> None:
    r"""
    Plot the raw spectra of the URANS case and the extended model on one axes in the style of the
    ``results_fft`` figures of ``analyze_forces.ipynb``: abscissa = Strouhal number
    :math:`Sr = f c / U_\infty`, ordinate = PSD, both logarithmic with the fixed limits
    :math:`Sr \in [10^{-2}, 1]` and PSD :math:`\in [10^{-10}, 2 \times 10^{-2}]`, the default color
    cycle, major/minor grid, legend above the axes and open triadic markers (n f_p, n f_b, n f_b +/- f_p, f_b - 2 f_p)
    at the local maxima of both curves.

    :param f_cfd: CFD frequencies in [Hz]
    :type f_cfd: np.ndarray
    :param a_cfd: raw CFD spectral amplitudes (PSD)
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

    # triadic marker groups (cf. the results_fft cells of analyze_forces.ipynb), converted from
    # frequencies in Hz to the Strouhal number of the abscissa
    sr = ext.CHORD / ext.U_INF
    targets = {
        ("x", r"$n\,f_p$"): [sr * n * F_P for n in (1, 2)],
        ("o", r"$n\,f_b$"): [sr * n * F_B for n in (1, 2, 3)],
        ("d", r"$n\,f_b \pm f_p$"): [sr * (F_B - F_P), sr * (F_B + F_P),
                                      sr * (2 * F_B - F_P), sr * (2 * F_B + F_P)],
        ("s", r"$f_b - 2\,f_p$"): [sr * (F_B - 2 * F_P)],
    }

    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    # default color cycle, as in the results_fft figures of analyze_forces.ipynb (case 0 = C0,
    # case 1 = C1); the label of the pitching case follows the notebook format
    line_cfd, = ax.plot(f_cfd * ext.CHORD / ext.U_INF, a_cfd, label=r"$f_p / f_b = 0.27$")
    line_model, = ax.plot(f_model * ext.CHORD / ext.U_INF, a_model,
                          label=r"$\mathrm{Stuart{-}Landau~(extended)}$")
    # mark the triadic sites on BOTH curves in the respective curve color; the legend labels are
    # attached only to the first (URANS) set, so each shape appears once in the legend and the
    # colors map to the curves
    _mark_triadic_sites(ax, f_cfd * ext.CHORD / ext.U_INF, a_cfd, targets, "red", label_sets=True)
    _mark_triadic_sites(ax, f_model * ext.CHORD / ext.U_INF, a_model, targets, "red", label_sets=False)

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"$Sr$ $[\mathrm{-}]$")
    ax.set_ylabel(r"$\mathrm{PSD}$")
    ax.set_xlim(0.01, 0.4)     # notebook limits of the results_fft_low_frequency figures (x)
    ax.set_ylim(1e-8, 2e-2)    # notebook limits of the results_fft_low_frequency figures (y)

    # plain 1-2-5 x ticks with math-mode labels (log-minor ticks would be labeled automatically
    # for this axis span; the minor formatter is suppressed, as in the notebook cell)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels([r"$\mathdefault{0.01}$", r"$\mathdefault{0.02}$", r"$\mathdefault{0.05}$",
                        r"$\mathdefault{0.1}$", r"$\mathdefault{0.2}$", r"$\mathdefault{0.4}$"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    # grid style of the results_fft figures (major solid, minor dashed, along the abscissa;
    # the slidev variant grids are white on the dark background, as in the notebook)
    grid_color = "white" if slidev else "black"
    ax.grid(visible=True, which="major", linestyle="-", alpha=0.45, color=grid_color, axis="x")
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.grid(visible=True, which="minor", linestyle="--", alpha=0.35, color=grid_color, axis="x")

    fig.tight_layout()
    fig.legend(ncol=3, loc="upper center", columnspacing=1.0, handletextpad=0.4)
    fig.subplots_adjust(top=0.80)
    ext.export_figure(save_path, slidev)
    plt.close(fig)


def main() -> None:
    """
    Compute the two raw spectra and plot the comparison (paper PNG + PDF, slidev PNG).

    :return: None
    :rtype: None
    """
    f_cfd, a_cfd = cfd_spectrum(F_P)
    n_match = (len(f_cfd) - 1) * 2
    f_model, a_model = model_spectrum(F_P, AMPLITUDE, n_match=n_match)
    print(f"case: A_p = {AMPLITUDE} deg, f_p = {F_P} Hz (f_p / f_b = {F_P / F_B:.3f}); "
          f"spectra without zero-padding (df = {f_cfd[1] - f_cfd[0]:.3f} Hz), raw amplitudes; "
          f"the model window matched to the URANS record ({n_match} samples)")
    print(f"CFD peaks: f_b bin {a_cfd[np.abs(f_cfd - F_B).argmin()]:.3e}, "
          f"f_p bin {a_cfd[np.abs(f_cfd - F_P).argmin()]:.3e}")
    print(f"model peaks: f_b bin {a_model[np.abs(f_model - F_B).argmin()]:.3e}, "
          f"f_p bin {a_model[np.abs(f_model - F_P).argmin()]:.3e}")
    for tag, f_ax, a in (("CFD  ", f_cfd, a_cfd), ("model", f_model, a_model)):
        df = f_ax[1] - f_ax[0]
        print(f"{tag}: df = {df:.4f} Hz (T = {1.0 / df:.3f} s, n = {len(f_ax)} bins)")
        for lo, hi, label in ((12.5, 16.5, "f_b"), (3.0, 5.0, "f_p"),
                              (9.0, 12.5, "f_b - f_p"), (17.0, 20.5, "f_b + f_p")):
            m = (f_ax >= lo) & (f_ax <= hi)
            k = int(np.argmax(a[m]))
            print(f"   {label:>9s}: peak at {f_ax[m][k]:7.3f} Hz, a = {a[m][k]:.2e}")
    plot_comparison(f_cfd, a_cfd, f_model, a_model, SAVE_PNG, slidev=False)
    plot_comparison(f_cfd, a_cfd, f_model, a_model, SLIDEV_PNG, slidev=True)
    print(f"saved {SAVE_PNG} (+pdf) and the slidev variant")


if __name__ == "__main__":
    main()
