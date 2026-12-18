r"""
    Shared figure style, export and Arnold-tongue drawing helpers of the plotting scripts: the
    paper/slidev style switch, the two-format export and the markers-only Arnold tongue
    renderer (the analytic-overlay map lives in ``plot_arnold_tongue.py``). The constants come
    from the shared ``constants.py``.
"""
import sys

import numpy as np
import matplotlib.pyplot as plt

from os.path import abspath, dirname

# the shared constants live at the repository root; make it importable for every consumer
# that imports this module directly
ROOT = dirname(dirname(abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from constants import ALPHA0_DEG, F_B


def apply_style(slidev: bool) -> None:
    """
    Apply the shared figure style of the paper and slidev exports: LaTeX fonts with TrueType
    embedding at 360 dpi and the light (paper) or dark (slidev) color scheme. The slidev variant
    is exported with a transparent background by ``export_figure``.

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
    plt.rcParams.update({"text.usetex": True, "figure.dpi": 360, "pdf.fonttype": 42})


def export_figure(save_path: str, slidev: bool) -> None:
    """
    Export the current figure with the export format and background handling of the two variants:
    the paper variant is written as PNG and vector PDF with its white background, while the slidev
    variant is written as PNG only, with a fully transparent background (the presentation theme
    shows through; the figure and axes patches are cleared, all other artists keep their colors).

    :param save_path: path of the PNG export (the PDF path of the paper variant is derived by
        replacing the suffix)
    :type save_path: str
    :param slidev: whether to export the slidev variant (PNG only, transparent background)
    :type slidev: bool
    :return: None
    :rtype: None
    """
    if slidev:
        plt.savefig(save_path, transparent=True)
    else:
        plt.savefig(save_path, facecolor="white")
        # dpi=300 for the PDF: the rasterized pcolormesh of the waterfall figures is embedded at
        # the controlled deployment resolution, while text, axes and overlay lines stay vector
        plt.savefig(save_path.replace(".png", ".pdf"), facecolor="white", dpi=300)


def tongue_slopes(f1_1: float, f1_2: float, f2_1: float, lam: float,
                  beta: float) -> dict:
    r"""
    Compute the analytic tongue slopes in [Hz/deg] from the fitted drive coefficients
    (the Herrmann et al. (2020) width relations with the real-sine Fourier component and the
    unforced limit-cycle radius :math:`r_* = \sqrt{\lambda}`).

    :param f1_1: direct-drive first-harmonic coefficient (1:1 tongue) in [1/(s deg)]
    :type f1_1: float
    :param f1_2: direct-drive second-harmonic coefficient (2:1 tongue) in [1/(s deg)]
    :type f1_2: float
    :param f2_1: conjugate/parametric coupling coefficient (1:2 tongue) in [1/(s deg)]
    :type f2_1: float
    :param lam: identified unforced squared limit-cycle radius :math:`\lambda`
    :type lam: float
    :param beta: identified non-isochronicity ratio
    :type beta: float
    :return: the tongue slopes in [Hz/deg] with the keys ``1:1``, ``2:1`` and ``1:2``
    :rtype: dict
    """
    r_star = np.sqrt(lam)
    scale = np.sqrt(1.0 + beta ** 2)
    return {"1:1": f1_1 * scale / (4.0 * np.pi * r_star),
            "2:1": f1_2 * scale / (8.0 * np.pi * r_star),
            "1:2": f2_1 * scale / (2.0 * np.pi)}


def draw_arnold_tongue(ax: plt.Axes, f_p_cases: list[np.ndarray], sync_cases: list[np.ndarray],
                       amplitudes: list[float], label: bool, markersize: float,
                       ylim: float = 0.3, zorder: float = 1.0) -> None:
    r"""
    Draw the Arnold tongue diagram of one data source on one axes: the synchronization
    classification of every (amplitude, frequency) case scattered over the amplitude-frequency
    plane (:math:`f_p/f_b` vs :math:`A_p/\alpha_0`, cropped to :math:`A_p/\alpha_0 \leq 0.3` as in
    the deployed map of ``urans_locking_classification``) with the deployed marker convention: blue
    circles for synchronized cases (frequency locking, Herrmann criterion) and red crosses for
    unsynchronized ones.

    :param ax: axes to draw on
    :type ax: plt.Axes
    :param f_p_cases: pitching frequencies of the cases of every amplitude in [Hz]
    :type f_p_cases: list[np.ndarray]
    :param sync_cases: locking flag of the cases of every amplitude
    :type sync_cases: list[np.ndarray]
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param label: attach the legend labels to the markers of the first amplitude (avoids duplicate
                  entries in multi-panel figures)
    :type label: bool
    :param markersize: marker size in points$^2$ (the dense model sweep needs smaller markers than
                       the 27 CFD cases per amplitude)
    :type markersize: float
    :param ylim: upper limit of the amplitude ratio axis
    :type ylim: float
    :param zorder: z-order of the scatter markers
    :type zorder: float
    :return: None
    :rtype: None
    """
    for j, (f_p, sync) in enumerate(zip(f_p_cases, sync_cases)):
        f_p = np.asarray(f_p, dtype=float)
        sync = np.asarray(sync, dtype=bool)
        y = amplitudes[j] / ALPHA0_DEG
        lbl = label and j == 0
        ax.scatter(f_p[sync] / F_B, np.full(int(sync.sum()), y), marker="o", color="C0", s=markersize,
                   label=r"$\mathrm{synchronization}$" if lbl else None, zorder=zorder)
        ax.scatter(f_p[~sync] / F_B, np.full(int((~sync).sum()), y), marker="x", color="red", s=markersize,
                   label=r"$\mathrm{no~synchronization}$" if lbl else None, zorder=zorder)
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_xlim(0.2, 2)
    ax.set_ylim(0, ylim)


def plot_arnold_tongue(f_p_cases: list[np.ndarray], sync_cases: list[np.ndarray],
                       amplitudes: list[float], save_path: str, markersize: float = 10.0,
                       slidev: bool = False, ylim: float = 0.3,
                       slopes: dict | None = None, xlim: tuple | None = None) -> None:
    """
    Plot the markers-only Arnold tongue diagram of one data source (the sensitivity and study
    overview maps; the analytic-overlay catalogue map is rendered by ``plot_arnold_tongue.py``)
    with the layout of ``analyze_synchronization.ipynb``. The paper variant is exported as PNG
    and vector PDF with a light styling, the slidev variant as PNG with a dark styling and a
    transparent background (the presentation theme shows through).

    :param f_p_cases: pitching frequencies of the cases of every amplitude in [Hz]
    :type f_p_cases: list[np.ndarray]
    :param sync_cases: locking flag of the cases of every amplitude
    :type sync_cases: list[np.ndarray]
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param save_path: path to save the figure to
    :type save_path: str
    :param markersize: marker size in points$^2$
    :type markersize: float
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :param ylim: upper limit of the amplitude ratio axis
    :type ylim: float
    :param slopes: the tongue slopes for the analytic wedges beneath the markers, or None
    :type slopes: dict | None
    :param xlim: explicit frequency-ratio limits, or None for the default (0.2, 2)
    :type xlim: tuple | None
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 1.9))
    if slopes is not None:
        # the analytic lock-in wedges beneath the markers (the style of the CFD overlay figure:
        # shaded wedges plus thin flank lines, built from the identified tongue slopes)
        a_deg = np.linspace(0.0, ylim * ALPHA0_DEG, 60)
        tongues = [("1:1", F_B, slopes["1:1"], "tab:blue"),
                   ("2:1", F_B / 2.0, slopes["2:1"], "tab:orange"),
                   ("1:2", 2.0 * F_B, slopes["1:2"], "tab:green")]
        for name, center, k, color in tongues:
            ax.fill_betweenx(a_deg / ALPHA0_DEG, (center - k * a_deg) / F_B,
                             (center + k * a_deg) / F_B,
                             color=color, alpha=0.30, linewidth=0, zorder=1)
            for sign in (-1.0, 1.0):
                ax.plot((center + sign * k * a_deg) / F_B, a_deg / ALPHA0_DEG, color=color,
                        linewidth=0.8, alpha=0.6, zorder=2)
    draw_arnold_tongue(ax, f_p_cases, sync_cases, amplitudes, label=True, markersize=markersize,
                       ylim=ylim)
    if xlim is not None:
        ax.set_xlim(*xlim)
    fig.tight_layout()
    legend = fig.legend(loc="upper center", ncols=2)

    # dynamic legend-bbox top margin and the bottom margin of the deployed Arnold map
    # (urans_locking_classification): keeps the legend clear of the axes and the x-label unclipped
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.04)
    fig.subplots_adjust(top=top, bottom=0.30)
    export_figure(save_path, slidev)
    plt.close(fig)


def plot_arnold_tongue_comparison(cfd_f_p_cases: list[np.ndarray],
                                  cfd_sync_cases: list[np.ndarray],
                                  model_f_p_cases: list[np.ndarray],
                                  model_sync_cases: list[np.ndarray],
                                  amplitudes: list[float], save_path: str,
                                  slidev: bool = False) -> None:
    """
    Plot the Arnold tongue diagrams of the CFD cases and the model sweep in two stacked
    panels with shared x- and y-axes and a single supylabel (per-panel labels suppressed; no
    panel titles). The paper variant is exported as PNG and vector PDF with a light styling,
    the slidev variant as PNG with a dark styling and a transparent background.

    :param cfd_f_p_cases: pitching frequencies of the CFD cases of every amplitude in [Hz]
    :type cfd_f_p_cases: list[np.ndarray]
    :param cfd_sync_cases: locking flag of the CFD cases of every amplitude
    :type cfd_sync_cases: list[np.ndarray]
    :param model_f_p_cases: pitching frequencies of the model cases of every amplitude in [Hz]
    :type model_f_p_cases: list[np.ndarray]
    :param model_sync_cases: locking flag of the model cases of every amplitude
    :type model_sync_cases: list[np.ndarray]
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param save_path: path to save the figure to
    :type save_path: str
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, axes = plt.subplots(2, 1, figsize=(6, 3.8), sharex=True, sharey=True)
    draw_arnold_tongue(axes[0], cfd_f_p_cases, cfd_sync_cases, amplitudes, label=True,
                       markersize=36.0)
    draw_arnold_tongue(axes[1], model_f_p_cases, model_sync_cases, amplitudes, label=False,
                       markersize=10.0)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[1].set_ylabel("")
    fig.supylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    fig.tight_layout()
    legend = fig.legend(loc="upper center", ncols=2)

    # dynamic legend-bbox top margin (no panel titles) and the bottom margin for the x-label
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.04)
    fig.subplots_adjust(top=top, bottom=0.18, left=0.14)
    export_figure(save_path, slidev)
    plt.close(fig)
