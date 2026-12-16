r"""
    Beta (non-isochronicity) diagnostic from the unpitched URANS record.

    The phase equation of the Stuart-Landau model predicts an instantaneous frequency
    $f_\mathrm{inst} = f_{LC} + (s \beta / 2\pi) (r^2 - \lambda)$: a nonzero beta appears
    as a linear trend of the instantaneous frequency with the squared envelope. The
    documented diagnostic (the docstring of ``fit_unforced``) bins the smoothed
    instantaneous frequency against the squared envelope over the full unpitched record
    including the growth transient -- the settled window alone provides a single amplitude
    and no trend -- and finds no significant dependence within the reliable envelope range
    ($r^2 \gtrsim 0.45 \lambda$); the apparent chirp at small envelopes is phase noise of
    the transient. This plot reproduces that diagnostic from the deployed pipeline.

    Content: the $(r^2/\lambda, f_\mathrm{inst})$ scatter of the full record, the binned
    mean frequency per $r^2/\lambda$ bin, and the reference lines -- the limit cycle at
    $r^2/\lambda = 1$ (where the predicted frequency equals $f_{LC}$ for any beta), the
    reliability threshold at $0.45$, and the limit-cycle frequency $f_{LC} = 14.711$ Hz.
    Within the reliable range the binned means stay flat at $f_{LC}$, which is the
    justification of $\beta = 0$. An illustrative line for $\beta = 1$ -- the smallest
    coupling this record could resolve (~1 Hz over the populated lever arm) -- shows what a
    detectable amplitude-frequency coupling would look like.
"""
import sys
from os import makedirs
from os.path import abspath, dirname, join

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import pandas as pd
from csv import DictReader

from scipy.signal import hilbert

ROOT = join(dirname(abspath(__file__)), "..")
sys.path.insert(0, join(ROOT, "modeling_synchronization"))
import analyze_synchronization_stuart_landau as base

SAVE_DIR = join(ROOT, "run", "plots", "synchronization_analysis_4_stuart_landau_extended")
COEFF_CSV = join(SAVE_DIR, "resonant_balance", "identified_coefficients.csv")
SAVE_PNG = join(SAVE_DIR, "beta_diagnostic.png")
SAVE_PNG_SLIDEV = join(SAVE_DIR, "slidev", "beta_diagnostic.png")

SETTLED_TAU = 300.0    # tau, the adopted unforced-fit window start (r_star, f_LC reference)
RELIABLE_R2 = 0.45     # r^2/lambda, documented reliability threshold of the binned diagnostic
SMOOTH_SAMPLES = 2001  # moving-average window of the instantaneous frequency (~2 ms at DT = 1e-6 s)
SCATTER_STEP = 10      # scatter decimation (the full record holds ~2.8e6 samples)
N_BINS = 30            # bins in r^2/lambda for the binned mean frequency
BETA_ILLUSTRATIVE = 1.0  # smallest coupling the record could resolve (~1 Hz over the populated lever arm)


def compute_diagnostic() -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute the (r^2/lambda, f_inst) pairs of the full unpitched record with the deployed
    pipeline (``load_cl``, Hilbert transform) and the reference values from the settled
    window (the mean envelope and the phase-accumulation frequency).

    :return: the normalized squared envelope r^2/lambda per sample, the smoothed
        instantaneous frequency in Hz per sample, the limit-cycle frequency in Hz and the
        limit-cycle amplitude in [-]
    :rtype: tuple[np.ndarray, np.ndarray, float, float]
    """
    t, cl_fluc = base.load_cl(base.UNPITCHED_DIR, 0.0)
    tau = t * base.U_INF / base.CHORD
    # re-center on the settled window: the full-record mean carries the startup drift, which
    # would otherwise bias the envelope (+1.5 % in r_star) through the DC offset of z
    cl_fluc = cl_fluc - cl_fluc[tau > SETTLED_TAU].mean()
    z = hilbert(cl_fluc)
    r = np.abs(z)
    phi = np.unwrap(np.angle(z))
    f_inst = np.gradient(phi, t) / (2.0 * np.pi)
    f_inst = pd.Series(f_inst).rolling(SMOOTH_SAMPLES, center=True, min_periods=1).mean().to_numpy()
    # reference values from the deployed identification pipeline (the cut settled window),
    # so the normalization matches the identified lambda and f_LC of the paper exactly
    t_ref, cl_ref = base.load_cl(base.UNPITCHED_DIR, SETTLED_TAU)
    z_ref = hilbert(cl_ref)
    phi_ref = np.unwrap(np.angle(z_ref))
    r_star = float(np.abs(z_ref).mean())
    f_lc = float((phi_ref[-1] - phi_ref[0]) / (t_ref[-1] - t_ref[0]) / (2.0 * np.pi))
    return r**2 / r_star**2, f_inst / base.F_B, f_lc / base.F_B, r_star


def read_identified_coefficients() -> dict:
    """
    Read the identified coefficients of the extended Stuart-Landau model from the structured
    output of the identification (single source of the paper's Table values).

    :return: the identified coefficients keyed by their symbol
    :rtype: dict
    """
    coeffs = {}
    with open(COEFF_CSV) as f_stream:
        for row in DictReader(f_stream):
            coeffs[row["symbol"]] = float(row["value"])
    return coeffs


def plot_diagnostic(x: np.ndarray, f: np.ndarray, f_lc: float, slidev: bool) -> None:
    """
    Plot the (r^2/lambda, f_inst) scatter with the binned mean frequency and the reference
    lines, in the paper or slidev style.

    :param x: the normalized squared envelope r^2/lambda per sample
    :type x: np.ndarray
    :param f: the smoothed instantaneous frequency in Hz per sample
    :type f: np.ndarray
    :param f_lc: the limit-cycle frequency in Hz
    :type f_lc: float
    :param slidev: whether to export the dark slidev variant
    :type slidev: bool
    :return: None
    :rtype: None
    """
    base.apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 3.5))

    ax.scatter(x[::SCATTER_STEP], f[::SCATTER_STEP], s=1, alpha=0.05, rasterized=True,
               color="tab:blue")
    x_max = 8.0  # r^2/lambda, the range of the diagnostic (the startup drift reaches ~500 lambda)
    edges = np.linspace(0.0, x_max, N_BINS + 1)
    centers, means = [], []
    for i_bin in range(N_BINS):
        mask = (x >= edges[i_bin]) & (x < edges[i_bin + 1])
        if mask.any():
            centers.append(0.5 * (edges[i_bin] + edges[i_bin + 1]))
            means.append(float(f[mask].mean()))
    ax.plot(centers, means, color="tab:red", marker="o", markersize=3, linewidth=1.2,
            label=r"mean $f_\mathrm{inst}$ per bin")
    ax.axhline(f_lc, color="tab:green", linestyle="--", linewidth=1.0,
               label=r"$f_{LC}/f_b$")
    ax.axvline(1.0, color="tab:orange", linestyle="--", linewidth=1.0,
               label=r"limit cycle $r^2 = \lambda$")
    ax.axvline(RELIABLE_R2, color="tab:gray", linestyle=":", linewidth=1.2,
               label=r"reliability threshold")
    coeffs = read_identified_coefficients()
    slope = coeffs["s"] * BETA_ILLUSTRATIVE * coeffs["lambda"] / (2.0 * np.pi) / base.F_B
    x_line = np.array([0.0, 8.0])
    ax.plot(x_line, f_lc + slope * (x_line - 1.0), color="tab:purple", linestyle="-.",
            linewidth=1.2, label=r"$\beta = 1$ (illustrative)")

    ax.set_xlabel(r"$r^2/\lambda$ $[\mathrm{-}]$")
    ax.set_ylabel(r"$f_\mathrm{inst}/f_b$ $[\mathrm{-}]$")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(f_lc - 25.0 / base.F_B, f_lc + 25.0 / base.F_B)
    handles, labels = ax.get_legend_handles_labels()
    # proxy for the scatter: the alpha = 0.05 handle itself is invisible in the legend
    proxy = Line2D([0], [0], marker="o", linestyle="none", markersize=4,
                   markerfacecolor="tab:blue", markeredgecolor="none", label=r"$A(t_i)$")
    fig.legend(handles=[proxy] + handles, loc="upper center", framealpha=1.0, ncol=3)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.80, bottom=0.13)
    if slidev:
        # opaque #131313 background (the slidev theme color): the transparent export of
        # base.export_figure renders its white text invisible on any white viewer
        makedirs(dirname(SAVE_PNG_SLIDEV), exist_ok=True)
        ax.set_facecolor("#131313")
        fig.set_facecolor("#131313")
        plt.savefig(SAVE_PNG_SLIDEV, facecolor="#131313", edgecolor="none")
        plt.savefig(SAVE_PNG_SLIDEV.replace(".png", ".pdf"), facecolor="#131313", edgecolor="none")
    else:
        base.export_figure(SAVE_PNG, slidev)
    plt.close(fig)


def main() -> None:
    """
    Compute the diagnostic from the unpitched record and export the paper and slidev
    variants.

    :return: None
    :rtype: None
    """
    x, f, f_lc, r_star = compute_diagnostic()
    reliable = x >= RELIABLE_R2
    print("n samples: %d, r_star = %.6f, f_LC/f_b = %.4f" % (x.size, r_star, f_lc))
    print("f_inst percentiles (all):", np.percentile(f, [0.1, 1, 25, 50, 75, 99, 99.9]))
    print("f_inst percentiles (reliable range):",
          np.percentile(f[reliable], [1, 25, 50, 75, 99]))
    print("f_inst percentiles (small envelopes):",
          np.percentile(f[~reliable], [1, 25, 50, 75, 99]))
    print("r^2/lambda range: %.3f to %.3f" % (x.min(), x.max()))
    for slidev in (False, True):
        plot_diagnostic(x, f, f_lc, slidev)
    print("written:", SAVE_PNG, "(+ .pdf, + slidev/)")


if __name__ == "__main__":
    main()
