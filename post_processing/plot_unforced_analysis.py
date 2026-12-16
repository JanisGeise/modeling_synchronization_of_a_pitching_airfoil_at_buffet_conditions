"""The rung-1 analysis figures: the unforced Stuart-Landau model against the unpitched
URANS record. Three figures into
``run/plots/synchronization_analysis_1_unforced/``:

``unforcedSpectrum``
    The record's spectrum against the model's prediction. The model's oscillation is an
    exact sinusoid, so its spectrum is a single line at :math:`f_{LC}`; the harmonics of
    :math:`f_b` and the broadband floor are the flow's multi-mode content that a
    one-mode model does not represent.

``unforcedRelaxation``
    The radial self-regulation. The model's amplitude returns to
    :math:`r_0 = \\sqrt{\\sigma_r/l_r}` from any disturbance - the exact solutions of the
    radial equation :math:`\\dot r = (\\sigma_r - l_r r^2) r` for disturbances from below
    and above the limit cycle. This is the mechanism that makes the oscillation
    self-sustained.

``unforcedEnvelope``
    The record's Hilbert envelope and instantaneous frequency against :math:`r_0` and
    :math:`f_{LC}` - the identification's own observables, showing the amplitude and
    frequency constancy and the isochrony on which the unforced fit is built.
"""
import sys
from csv import DictReader
from os import makedirs
from os.path import join, dirname, abspath

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau as sl

COEFF_CSV = join(sl.SAVE_DIR, "identified_coefficients.csv")
OUT_DIR = join(dirname(sl.SAVE_DIR), "synchronization_analysis_1_unforced")
LINE_WIDTH = 1.4


def load_coefficients() -> dict:
    return {row["symbol"]: float(row["value"])
            for row in DictReader(open(COEFF_CSV))}


def fig_spectrum(t, cl_fluc, coef) -> None:
    """The record's spectrum against the model's single-line prediction, on the settled
    window (the amplitude constant, the lines sharp - the full record's amplitude growth
    broadens the lines and buries the harmonics)."""
    settled = (t * sl.U_INF / sl.CHORD) >= 150.0
    f_ax, a = sl.compute_fft(cl_fluc[settled], sl.DT, zero_padding=1)
    sr = f_ax * sl.CHORD / sl.U_INF
    sr_lc = coef["omega"] / (2.0 * np.pi) * sl.CHORD / sl.U_INF

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.loglog(sr[1:], a[1:], color="0.6", lw=1.0, label="URANS")
    ax.axvline(sr_lc, color="C0", lw=1.4, label="Stuart-Landau")
    for n in (2, 3):
        ax.axvline(n * sr_lc, color="C3", lw=0.8, ls=":", zorder=1)
    ax.text(2 * sr_lc, a[1:].max() * 0.4, r"$2 f_b$", fontsize=8, color="C3",
            ha="left", rotation=90)
    ax.text(3 * sr_lc, a[1:].max() * 0.4, r"$3 f_b$", fontsize=8, color="C3",
            ha="left", rotation=90)
    ax.set_xlim(0.005, 0.85)
    ax.set_ylim(1e-9, 1e-1)
    ax.set_xlabel(r"$Sr \quad [-]$")
    ax.set_ylabel(r"PSD")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels([r"$\mathdefault{0.01}$", r"$\mathdefault{0.02}$",
                        r"$\mathdefault{0.05}$", r"$\mathdefault{0.1}$",
                        r"$\mathdefault{0.2}$", r"$\mathdefault{0.5}$"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, framealpha=0.8, fontsize=8)
    fig.tight_layout()
    fig.subplots_adjust(top=0.91)
    fig.savefig(join(OUT_DIR, "unforcedSpectrum.pdf"), bbox_inches="tight")
    fig.savefig(join(OUT_DIR, "unforcedSpectrum.png"), bbox_inches="tight",
                facecolor="white", dpi=300)
    plt.close(fig)


def fig_relaxation(coef) -> None:
    """The radial self-regulation: the exact return to r_0 from disturbances."""
    lam, s = coef["lambda"], coef["s"]
    r_star = np.sqrt(lam)
    rate = 2.0 * s * lam
    tau_span = np.linspace(0.0, 6.0, 400)
    fig, ax = plt.subplots(figsize=(6, 3))
    for factor, color in ((0.5, "C1"), (0.7, "C2"), (1.4, "C3"), (2.0, "C4")):
        r0 = factor * r_star
        r_sq = lam / (1.0 + (lam / r0**2 - 1.0) * np.exp(-rate * tau_span))
        ax.plot(tau_span, np.sqrt(r_sq), lw=1.4, color=color,
                label=rf"$r(0) = {factor:.1f}\, r_0$")
    ax.axhline(r_star, color="k", lw=0.8, ls=":")
    ax.text(5.9, r_star * 1.05, r"$r_0$", fontsize=8, ha="right")
    ax.set_xlabel(r"time in units of $1/(2 \sigma_r) \quad [-]$")
    ax.set_ylabel(r"amplitude $r \quad [-]$")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, framealpha=0.8, fontsize=8)
    fig.tight_layout()
    fig.subplots_adjust(top=0.88)
    fig.savefig(join(OUT_DIR, "unforcedRelaxation.pdf"), bbox_inches="tight")
    fig.savefig(join(OUT_DIR, "unforcedRelaxation.png"), bbox_inches="tight",
                facecolor="white", dpi=300)
    plt.close(fig)


def fig_envelope(t, cl_fluc, coef) -> None:
    """The record's envelope and instantaneous frequency against r_0 and f_LC, on the
    tau = 150 window (the same 32-cycle record as the spectrum). The Hilbert transform's
    edge artifacts are excluded from the display by trimming two buffet periods at each
    end of the window."""
    lam, omega = coef["lambda"], coef["omega"]
    r_star = np.sqrt(lam)
    f_lc = omega / (2.0 * np.pi)
    tau = t * sl.U_INF / sl.CHORD
    window = tau >= 150.0
    tau_w = tau[window]
    analytic = hilbert(cl_fluc[window])
    env = np.abs(analytic)
    inst_f = np.gradient(np.unwrap(np.angle(analytic)), t[window]) / (2.0 * np.pi) / sl.F_B
    # smooth the instantaneous frequency (the phase noise of the near-zero envelopes)
    kernel = np.ones(2001) / 2001.0
    inst_f_s = np.convolve(inst_f, kernel, mode="same")
    # the Hilbert transform's edge artifacts: two buffet periods trimmed at each end
    tau_b = sl.U_INF / (sl.F_B * sl.CHORD)
    interior = ((tau_w > tau_w[0] + 2.0 * tau_b)
                & (tau_w < tau_w[-1] - 2.0 * tau_b))

    fig, axes = plt.subplots(2, 1, figsize=(6, 3.6), sharex=True)
    axes[0].plot(tau_w[interior] - tau_w[0], env[interior], color="0.6", lw=0.8)
    axes[0].axhline(r_star, color="C0", lw=1.2)
    axes[0].set_ylabel(r"envelope $[-]$")
    axes[0].text(0.98, 0.90, r"$r_0$", transform=axes[0].transAxes, fontsize=8,
                 color="C0", ha="right")
    axes[1].plot(tau_w[interior] - tau_w[0], inst_f_s[interior], color="0.6", lw=0.8)
    axes[1].axhline(f_lc / sl.F_B, color="C0", lw=1.2)
    axes[1].set_ylabel(r"$f/f_b \quad [-]$")
    axes[1].set_xlabel(r"$(\tau - \tau_\mathrm{start}) \quad [-]$")
    axes[1].text(0.98, 0.90, r"$f_{LC}/f_b$", transform=axes[1].transAxes, fontsize=8,
                 color="C0", ha="right")
    fig.tight_layout()
    fig.savefig(join(OUT_DIR, "unforcedEnvelope.pdf"), bbox_inches="tight")
    fig.savefig(join(OUT_DIR, "unforcedEnvelope.png"), bbox_inches="tight",
                facecolor="white", dpi=300)
    plt.close(fig)


def main() -> None:
    makedirs(OUT_DIR, exist_ok=True)
    coef = load_coefficients()
    # the interpolated record from the simulation start: the uniform grid the spectrum
    # and the Hilbert analysis require, the transient included
    t, cl_fluc = sl.load_cl(sl.UNPITCHED_DIR, 0.0)
    fig_spectrum(t, cl_fluc, coef)
    fig_relaxation(coef)
    fig_envelope(t, cl_fluc, coef)
    print("saved unforcedSpectrum, unforcedRelaxation, unforcedEnvelope "
          f"to {OUT_DIR}")


if __name__ == "__main__":
    main()
