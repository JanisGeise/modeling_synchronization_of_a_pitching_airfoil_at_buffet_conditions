"""
Herrmann-style frequency-locking synchronization analysis for the pitching
OAT15A sweep (2D URANS, SALSA, pitching via mesh motion), using the
Hilbert-transform / mean-instantaneous-frequency criterion.

This is the alternative to the spectral-peak / forced-family criterion in
``../spectral_peak_criterion/herrmann_synchronization.py``.

Criterion difference (note for later comparison):
- spectral_peak_criterion (current/deployed): compute FFT, locate significant
  peaks in the oscillator band, group peaks into the forced family
  (n*f_p/2) vs independent oscillator lines, classify by dominant residual/
  family peak, verify by parabolic-peak frequency drift.
- this script (Herrmann method): apply a Butterworth low-pass filter, compute
  the Hilbert transform to obtain the analytic signal, compute the mean
  response frequency from the instantaneous phase derivative (phase
  averaging), then check if the mean frequency is near k*f_p. The delta
  criterion is analogous to the drift check (|omega - k*f_p| < delta, with
  delta = drift_limit / T by default).

Reference:
    Herrmann, Oswald, Semaan & Brunton (2020), "Modeling synchronization in
    forced turbulent oscillator flows", Communications Physics 3:195,
    doi 10.1038/s42005-020-00466-3

Outputs (written next to this script): CSV table of all cases and three
figures (mean-frequency response, Arnold-tongue map, mean-amplitude
response). The CSV schema matches the spectral-peak criterion so the Stuart-
Landau fitting pipeline can consume it.

Run from the project root:
    pitching_venv/bin/python modeling_synchronization/herrmann_synchronization_hilbert.py
"""

from os.path import abspath, dirname, join
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.signal import decimate, detrend

# make the local model helpers importable
MODEL_DIR = dirname(abspath(__file__))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from utils import classify_locking_hilbert

# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

ROOT = abspath(join(MODEL_DIR, ".."))
CACHE = join(
    ROOT, "run", "data",
    "all_cl_and_ffts_scaled_zero_padding.pt",
)
OUT_DIR = join(ROOT, "run", "plots", "urans_locking_classification", "hilbert_phase_criterion")

# base quantities (established values, see preprint ai_worklog.md sections 2/10)
U_INF = 242.16629        # m/s (chord c = 1 m)
F_B = 14.67493           # Hz, natural buffet frequency of the static base case
ALPHA0 = 3.5             # deg

# analysis window: already applied in the cache (tau = 150 -> 678 CTU)
DECIMATION = 200         # 1e6 Hz -> 5 kHz
BAND = (0.5, 1.8)        # oscillator band of interest, fractions of f_b (sanity bound)
CUTOFF_FACTOR = 1.3      # Herrmann: low-pass cutoff at 1.3 * omega0
FILT_ORDER = 5           # Herrmann: 5th-order Butterworth
DRIFT_LIMIT = 0.5        # cycles of allowed phase drift over the window -> delta = DRIFT_LIMIT/T

plt.style.use("default")
plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42})


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    print(f"loading cache: {CACHE}")
    amplitudes = torch.load(CACHE, map_location="cpu", weights_only=False)
    rows = []

    for amp in sorted(amplitudes.keys(), key=float):
        data = amplitudes[amp]
        f_pitch_all = data["f_p"].numpy()
        order = np.argsort(f_pitch_all)
        for key in ("cl_inter", "t_inter", "f_cl", "a_cl"):
            data[key] = data[key][order]
        f_pitch_all = f_pitch_all[order]

        print(f"\namplitude A{amp} deg (A_p/alpha_0 = {float(amp)/ALPHA0:.2f}):")
        print("f_p/f_b  branch   omega/f_b  drift     r_line   locked   flags")

        for sim, f_pitch in enumerate(f_pitch_all):
            t = data["t_inter"][sim].numpy().astype(np.float64)
            cl = data["cl_inter"][sim].numpy().astype(np.float64)
            t_window = t[-1] - t[0]

            x = detrend(cl, type="linear")
            x_dec = decimate(x, DECIMATION, ftype="fir", zero_phase=True)
            fs = 1.0 / np.mean(np.diff(t[::DECIMATION]))

            res = classify_locking_hilbert(x_dec, fs=fs, t_window=t_window, f_pitch=float(f_pitch),
                                           f_b=F_B, band=BAND, cutoff_factor=CUTOFF_FACTOR,
                                           filt_order=FILT_ORDER, drift_limit=DRIFT_LIMIT)

            branch = res["branch"]
            locked = bool(res["locked"])
            omega_osc = res["omega_osc"]
            r_line = res["r_line"]
            drift = res["drift_cycles"]
            degenerate = bool(res["near_degenerate"])

            # keep schema-compatible fields used by existing plotting/consumers
            rows.append(dict(
                amp_deg=float(amp), A_p_over_alpha0=float(amp) / ALPHA0,
                f_p_Hz=float(f_pitch), f_p_over_f_b=float(f_pitch) / F_B,
                branch=branch, locked=locked, omega_osc_Hz=omega_osc,
                omega_osc_over_f_b=omega_osc / F_B if np.isfinite(omega_osc) else np.nan,
                drift_cycles=drift, r_line=r_line, t_window=t_window,
                n_peaks_band=np.nan, n_residual=np.nan,
                f_dom_Hz=np.nan, f_dom_over_f_b=np.nan,
                near_degenerate=degenerate,
                omega_v1_Hz=np.nan, best_k_v1=np.nan, locked_v1=np.nan,
            ))
            flags = []
            if degenerate:
                flags.append("degenerate")
            print(f"{f_pitch/F_B:7.3f}  {branch:>8s}  {omega_osc/F_B:9.3f}  "
                  f"{drift if np.isfinite(drift) else np.nan:+7.2f}  {r_line:8.4f}  "
                  f"{'YES' if locked else 'no':>6}   {', '.join(flags) if flags else '-'}")

    write_csv(rows)
    plot_mean_frequency(rows)
    plot_arnold_map(rows)
    plot_mean_amplitude(rows)
    print(f"\ndone: {len(rows)} cases, outputs in {OUT_DIR}")


def write_csv(rows):
    import csv
    path = join(OUT_DIR, "herrmann_locking_table.csv")
    fields = ["amp_deg", "A_p_over_alpha0", "f_p_Hz", "f_p_over_f_b", "branch",
              "locked", "omega_osc_Hz", "omega_osc_over_f_b", "drift_cycles",
              "r_line", "t_window", "n_peaks_band", "n_residual", "f_dom_Hz",
              "f_dom_over_f_b", "near_degenerate", "omega_v1_Hz", "best_k_v1",
              "locked_v1"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                             for k in fields})
    print(f"csv written: {path}")


def _k_reference_lines(ax, x):
    for k in (0.5, 1.0, 2.0, 3.0):
        ax.plot(x, k * x, color="tab:red", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, zorder=1)


def _dynamic_top(fig, legend, gap=0.04):
    """Dynamic legend-bbox top margin (preprint gotcha 8) - keeps the legend
    clear of the axes."""
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - gap)
    fig.subplots_adjust(top=top)


def plot_mean_frequency(rows):
    amps = sorted({r["amp_deg"] for r in rows})
    fig, axes = plt.subplots(1, len(amps), figsize=(13, 3.4), sharey=True, sharex=True,
                             gridspec_kw={"left": 0.07, "right": 0.995, "bottom": 0.16,
                                          "top": 0.80, "wspace": 0.26})
    x_ref = np.linspace(0.2, 2.0, 50)
    for ax, amp in zip(axes, amps):
        sub = [r for r in rows if r["amp_deg"] == amp]
        _k_reference_lines(ax, x_ref)
        for r in sub:
            if r["locked"]:
                ax.plot(r["f_p_over_f_b"], r["omega_osc_over_f_b"], marker="o",
                        color="C0", markersize=5, linestyle="none", zorder=3)
            elif np.isfinite(r["omega_osc_over_f_b"]):
                ax.plot(r["f_p_over_f_b"], r["omega_osc_over_f_b"], marker="x",
                        color="red", markersize=4, linestyle="none", zorder=2)
        ax.set_title(rf"$A_p/\alpha_0={amp/ALPHA0:.2f}$", fontsize=9)
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, 2.2)
    axes[0].set_ylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    handles = [Line2D([], [], marker="o", color="C0", linestyle="none", label=r"$\mathrm{synchronization}$"),
               Line2D([], [], marker="x", color="red", linestyle="none", label=r"$\mathrm{no~synchronization}$")]
    legend = fig.legend(handles=handles, loc="upper center", ncols=2, fontsize=9,
                        bbox_to_anchor=(0.5, 0.955))
    _dynamic_top(fig, legend, gap=0.10)
    for ext in ("png", "pdf"):
        fig.savefig(join(OUT_DIR, f"herrmann_mean_frequency_response.{ext}"), dpi=300)
    plt.close(fig)


def plot_arnold_map(rows):
    """Arnold map in the exact style of the deployed preprint Arnold figure
    (notebook cell 8 + the approved 2026-11-17 re-render patches, worklog
    sections 5/9): 6x1.9 in, ylim (0, 0.3), scatter markers C0 circles / red
    crosses, upright legend labels top center ncol=2 via the dynamic
    legend-bbox top with gap 0.04, bottom=0.26, transparent background."""
    fig, ax = plt.subplots(figsize=(6, 1.9))
    for amp in sorted({r["amp_deg"] for r in rows}):
        sub = [r for r in rows if r["amp_deg"] == amp]
        sync = [r for r in sub if r["locked"]]
        no_sync = [r for r in sub if not r["locked"]]
        first = amp == min({r["amp_deg"] for r in rows})
        if first:
            ax.scatter([r["f_p_over_f_b"] for r in sync], [r["A_p_over_alpha0"] for r in sync],
                       marker="o", color="C0", label=r"$\mathrm{synchronization}$")
            ax.scatter([r["f_p_over_f_b"] for r in no_sync], [r["A_p_over_alpha0"] for r in no_sync],
                       marker="x", color="red", label=r"$\mathrm{no~synchronization}$")
        else:
            ax.scatter([r["f_p_over_f_b"] for r in sync], [r["A_p_over_alpha0"] for r in sync],
                       marker="o", color="C0")
            ax.scatter([r["f_p_over_f_b"] for r in no_sync], [r["A_p_over_alpha0"] for r in no_sync],
                       marker="x", color="red")
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_xlim(0.2, 2)
    ax.set_ylim(0, 0.3)
    fig.tight_layout()
    legend = fig.legend(loc="upper center", ncols=2)
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.04)
    fig.subplots_adjust(top=top, bottom=0.26)
    for ext in ("png", "pdf"):
        fig.savefig(join(OUT_DIR, f"herrmann_arnold_tongues.{ext}"), dpi=300, transparent=True)
    plt.close(fig)


def plot_mean_amplitude(rows):
    amps = sorted({r["amp_deg"] for r in rows})
    r_vals = [r["r_line"] for r in rows if np.isfinite(r["r_line"])]
    r_max = max(r_vals) if r_vals else 1.0
    y_top = float(f"{np.ceil(r_max * 50) / 50:.2f}")
    fig, axes = plt.subplots(1, len(amps), figsize=(13, 3.4), sharey=True, sharex=True,
                             gridspec_kw={"left": 0.07, "right": 0.995, "bottom": 0.16,
                                          "top": 0.88, "wspace": 0.26})
    for ax, amp in zip(axes, amps):
        sub = sorted((r for r in rows if r["amp_deg"] == amp), key=lambda r: r["f_p_over_f_b"])
        ax.plot([r["f_p_over_f_b"] for r in sub], [r["r_line"] for r in sub],
                marker="o", color="C0", markersize=4, linewidth=1)
        ax.set_title(rf"$A_p/\alpha_0={amp/ALPHA0:.2f}$", fontsize=9)
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, y_top)
    axes[0].set_ylabel(r"$r_{c_L} \quad [-]$")
    for ext in ("png", "pdf"):
        fig.savefig(join(OUT_DIR, f"herrmann_mean_amplitude_response.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
