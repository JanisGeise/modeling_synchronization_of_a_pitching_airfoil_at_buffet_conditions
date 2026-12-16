"""
Herrmann-style frequency-locking synchronization analysis for the pitching
OAT15A sweep (2D URANS, SALSA, pitching via mesh motion).

Implements the synchronization criterion of

    Herrmann, Oswald, Semaan & Brunton (2020), "Modeling synchronization in
    forced turbulent oscillator flows", Communications Physics 3:195,
    doi 10.1038/s42005-020-00466-3

adapted to the lift-coefficient time series of the amplitude x frequency
sweep (5 amplitudes x 27 pitching frequencies = 135 cases). The oscillator
is the self-sustained buffet oscillation (natural frequency f_b), the
forcing is the prescribed harmonic pitching at f_p.

Method (per case):

  1.  linear detrend of c_L(t) (analysis window tau in [150, 678] CTU, i.e.
      ~32 f_b cycles, already applied in the source cache),
  2.  decimation from dt = 1e-6 s to dt = 2e-4 s (5 kHz),
  3.  Hann-windowed amplitude spectrum of the window (4x zero-padded, like
      the catalogue FFTs) used to LOCATE the spectral lines in the band
      B = [0.5, 1.8] f_b,
  4.  OSCILLATOR ISOLATION: peaks within 2/T of n f_p / 2 (n = 1..8) are
      attributed to the forced family (direct forced response and its
      harmonics, plus subharmonic response lines). Any significant peak
      outside that family is an independent oscillator line -> the case is
      NOT synchronized (quasiperiodic response with a component at f_b or
      at a sideband f_b +/- m f_p). This step removes the two artifacts of
      the naive band-averaged criterion: (i) the analytic-signal mean phase
      rate of TWO comparable lines (f_p and f_b) equals their
      amplitude-weighted MEAN, which mimics locking to k f_p whenever
      k f_p ~ (f_p + f_b)/2 (e.g. the triadic coincidence 3 f_p ~ f_b), and
      (ii) a dominant direct forced line at f_p trivially pins the phase
      rate to f_p,
  5.  if the band content is exclusively the forced family, the response is
      periodic at (a multiple of) f_p -> synchronized, with the type set by
      the DOMINANT band peak:
          dominant ~ f_p    -> 1:1  (oscillator line captured or quenched)
          dominant ~ 2 f_p  -> 2:1  (superharmonic entrainment)
          dominant ~ f_p/2  -> 1:2  (subharmonic entrainment)
          otherwise         -> not synchronized
      (2:1 and 1:2 cannot be explained by forced-response harmonics alone,
      because harmonics of the forced line decay with n while an entrained
      oscillator line dominates the band),
  6.  quantitative verification, following Herrmann et al.: the mean
      frequency of the identified line is obtained by parabolic
      interpolation of the padded spectral peak (sub-bin precision
      ~0.02-0.05 Hz), and the drift test
          |(omega - k f_p) T| < 0.5   (half a cycle of phase drift over the
          window),  i.e.  |omega - k f_p| < 1/(2T) ~ 0.23 Hz ~ 0.016 f_b.
      For a single isolated line this phase-drift test is equivalent to the
      frequency test above, so no narrow-band filtering is applied. (A
      narrow-band Hilbert estimate was tried first and discarded: a
      band-pass with a ~1/T half-width has a settling time of order
      1/bandwidth ~ 1 s, which corrupts the phase of a ~2.2 s record; the
      wide 1.3 f_b low-pass of Herrmann is robust but conflates the forced
      and oscillator lines, see step 4.)
  7.  the mean amplitude of the identified line (from the same spectrum) is
      reported as the resonance-curve diagnostic (Herrmann Fig. 5a,b
      equivalent),
  8.  degeneracy flag: a locked case whose k f_p coincides with f_b within
      the spectral resolution 1/T cannot be distinguished from a
      quasiperiodic oscillator that happens to run at k f_p.

The classification "synchronized 1:1" includes the case of a suppressed
(quenched) buffet peak with a dominant forced response, consistent with the
previous criterion (a_b / a_p < 0.1 counted as synchronized).

Outputs (written next to this script): CSV table of all cases and three
figures (mean-frequency response, Arnold-tongue map, mean-amplitude
response). All plotted quantities are dimensionless. Markers follow the
previous Arnold plot: blue circles = synchronized, red crosses = not.

Run from the project root:
    pitching_venv/bin/python modeling_synchronization/herrmann_synchronization.py
"""

from os.path import abspath, dirname, join

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.signal import butter, decimate, detrend, find_peaks, hilbert, sosfiltfilt

# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

ROOT = abspath(join(dirname(__file__), ".."))
CACHE = join(
    ROOT, "run", "data",
    "all_cl_and_ffts_scaled_zero_padding.pt",
)   # local copy of the drive cache (run/data/, so the analysis runs without the drive mounted)
OUT_DIR = join(ROOT, "run", "plots", "urans_locking_classification", "spectral_peak_criterion")

# base quantities (established values, see preprint ai_worklog.md sections 2/10)
U_INF = 242.16629        # m/s (chord c = 1 m)
F_B = 14.67493           # Hz, natural buffet frequency of the static base case
ALPHA0 = 3.5             # deg

# analysis window: already applied in the cache (tau = 150 -> 678 CTU)
DECIMATION = 200         # 1e6 Hz -> 5 kHz
BUTTER_ORDER = 5         # Herrmann: 5th-order Butterworth (v1 comparison only)
BAND = (0.5, 1.8)        # oscillator band of interest, fractions of f_b
ZERO_PADDING = 4         # padded FFT for peak location (catalogue convention)
PEAK_FRAC = 0.05         # peak height threshold, fraction of band maximum
PROM_FRAC = 0.02         # peak prominence threshold, fraction of band maximum
FAM_TOL_CYCLES = 2.0     # family attribution tolerance, multiples of 1/T
K_SET = (0.5, 1.0, 2.0, 3.0)   # rational multiples k f_p (v1 comparison only)
DRIFT_LIMIT = 0.5        # cycles of allowed phase drift over the window
TRIM_CYCLES = 2          # f_b cycles trimmed at each end (v1 comparison only)

plt.style.use("default")
plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42})


# ----------------------------------------------------------------------------
# analysis helpers
# ----------------------------------------------------------------------------

def band_spectrum(x, fs, t_window):
    """Hann-windowed, zero-padded single-sided amplitude spectrum."""
    n = len(x)
    win = np.hanning(n)
    nfft = int(ZERO_PADDING * n)
    spec = np.abs(np.fft.rfft(x * win, n=nfft)) * 2.0 / np.sum(win)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, spec, 1.0 / t_window


def band_peaks(freqs, spec, f_lo, f_hi, res):
    """Significant peaks inside the band [f_lo, f_hi] (Hertz), as tuples
    (frequency, amplitude, global bin index)."""
    idx_band = np.where((freqs >= f_lo) & (freqs <= f_hi))[0]
    sub = spec[idx_band]
    height = PEAK_FRAC * sub.max()
    peaks, _ = find_peaks(sub, height=height, prominence=PROM_FRAC * sub.max(),
                          distance=max(1, int(round(res / (freqs[1] - freqs[0])))))
    return [(float(freqs[idx_band[p]]), float(sub[p]), int(idx_band[p])) for p in peaks]


def interpolate_peak(freqs, spec, bin_idx):
    """Parabolic (log-magnitude) interpolation of a spectral peak -> refined
    frequency and amplitude. Falls back to the bin values at array edges."""
    if bin_idx <= 0 or bin_idx >= len(spec) - 1:
        return float(freqs[bin_idx]), float(spec[bin_idx])
    y0, y1, y2 = np.log(spec[bin_idx - 1:bin_idx + 2] + 1e-300)
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    df = freqs[1] - freqs[0]
    f_line = float(freqs[bin_idx] + delta * df)
    a_line = float(spec[bin_idx])
    return f_line, a_line


def classify_band(peaks, f_pitch, res):
    """Residual-peak test and dominant-peak branch inside the band.

    Returns (branch, dominant_peak, residual_list): branch is one of
    'quasi' (independent oscillator line present), '1:1', '2:1', '1:2',
    'other' (family-only but dominant peak matches no entrainment type).
    """
    fam_tol = FAM_TOL_CYCLES * res
    family_freqs = [n * f_pitch / 2.0 for n in range(1, 9)]   # n f_p / 2, n = 1..8
    residual = [p for p in peaks if min(abs(p[0] - ff) for ff in family_freqs) > fam_tol]
    if residual:
        return "quasi", max(peaks, key=lambda p: p[1]), residual
    if not peaks:
        return "other", None, []
    dominant = max(peaks, key=lambda p: p[1])
    for branch, target in (("1:1", f_pitch), ("2:1", 2.0 * f_pitch), ("1:2", 0.5 * f_pitch)):
        if abs(dominant[0] - target) <= fam_tol:
            return branch, dominant, []
    return "other", dominant, []


def band_averaged_statistics(x_dec, t_dec, fs, f_pitch):
    """V1 diagnostic: Herrmann low-pass at 1.3 f_b over the FULL band (no
    oscillator isolation), mean frequency from the total phase advance of
    the analytic signal. Kept for comparison; exhibits the beat-mean and
    forced-line-domination artifacts documented in the readme."""
    sos_lp = butter(BUTTER_ORDER, 1.3 * F_B, fs=fs, btype="low", output="sos")
    analytic = hilbert(sosfiltfilt(sos_lp, x_dec))
    theta = np.unwrap(np.angle(analytic))
    n_trim = int(np.ceil(TRIM_CYCLES * F_B * np.mean(np.diff(t_dec))))
    theta_w, t_w = theta[n_trim:-n_trim], t_dec[n_trim:-n_trim]
    t_eff = t_w[-1] - t_w[0]
    omega = (theta_w[-1] - theta_w[0]) / (2.0 * np.pi * t_eff)
    stats = {k: (omega - k * f_pitch) * t_eff for k in K_SET}
    k_best = min(K_SET, key=lambda k: abs(stats[k]))
    return omega, k_best, stats[k_best], abs(stats[k_best]) < DRIFT_LIMIT


from scipy.signal import hilbert, sosfiltfilt   # noqa: E402  (v1 comparison only)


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
            t_dec = t[::DECIMATION]
            fs = 1.0 / np.mean(np.diff(t_dec))

            # locate the lines in the oscillator band
            freqs, spec, res = band_spectrum(x_dec, fs, t_window)
            peaks = band_peaks(freqs, spec, BAND[0] * F_B, BAND[1] * F_B, res)
            branch, dominant, residual = classify_band(peaks, f_pitch, res)

            # refined frequency of the dominant band peak + drift test
            if dominant is not None:
                omega_osc, r_line = interpolate_peak(freqs, spec, dominant[2])
            else:
                omega_osc, r_line = np.nan, np.nan

            k_target = {"1:1": 1.0, "2:1": 2.0, "1:2": 0.5}.get(branch)
            if k_target is not None:
                drift = (omega_osc - k_target * f_pitch) * t_window
                locked = abs(drift) < DRIFT_LIMIT
                if not locked:
                    branch = "drift-fail"
            else:
                drift, locked = np.nan, False

            # degeneracy flag (locked line coincides with f_b within 1/T)
            degenerate = bool(locked and k_target is not None
                              and abs(k_target * f_pitch - F_B) < 1.0 / t_window)

            # v1 comparison diagnostic (no isolation, wide-band analytic signal)
            omega_v1, k_v1, drift_v1, locked_v1 = band_averaged_statistics(x_dec, t_dec, fs, f_pitch)

            rows.append(dict(
                amp_deg=float(amp), A_p_over_alpha0=float(amp) / ALPHA0,
                f_p_Hz=f_pitch, f_p_over_f_b=f_pitch / F_B,
                branch=branch, locked=locked, omega_osc_Hz=omega_osc,
                omega_osc_over_f_b=omega_osc / F_B if np.isfinite(omega_osc) else np.nan,
                drift_cycles=drift, r_line=r_line, t_window=t_window,
                n_peaks_band=len(peaks), n_residual=len(residual),
                f_dom_Hz=dominant[0] if dominant is not None else np.nan,
                f_dom_over_f_b=dominant[0] / F_B if dominant is not None else np.nan,
                near_degenerate=degenerate,
                omega_v1_Hz=omega_v1, best_k_v1=k_v1, locked_v1=locked_v1,
            ))
            flags = []
            if degenerate:
                flags.append("degenerate")
            if residual:
                flags.append(f"residual@{residual[0][0]/F_B:.2f}")
            if branch == "drift-fail":
                flags.append("drift-fail")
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
    # explicit margins: all five axes boxes share the same width (tight_layout
    # would shrink the first panel to fit the ylabel inside its layout box)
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
    # title-band gap 0.10; the legend anchored at 0.955 keeps a ~4.5 % margin
    # above it at 3.4 in figure height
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
    r_max = max(r_vals)
    y_top = float(f"{np.ceil(r_max * 50) / 50:.2f}")   # round top up to 2 decimals
    # explicit margins, same alignment as the frequency figure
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
