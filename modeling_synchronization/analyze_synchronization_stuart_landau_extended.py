r"""
    Implements the *extended* forced Stuart-Landau model of the buffet lift response with
    pitching, following the full model hierarchy and the synchronization analysis of
    Herrmann, Oswald, Semaan & Brunton (2020, "Modeling synchronization in forced turbulent
    oscillator flows", Commun. Phys. 3:195) - the model extensions beyond the single-harmonic
    calibration of ``analyze_synchronization_stuart_landau.py``:

    1. **Nonharmonic forcing** (their Eqs. (3)-(4)): the driving enters with one set of coupling
       constants per harmonic :math:`m` of the pitching. The additive constant of the :math:`m`-th
       harmonic, :math:`F^1_m`, drives the :math:`n{:}1` harmonic lock-on tongues
       (:math:`\omega \approx n \omega_p`), which makes the 2:1 superharmonic tongue of the CFD
       (response at :math:`2 f_p \approx f_b`, i.e. :math:`f_p \approx f_b/2`) accessible - the
       single-harmonic model reproduces the 1:1 tongue only.
    2. **Conjugate/parametric coupling** :math:`F^2_1 \bar z` (the third term of their Eq. (4)):
       parametric pumping that produces the :math:`n{:}2` subharmonic tongues
       (:math:`\omega \approx n \omega_p / 2`), here the 1:2 tongue of the CFD (response at
       :math:`f_p/2 \approx f_b` for :math:`f_p \approx 2 f_b`).
    3. **Nonresonant correction** :math:`F^0_0` (their Eq. (12)): the constant part of the
       parametric term modifies the limit-cycle radius and frequency of the nonresonant forced
       response; identified from the far-detuned CFD response as a diagnostic.
    4. **Feature-based identification from the lock-on regions** (their "Identifying the model
       coefficients" section): the tongue-driving coefficients are obtained from the measured
       widths of the lock-on regions of the deployed CFD classification (their Eqs. (7) and (21)
       inverted), the sideband coupling from the sideband amplitudes and the radial relaxation from
       the bounded near-resonant response - not from a single-spectrum amplitude fit as in the
       single-harmonic analysis.

       The 1:1 tongue is inverted directly (``fit_f1_1``). The two narrow tongues are identified
       in two stages: ``_tongue_interval`` turns the one-sided locked/unlocked verdicts below each
       tongue center into an interval of admissible coefficients (analytic wedge, one bound per
       case, amplitude entering as :math:`1/A_p`). If the bounds are mutually consistent
       (``lower < upper``), the geometric midpoint of that interval identifies the coefficient
       directly and no candidate scan is needed. Only when the bounds contradict each other
       (``upper <= lower``) or the interval is open does ``fit_f1_2`` / ``fit_f2_1`` fall back to
       a placeholder box around the lower bound and refine the coefficient by a classification
       match on the coarse 1 Hz grid: populate the box with log-spaced candidates, run the model
       over the sub-grid and classify it with the same criterion (``classification_loss``), and
       select the mismatch-minimal candidate with a geometric-midpoint tie-break inside the box.
       The loss is a step function with plateaus. See the report's identification chapter for the
       derivation and the numbers.

    The classification of the model cases (Arnold tongue diagrams, mean frequency and amplitude
    responses) uses the frequency-locking criterion of Herrmann et al. (2020), exactly as deployed
    for the CFD sweep in ``urans_locking_classification`` (loaded from
    ``herrmann_locking_table.csv`` for the CFD panel and applied to the model time series with the
    identical processing, ``utils.classify_locking``).

    The identical post-processing pipeline (unforced identification, spectra, waterfall and
    response-surface plots, Arnold tongue layout, slidev exports) is reused from
    ``analyze_synchronization_stuart_landau.py``; only the model, the identification and the new
    Herrmann-style comparisons are implemented here.

    All plots, the classification table, the identified coefficients and the readme are written to
    ``run/plots/synchronization_analysis_4_stuart_landau_extended/resonant_balance``; the model
    spectra caches live in ``run/data/`` under the ``spectra_model_{MODEL_TAG}_*`` names.
"""
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Ellipse
import torch as pt

from os import makedirs
from csv import DictReader, DictWriter
from shutil import copy
from datetime import datetime
from scipy.signal import detrend
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from os.path import abspath, dirname, join, exists

from utils import compute_fft, classify_locking
from analyze_synchronization_stuart_landau import (
    U_INF, ALPHA0, CHORD, DT, ZERO_PADDING, N_FREQ, DECIMATION, F_B,
    AMPLITUDES, AMPLITUDE, CFD_KEY, CALIB_CASE, F_P_CALIB, RES_CASE, F_P_RES,
    TSTAR_FIT_UNPITCHED, TSTAR_FIT_FORCED, TSTAR_START, TSTAR_END, TSTAR_CFD_END,
    LOCAL_DATA, UNPITCHED_DIR, CFD_PT,
    apply_style, export_figure, load_cl, fit_unforced, compute_spectrum,
    classify_model_case, load_locking_table, expand_frequency_axes, draw_overlay_lines,
    finalize_waterfall,
    plot_waterfall, plot_comparison, plot_response_surface, plot_response_surface_comparison,
    draw_arnold_tongue, plot_arnold_tongue, plot_arnold_tongue_comparison,
)

# extended-model output directory (all plots, tables and the readme of THIS analysis), with the
# subdir structure of the CFD catalogue: the zero-padding variants in zero_padding/ and the
# no-zero-padding variants in no_zero_padding/ (each with its own slidev subdirectory)
SAVE_DIR = join(dirname(abspath(__file__)), "..", "run", "plots",
                "synchronization_analysis_4_stuart_landau_extended", "resonant_balance")
FIG_DIR_PADDLED = join(SAVE_DIR, "zero_padding")
FIG_DIR_NOPAD = join(SAVE_DIR, "no_zero_padding")
SLIDEV_DIR = join(FIG_DIR_PADDLED, "slidev")
SLIDEV_DIR_NOPAD = join(FIG_DIR_NOPAD, "slidev")

# model spectra caches and intermediate arrays live in run/data/; the configuration tag selects
# the resonant-balance (deployed catalogue) or s-growth (study) family of persisted arrays
DATA_DIR = LOCAL_DATA
MODEL_TAG = "resonant_balance"

# harmonics of the pitching retained in the extended model (Herrmann et al. 2020, Eq. (4)):
# the additive constant F1_m of the m-th harmonic drives the n:1 tongue with n = m, the conjugate
# coupling F2_1 (m = 1, odd) the 1:2 subharmonic tongue; the F0_m terms with m >= 1 do not affect
# the long-term response (they average out) and only F0_1 is retained for the sidebands; F0_0 is
# the nonresonant correction of the limit cycle (assessed diagnostically, see
# measure_nonresonant). All coefficients are real (phases zero): the spectra constrain magnitudes
# only, as in the single-harmonic calibration.
F1_2_INITIAL = 5.7   # 1/(s deg), fallback-box scale when the 2:1 interval is contradictory or open
F2_1_INITIAL = 14.0  # 1/(s deg), fallback-box scale when the 1:2 interval is contradictory or open
F0_1_INITIAL = 40.0  # 1/(s deg), start value of the sideband calibration (single-harmonic value)

# evaluation time step of the tongue classification checks and fallback matches: the criterion
# band [0.5, 1.8] f_b ~ [7.3, 26.4] Hz is far below the 5 kHz Nyquist rate, so the model can be
# integrated directly on the decimated grid (the final sweep keeps the full-rate pipeline)
DT_MATCH = 2e-4  # s

# sub-grids of the tongue classification checks / fallback matches (1 Hz CFD grid): the 2:1
# window covers the superharmonic tongue and its 1:1 merge region, the 1:2 window the subharmonic
# tongue
SUB_FREQS_12 = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]  # Hz, around f_b / 2 = 7.34 Hz
SUB_FREQS_21 = [25.0, 26.0, 27.0, 28.0, 29.0]   # Hz, around 2 f_b = 29.35 Hz

# far-detuned pitching frequencies for the nonresonant diagnostic (high side: the forced line and
# its skirt lie outside the +/- 0.4 Hz window around f_b, and the case is outside the 1:1 and 1:2
# tongues for all amplitudes)
NONRES_FREQS = [24.0, 25.0, 26.0, 27.0]  # Hz

# settling-transient handling: the model starts on the UNFORCED limit cycle with the drive
# switching on at t = 0, so its state must relax onto the driven quasiperiodic state before the
# analysis windows open (the CFD windows already discard their own transient, tau < 150). The
# discard is defined as SETTLE_RELAXATION_TIMES amplitude-relaxation times
# (1/(2 s lambda), computed from the identified s) converted to tau units; the unforced fit
# unforced fit window moves to TSTAR_UNPITCHED_FIT (tau > 300) for the same reason (the tau > 143 window still contains the
# the unpitched settling tail: lambda biased ~1.5 % low, the phase-accumulation frequency
# contaminated by ~0.24 Hz).
DECIMATION = 200                   # model-signal decimation for the persisted series (5 kHz)
TSTAR_UNPITCHED_FIT = 300.0        # tau, unforced (lambda, omega) fit window start
SETTLE_RELAXATION_TIMES = 6.0      # discard duration in amplitude-relaxation times

# extrapolation sweep grids: the model is integrated beyond the CFD ranges to demonstrate the
# extrapolation capabilities (the 1:2 tongue completion around 2 f_b = 29.35 Hz, the low-frequency
# behavior, the higher amplitudes); the CFD-matched ranges are used for the CFD-comparison figures
F_P_SWEEP_START = 1.0   # Hz (0.068 f_b)
F_P_SWEEP_END = 40.0    # Hz (2.73 f_b; the 1:2 tongue center at 2 f_b = 29.35 Hz is covered)
AMPLITUDES_SWEEP = AMPLITUDES + ["1.05", "1.225", "1.4"]   # A_p/alpha_0 = 0.05-0.40

# smoke-test flag: run ONLY the identifications (with the settled windows) and write the
# coefficient outputs, skipping the 313-case sweep and the figures (~20 min instead of ~4.5 h).
# Set False for the full run.
FITS_ONLY = False   # full run (user go 2026-11-24): sweep + figures + readme

plt.style.use("default")
plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42, "figure.dpi": 360})


def rhs(t: float, state: np.ndarray, lam: float, omega: float, beta: float, f1_1: float,
        f1_2: float, f0_1: float, f2_1: float, f0_0: float, f_p: float, relax: float,
        amplitude: float) -> list[float]:
    r"""
    Right-hand side of the extended (forced) Stuart-Landau oscillator
    :math:`\dot z = \left(s(\lambda - |z|^2) + i[\omega + s\beta(|z|^2-\lambda)]\right) z + g(z, t)` with
    the forcing function of Herrmann et al. (2020, Eq. (4)), adapted to the real (sinusoidal)
    pitching drive and truncated after the second harmonic:

    $$g = \varepsilon F^0_0 z + \varepsilon \sin(\omega_p t)\left(F^0_1 z + F^1_1 + F^2_1 \bar z\right) + \varepsilon \sin(2 \omega_p t) F^1_2$$

    - :math:`F^1_1` (direct drive, first harmonic) produces the forced response at :math:`f_p`
      and the 1:1 lock-on tongue around :math:`f_p \approx f_b`;
    - :math:`F^1_2` (direct drive, second harmonic, the nonharmonic-forcing extension) produces
      the response at :math:`2 f_p` and the 2:1 superharmonic tongue around
      :math:`f_p \approx f_b / 2`;
    - :math:`F^0_1 z` (quadratic interaction, hierarchy level 3) multiplies the limit cycle with
      the real driving and generates the sum and difference sidebands :math:`f_b \pm f_p`;
    - :math:`F^2_1 \bar z` (conjugate/parametric coupling) acts as parametric pumping at
      :math:`\omega_p` and produces the 1:2 subharmonic tongue (response at :math:`f_p/2`) around
      :math:`f_p \approx 2 f_b`;
    - :math:`F^0_0 z` (constant parametric term) modifies the limit-cycle radius and frequency of
      the nonresonant response (their Eq. (12));
    - the :math:`F^0_m` terms with :math:`m \geq 2` and the higher harmonics
      :math:`F^1_m, F^2_1 (m \geq 2)` are set to zero (no resolvable 3:1 or higher tongues in the
      CFD classification; the :math:`F^0_m` terms average out of the long-term response).

    All coefficients are real (phases zero). The combinations :math:`F^0_1 + F^2_1` and
    :math:`F^0_1 - F^2_1` act on the real and imaginary parts of :math:`z`. The radial relaxation
    is scaled by ``relax``: the scaling :math:`(\lambda, l) \rightarrow s(\lambda, l)` leaves the
    limit cycle (amplitude :math:`\sqrt{\lambda}`, frequency) and the far-detuned response
    untouched, but shortens the amplitude relaxation time and thereby bounds the resonant
    response.

    :param t: time instant :math:`t` in [s]
    :type t: float
    :param state: state vector :math:`[\operatorname{Re} z, \operatorname{Im} z]`
    :type state: np.ndarray
    :param lam: squared unforced limit-cycle radius :math:`\lambda=r_*^2` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio :math:`\beta=-l_i/l_r` in [-]
    :type beta: float
    :param f1_1: direct drive, first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: direct drive, second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_1: quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f2_1: conjugate/parametric coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param amplitude: pitching amplitude :math:`\varepsilon = A_p` in [deg]
    :type amplitude: float
    :return: time derivative of the state vector
    :rtype: list[float]
    """
    x, y = state
    r2 = x**2 + y**2
    phase = 2.0 * np.pi * f_p * t
    drive1 = amplitude * np.sin(phase)
    drive2 = amplitude * np.sin(2.0 * phase)
    radial = relax * (lam - r2)
    angular = omega + relax * beta * (r2 - lam)
    return [radial * x - angular * y
            + (f1_1 + (f0_1 + f2_1) * x) * drive1 + f1_2 * drive2 + f0_0 * amplitude * x,
            radial * y + angular * x
            + (f0_1 - f2_1) * y * drive1 + f0_0 * amplitude * y]


def solve_case(f_p: float, t_eval: np.ndarray, lam: float, omega: float, beta: float,
               f1_1: float, f1_2: float, f0_1: float, f2_1: float, f0_0: float, relax: float,
               amplitude: float) -> np.ndarray:
    r"""
    Integrate the extended (forced) Stuart-Landau oscillator for one pitching frequency, starting
    on the limit cycle :math:`z(0) = \sqrt{\lambda}`.

    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param t_eval: time instants to evaluate the solution at (starting at :math:`t = 0`) in [s]
    :type t_eval: np.ndarray
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: direct drive, first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: direct drive, second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_1: quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f2_1: conjugate/parametric coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param amplitude: pitching amplitude :math:`\varepsilon = A_p` in [deg]
    :type amplitude: float
    :return: :math:`c_L(t) = \operatorname{Re} z(t)` at the evaluation instants (mean-subtracted)
    :rtype: np.ndarray
    """
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [np.sqrt(lam), 0.0], t_eval=t_eval,
                    args=(lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0, f_p, relax, amplitude),
                    method="DOP853", rtol=1e-8, atol=1e-10)
    assert sol.success, f"Integration failed for f_p = {f_p} Hz: {sol.message}"
    # copy the solution, since the view would keep the full solver buffer alive
    return sol.y[0].copy()


def unforced_reference_amplitude(t: np.ndarray, cl: np.ndarray,
                                 tau_start: float = TSTAR_FIT_FORCED) -> float:
    r"""
    Physical amplitude of the buffet line of the unpitched simulation (quasi-steady window),
    computed with the catalogue pipeline (energy-scaled spectrum converted back to physical
    units). This is the reference of the nonresonant diagnostic: for a fixed limit-cycle
    waveform, the spectral line amplitude at :math:`f_b` is proportional to the limit-cycle
    radius, so the ratio of the forced far-detuned line amplitude to this reference measures the
    modified limit-cycle radius :math:`r_0'` of Herrmann et al. (2020, Eq. (12)).

    :param t: equidistant time instants in [s]
    :type t: np.ndarray
    :param cl: mean-subtracted :math:`c_L` fluctuation
    :type cl: np.ndarray
    :return: physical peak amplitude of the buffet line at :math:`f_b` in [-]
    :rtype: float
    """
    tau = t * U_INF / CHORD
    x = cl[tau > tau_start]
    f_cl, a_cl = compute_fft(x, DT, zero_padding=ZERO_PADDING)
    msk = np.abs(f_cl - F_B) < 0.4
    # compute_fft returns the raw (not energy-scaled) amplitudes of the catalogue pipeline; the
    # physical amplitude follows the same conversion as the stored CFD spectra,
    # a_phys = sqrt(2 (a_raw / E) E / T) = sqrt(2 a_raw / T)
    t_window = float(len(x) * DT)
    return float(np.sqrt(2.0 * a_cl[msk].max() / t_window))


def measure_nonresonant(a_b0: float) -> list[dict]:
    r"""
    Nonresonant diagnostic for the constant parametric coefficient :math:`F^0_0` (Herrmann et al.
    2020, Eq. (12)): far from all lock-on regions, the modified limit-cycle radius follows from
    the buffet-line amplitude of the CFD spectra,

    $$r_0'^2 = r_0^2 + \varepsilon F^0_0 / l_r \quad \Rightarrow \quad
      F^0_0 = l_r \left(r_0'^2 - r_0^2\right) / \varepsilon, \qquad l_r = s,$$

    and the modified limit-cycle frequency from the position shift of the buffet line,
    :math:`\Delta\omega_{LC} = \varepsilon \operatorname{Im} F^0_0` (plus the negligible
    :math:`\beta`-coupling). The diagnostic uses the high-side far-detuned cases
    :math:`f_p \in` ``NONRES_FREQS`` (the forced line and its leakage skirt lie outside the
    :math:`\pm 0.4` Hz window around :math:`f_b`, and the cases are outside the 1:1 and 1:2
    tongues for all amplitudes). The measured radius modification is **not** a constant per unit
    amplitude (it grows nonlinearly with :math:`\varepsilon`, consistent with the energy
    redistribution into the sideband families rather than with a linear correction of the radial
    growth), so the model is run with :math:`F^0_0 = 0` and the diagnostic is documented in the
    readme.

    :param a_b0: physical buffet-line amplitude of the unpitched reference in [-]
    :type a_b0: float
    :return: one diagnostic row per amplitude (amplitude, mean and standard deviation of the
             radius ratio :math:`r_0'/r_0` over the far-detuned cases) and the per-case rows
             (amplitude, pitching frequency, physical buffet-line amplitude, radius ratio and the
             parabolic line position)
    :rtype: tuple[list[dict], list[dict]]
    """
    cfd = pt.load(CFD_PT, weights_only=False)
    rows, per_case = [], []
    for a_str in AMPLITUDES:
        data = cfd[a_str]
        f_p_arr = np.asarray(data["f_p"])
        order = np.argsort(f_p_arr)
        ratios = []
        for i in order:
            if float(f_p_arr[i]) not in NONRES_FREQS:
                continue
            f_cl = np.asarray(data["f_cl"])[i]
            a_cl = np.asarray(data["a_cl"])[i]
            cl_w = np.asarray(data["cl_inter"])[i]
            msk = np.abs(f_cl - F_B) < 0.4
            energy = float(((cl_w - cl_w.mean())**2).sum())
            t_window = float(len(cl_w) * DT)
            j = np.where(msk)[0][int(np.argmax(a_cl[msk]))]
            if 0 < j < len(a_cl) - 1:
                y0, y1, y2 = np.log(a_cl[j - 1] + 1e-300), np.log(a_cl[j] + 1e-300), np.log(a_cl[j + 1] + 1e-300)
                den = y0 - 2.0 * y1 + y2
                d_pos = 0.5 * (y0 - y2) / den if den != 0.0 else 0.0
                f_pos = float(f_cl[j] + np.clip(d_pos, -0.5, 0.5) * (f_cl[1] - f_cl[0]))
            else:
                f_pos = float(f_cl[j])
            a_phys = float(np.sqrt(2.0 * a_cl[msk].max() * energy / t_window))
            ratios.append(a_phys / a_b0)
            per_case.append({"amplitude": float(a_str), "f_p": float(f_p_arr[i]),
                             "a_b_phys": a_phys, "radius_ratio": a_phys / a_b0, "f_b_line": f_pos})
        rows.append({"amplitude": float(a_str), "radius_ratio_mean": float(np.mean(ratios)),
                     "radius_ratio_std": float(np.std(ratios)), "n_cases": len(ratios)})
    return rows, per_case


def fit_f1_1(locking: dict, lam: float, beta: float) -> tuple[float, list[dict]]:
    r"""
    Identify the direct-drive magnitude of the first harmonic, :math:`F^1_1`, from the widths of
    the 1:1 lock-on region of the deployed CFD classification (Herrmann et al. 2020, Eq. (7)
    inverted). Their Eq. (17) relates the half-width of the :math:`n{:}1` lock-on region (in the
    pitching frequency, at the center :math:`f_0'/n`) to the coefficient per unit forcing
    amplitude:

    $$\Delta f_n = \frac{\varepsilon\, |F^1_n| \sqrt{1 + \beta^2}}{2 \pi n^2 r_0'}
       \quad \Rightarrow \quad |F^1_n| = \frac{2 \pi n^2 r_0'\, \Delta f_n}{\varepsilon \sqrt{1+\beta^2}},$$

    with :math:`r_0' \approx r_* = \sqrt{\lambda}` (``F^0_0`` is fixed to zero; the diagnostic
    shows an amplitude-dependent radius change that one constant cannot represent, see
    ``measure_nonresonant``). The half-widths are measured
    from the locked cases of the 1:1 branch of ``herrmann_locking_table.csv`` as (i) half the span
    of the locked cases and (ii) the distance of the upper locked edge from :math:`f_b` - the
    upper edge is uncontaminated (no competing tongue above the 1:1 tongue), while the lower edge
    merges with the 2:1 tongue at :math:`f_p \approx f_b/2` (the deployed classification counts
    the merged region as 1:1 whenever the forced line dominates, which inflates the span). The
    coefficient is the slope of a regression through the origin of the half-widths against
    :math:`\varepsilon = A_p`; the upper-edge regression is used, the span regression is reported
    for comparison.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: fitted squared limit-cycle radius :math:`\lambda` in [-] (:math:`r_0' = \sqrt{\lambda}`)
    :type lam: float
    :param beta: fitted dimensionless non-isochronicity ratio :math:`\beta=-l_i/l_r` in [-]
    :type beta: float
    :return: identified magnitude :math:`|F^1_1|` in [1/(s deg)] and the per-amplitude width table
    :rtype: tuple[float, list[dict]]
    """
    r_star = np.sqrt(lam)
    eps_list, span_list, up_list = [], [], []
    for a_str in AMPLITUDES:
        locked = sorted(f_p for (a, f_p), row in locking.items()
                        if a == a_str and row["locked"] and row["branch"] == "1:1")
        if len(locked) < 2:
            continue
        eps_list.append(float(a_str))
        span_list.append(0.5 * (locked[-1] - locked[0]))
        up_list.append(locked[-1] - F_B)
    eps = np.asarray(eps_list)
    span = np.asarray(span_list)
    up = np.asarray(up_list)
    k_span = float(eps @ span / (eps @ eps))  # Hz/deg, regression through the origin
    k_up = float(eps @ up / (eps @ eps))
    f1_1 = 4.0 * np.pi * r_star * k_up / np.sqrt(1.0 + beta**2)
    widths = [{"amplitude": e, "half_width_span": s, "half_width_upper": u,
               "upper_slope": u / e} for e, s, u in zip(eps_list, span_list, up_list)]
    print(f"  1:1 tongue widths (Hz): span {np.round(span, 2)}, upper edge {np.round(up, 2)}; "
          f"slopes k_span = {k_span:.2f}, k_up = {k_up:.2f} Hz/deg")
    return f1_1, widths


def classification_loss(f1_2: float, f2_1: float, sub_freqs: list[float], locking: dict,
                        lam: float, omega: float, beta: float, f1_1: float, f0_1: float,
                        f0_0: float, relax: float, tau_settle: float = 0.0) -> tuple[float, list[dict]]:
    r"""
    Mismatch between the extended model and the deployed CFD classification over a sub-grid of the
    1 Hz CFD frequency grid.

    For every amplitude and every frequency of ``sub_freqs`` the model is integrated over a
    window of the CFD record length and classified with the identical frequency-locking
    criterion:

    - window: the integration runs from :math:`t = 0` to ``TSTAR_CFD_END + tau_settle`` in
      convective units, evaluated directly at the 5 kHz decimation rate ``DT_MATCH``. The
      criterion band :math:`[0.5, 1.8]\,f_b` lies far below the Nyquist rate of that grid, so the
      decimated signal classifies exactly like the full-rate one,
    - settling: the window is cut to ``TSTAR_START <= tau <= TSTAR_CFD_END`` after shifting both
      limits by ``tau_settle``. The model starts on the unforced limit cycle at :math:`t = 0` with
      the drive switching on there, while the CFD record has already discarded its own transient,
      so the offset is what makes the two windows comparable. The window length is unchanged,
    - preprocessing: a linear detrend of the window, the same detrend as in the CFD pipeline,
    - verdict: ``utils.classify_locking`` on the detrended window, compared with the CFD verdict of
      the same (amplitude, frequency) case.

    The loss is a *count of verdict differences*, not a distance:

    - weight :math:`1` when locked/unlocked differs, i.e. the model places the case inside or
      outside a tongue where the CFD does not,
    - weight :math:`0.5` when both are locked but on different branches, for example the model
      locking a case 2:1 where the CFD counts the merged region 1:1,
    - excluded when either side flags ``near_degenerate`` (:math:`k f_p` within :math:`1/T` of
      :math:`f_b`), since the criterion cannot decide these. Excluded cases are recorded with
      ``excluded = True`` and contribute nothing.

    Two consequences matter for the callers. First, every case carries equal weight regardless of
    how far the model sits from the CFD edge, so the loss is a step function of the candidate. Its
    value is always a multiple of :math:`0.5` and whole ranges of candidates reproduce exactly the
    same number. That is why the fallback scan of ``fit_f1_2`` and ``fit_f2_1`` breaks exact ties
    at the geometric midpoint instead of taking the first minimum, and why the per-case rows are
    returned and scanned by ``_inert_cases``. Second, the caller varies one candidate at a time and
    passes the other as zero (plus ``f0_1 = 0``), and the sub-grids do not contain the other
    tongue's centre. The 2:1 window covers :math:`5` to :math:`10` Hz around :math:`f_b/2`, the
    1:2 window :math:`25` to :math:`29` Hz around :math:`2 f_b`, so a zeroed coefficient cannot
    act inside the window and the loss isolates the tongue under test.

    :param f1_2: candidate direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)],
                 zero in the 1:2 check
    :type f1_2: float
    :param f2_1: candidate conjugate coupling :math:`F^2_1` in [1/(s deg)], zero in the
                 2:1 check
    :type f2_1: float
    :param sub_freqs: pitching frequencies of the sub-grid in [Hz]
    :type sub_freqs: list[float]
    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f0_1: quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: classification loss (sum over all amplitudes and sub-frequencies, a multiple of
             :math:`0.5`) and one comparison row per case with the amplitude, the pitching
             frequency, the CFD branch, the model branch and the exclusion flag
    :rtype: tuple[float, list[dict]]
    """
    # model record: CFD length plus the settling discard, evaluated directly at the decimated rate
    # (the criterion band is far below the 5 kHz Nyquist rate, so no full-rate integration needed)
    t_eval = np.arange(0.0, (TSTAR_CFD_END + tau_settle) * CHORD / U_INF, DT_MATCH)
    tau = t_eval * U_INF / CHORD
    # the offset by tau_settle only moves the window past the model's own transient, its length
    # must stay equal to the CFD record length for the classifier to see the same frequency
    # resolution (1/T) as on the CFD side
    idx_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_CFD_END + tau_settle)
    t_window = float(idx_window.sum() * DT_MATCH)
    loss, details = 0.0, []
    for a_str in AMPLITUDES:
        amplitude = float(a_str)
        for f_p in sub_freqs:
            row = locking[(a_str, float(f_p))]
            cl = solve_case(f_p, t_eval, lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0,
                            relax, amplitude)
            # same preprocessing as the CFD spectra: linear detrend, then the deployed criterion
            x = detrend(cl[idx_window], type="linear")
            res = classify_locking(x, 1.0 / DT_MATCH, t_window, float(f_p), F_B)
            # a case the criterion cannot decide on either side carries no information, it is
            # recorded for the inert scan but adds nothing to the loss
            if row["near_degenerate"] or res["near_degenerate"]:
                details.append({"amplitude": amplitude, "f_p": float(f_p), "cfd": row["branch"],
                                "model": res["branch"], "excluded": True})
                continue
            # discrete mismatch, a locked/unlocked difference counts 1, a branch difference among
            # commonly locked cases 0.5, so every loss is a multiple of 0.5 (step function with
            # plateaus, the callers break the ties at the interval midpoint)
            mismatch = 0.0
            if row["locked"] != res["locked"]:
                mismatch = 1.0
            elif row["locked"] and row["branch"] != res["branch"]:
                mismatch = 0.5
            loss += mismatch
            details.append({"amplitude": amplitude, "f_p": float(f_p), "cfd": row["branch"],
                            "model": res["branch"], "excluded": False})
    return float(loss), details


def _inert_cases(details_per_candidate: list[list[dict]]) -> list[list[float]]:
    r"""
    The scan cases that respond identically to every candidate of a classification match.

    A scan case moves the selected coefficient only if at least two candidates classify it
    differently. Cases whose (cfd, model, excluded) verdict is the same for every candidate
    contribute the same mismatch to every loss and cancel, so they are evaluated but not
    discriminating.

    :param details_per_candidate: the per-case comparison rows of every candidate
    :type details_per_candidate: list[list[dict]]
    :return: sorted ``[amplitude, f_p]`` pairs of the non-discriminating cases
    :rtype: list[list[float]]
    """
    per_case = []
    for details in details_per_candidate:
        per_case.append({(round(row["amplitude"], 3), float(row["f_p"])):
                         (row["cfd"], row["model"], row["excluded"]) for row in details})
    common = set(per_case[0]).intersection(*per_case[1:])
    inert = [key for key in common if len({rows[key] for rows in per_case}) == 1]
    return [[amp, f_p] for amp, f_p in sorted(inert)]


def _tongue_interval(locking: dict, branch: str, center: float, width_factor: float,
                     r_star: float) -> tuple[float, float]:
    r"""
    Constraint interval of a tongue-driving coefficient from the deployed CFD classification.

    The tongue is assumed symmetric, with the half-width in the pitching frequency
    :math:`\Delta f(\varepsilon) = \varepsilon\, k` around the center ``center`` (in Hz). The
    slope :math:`k` is the coefficient divided by ``width_factor``, :math:`k = |F| /
    \text{width\_factor}`. Each CFD case below the center therefore yields one bound on the
    *coefficient*: a locked case requires
    :math:`|F| \geq \text{width\_factor}\,(\text{center} - f_p)/\varepsilon`, an unlocked case
    requires :math:`|F| < \text{width\_factor}\,(\text{center} - f_p)/\varepsilon`. The local
    variable ``slope`` holds this coefficient value, not the slope. The amplitude enters only as
    :math:`1/\varepsilon`, which is why the bounds of the five amplitudes scale inversely with
    :math:`A_p` (a doubling of :math:`A_p` halves every bound). Cases flagged ``near_degenerate``
    (within :math:`1/T` of a rational line) are skipped, since the criterion cannot decide them.

    Only the lower side of the tongue constrains the interval: above the center the
    classification is contaminated by the neighbouring tongue (at :math:`f_p \approx f_b/2` the
    1:1 and 2:1 tongues merge, at :math:`f_p \approx 2 f_b` the grid ends), so the upper side is
    not used.

    The coefficient follows from the half-width relation of Herrmann et al. (2020, Eqs. (17) and
    (21); report Eqs. ``width-n1`` and ``width-12``), inverted with :math:`\beta = 0` (the
    campaign value, so :math:`\sqrt{1+\beta^2} = 1`) and :math:`r_0' \approx r_* = \sqrt{\lambda}`
    (the unforced limit-cycle radius, the only radius estimate available at this step):

    - ``width_factor`` :math:`= 4 \pi n r_*` for the :math:`n{:}1` tongues, i.e.
      :math:`4 \pi r_* = 1.253` for the 1:1 tongue (:math:`n = 1`) and :math:`8 \pi r_* = 2.504`
      for the 2:1 tongue (:math:`n = 2`; the factor carries the coefficient unit per Hz/deg),
    - ``width_factor`` :math:`= 2 \pi` for the parametric 1:2 tongue (:math:`n{:}2` with
      :math:`n = 1`), whose width relation has no :math:`r_*` because the conjugate drive scales
      with the response amplitude, so :math:`r` cancels.

    Two approximations keep this a factor of :math:`O(1)` rather than an exact inversion: the
    radius at the tongue edge is not :math:`r_*` (the drive changes the response amplitude, here
    by up to about :math:`30\,\%`). The model is driven by a real sine whose resonant Fourier
    component is half the physical amplitude; the width factors above carry this factor
    uniformly (Herrmann et al.'s Eqs. (7)/(8) applied with
    :math:`\varepsilon\hat F^{1n} \to A_p \hat F^{1n}/2`), confirmed by the weak-amplitude 1:1
    tongue test of 2026-12-12. The analytic step bounds the coefficient; a consistent interval
    is reduced to its geometric midpoint directly, while an empty or open interval is handled by
    the classification match (see ``fit_f1_2`` and ``fit_f2_1``).

    The two bounds come from cases at different amplitudes, whose verdicts need not be mutually
    consistent, so the interval can be empty (``upper <= lower``) or still open
    (``upper = inf``). Both are legal returns and are handled by the caller, which falls back to
    a placeholder box around the lower bound (see ``fit_f1_2``). For this campaign the 2:1
    interval is empty: the 2:1-locked case at :math:`A_p/\alpha_0 = 0.20`, :math:`f_p = 6` Hz
    demands :math:`|F^{12}| \geq 4.79`, while the unlocked (drift-fail) case at :math:`0.10`,
    :math:`f_p = 7` Hz demands :math:`|F^{12}| < 2.42`. The 1:2 interval is consistent,
    :math:`12.12 \leq |F^{21}| < 16.16`, from the locked case at :math:`A_p = 0.7` deg,
    :math:`f_p = 28` Hz and the unlocked case at :math:`A_p = 0.525` deg, :math:`f_p = 28` Hz.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param branch: branch name of the tongue ("2:1" or "1:2")
    :type branch: str
    :param center: tongue center in the pitching frequency in [Hz]
    :type center: float
    :param width_factor: coefficient per unit tongue slope, :math:`|F| =
                         \text{width\_factor}\, k`; :math:`4 \pi n r_*` for the
                         :math:`n{:}1` tongues (``8*np.pi*r_star`` for the 2:1 tongue) and
                         :math:`2 \pi` for the parametric 1:2 tongue
    :type width_factor: float
    :param r_star: limit-cycle radius :math:`r_* = \sqrt{\lambda}` in [-]
    :type r_star: float
    :return: lower and upper bound of the coefficient in [1/(s deg)], the interval can be empty
             (``upper < lower``) or unbounded (``upper = inf``), see the notes above, and a dict
             with the cases that set the bounds (``{"lower": [[amp_deg, f_p_Hz], ...],
             "upper": ...}``; empty if no case sets that bound)
    :rtype: tuple[float, float, dict]
    """
    lower, upper = 0.0, np.inf
    lower_cases, upper_cases = [], []
    for (a_str, f_p), row in locking.items():
        if row["near_degenerate"] or f_p >= center:
            continue
        slope = width_factor * (center - f_p) / float(a_str)
        if row["locked"] and row["branch"] == branch:
            if slope > lower:
                lower, lower_cases = slope, [[float(a_str), float(f_p)]]
            elif slope == lower:
                lower_cases.append([float(a_str), float(f_p)])
        elif not row["locked"]:
            if slope < upper:
                upper, upper_cases = slope, [[float(a_str), float(f_p)]]
            elif slope == upper:
                upper_cases.append([float(a_str), float(f_p)])
    return float(lower), float(upper), {"lower": lower_cases, "upper": upper_cases}


def fit_f1_2(locking: dict, lam: float, omega: float, beta: float, f1_1: float, f0_0: float,
             relax: float, tau_settle: float = 0.0) -> tuple[float, dict]:
    r"""
    Identify the direct-drive magnitude of the second harmonic, :math:`F^1_2`, which drives the
    2:1 superharmonic lock-on tongue of the CFD (response at :math:`2 f_p \approx f_b`, i.e.
    :math:`f_p \approx f_b/2`), from the deployed classification (Herrmann et al. 2020, Eq. (17)
    with :math:`n = 2`): the constraint interval of the tongue-driving coefficient is computed
    from the locked and unlocked non-degenerate 2:1 cases below the center :math:`f_b/2`.

    A consistent interval (``lower < upper``) identifies the coefficient directly through its
    geometric midpoint, because the coefficient enters the tongue width multiplicatively and no
    further data are available inside the 1 Hz grid cell; the model is still evaluated once at
    that coefficient over the sub-grid as a consistency check, but the loss does not enter the
    identification. When the bounds contradict each other (``upper <= lower``) or are open
    (``upper = inf``), the upper end is replaced by a placeholder box around the lower bound and
    the coefficient is refined by a classification match over the sub-grid around the tongue
    (the 1 Hz CFD grid quantizes the tongue edges, and the merged 1:1/2:1 region above the center
    is decided by line dominance rather than by the tongue boundary, so the match decides inside
    the box). Among the mismatch-minimal candidates the one closest to the constraint midpoint
    is selected, because the loss counts whole cases and is therefore a step function with wide
    plateaus.

    For this campaign the 2:1 bounds contradict each other (see ``_tongue_interval``), so the
    interval is empty and the upper bound is the placeholder :math:`11.40` around the measured
    lower bound :math:`4.79`. The match selects from the minimum-loss plateau at the low end:
    :math:`4.785` at the resonant-balance relaxation (loss :math:`11.0` there, :math:`11.5` at
    :math:`5.333`), and :math:`5.333` at the growth-regime relaxation (where the two lowest
    candidates are tied at loss :math:`10.0` and the geometric-midpoint tie-break favours the
    second candidate).

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: identified magnitude :math:`|F^1_2|` in [1/(s deg)] and the report (interval,
             candidate rows, losses, per-case comparison at the selected coefficient, method flag
             and, for a consistent interval, the cases that set the bounds)
    :rtype: tuple[float, dict]
    """
    r_star = np.sqrt(lam)
    # width factor of the 2:1 wedge, 2*pi*n^2*r_star with n = 2 (beta = 0, r_0' ~ r_star), i.e.
    # 8*pi*r_star = 2.504; it converts "distance below f_b/2" into the coefficient value that puts
    # the case exactly on the analytic tongue edge
    lower, upper, bindings = _tongue_interval(locking, "2:1", F_B / 2.0, 8.0 * np.pi * r_star,
                                              r_star)
    if np.isfinite(upper) and lower < upper:
        # consistent constraints: the geometric midpoint of the admissible interval identifies
        # the coefficient; one model classification records the per-case comparison
        f1_2 = float(np.sqrt(lower * upper))
        loss, details = classification_loss(f1_2, 0.0, SUB_FREQS_12, locking, lam, omega, beta,
                                            f1_1, 0.0, f0_0, relax, tau_settle)
        report = {"lower": lower, "upper": upper, "candidates": [f1_2],
                  "losses": [loss], "details": details, "inert": [],
                  "method": "geometric_midpoint", "binding_cases": bindings}
        print(f"  2:1 interval: constraint interval [{lower:.2f}, {upper:.2f}] -> "
              f"F1_2 = {f1_2:.3f} 1/(s deg) (geometric midpoint)")
        return f1_2, report

    # the interval is empty or open (see _tongue_interval): for this campaign the locked and
    # unlocked 2:1 verdicts contradict each other, so the upper bound is a placeholder that only
    # keeps the candidate box finite around the measured lower bound
    upper = 2.0 * max(lower, F1_2_INITIAL)
    # log-spaced candidates: the coefficient enters the tongue width multiplicatively and the
    # interval spans a factor of about 2.4, so constant relative resolution is what is needed
    candidates = np.geomspace(max(lower, 1e-3), upper, 9)
    losses = []
    per_candidate = []
    for candidate in candidates:
        # full model run on the sub-grid around the tongue, classified with the deployed criterion
        # and compared case by case with the CFD verdicts (the interval only bounds, this decides)
        loss, details = classification_loss(float(candidate), 0.0, SUB_FREQS_12, locking, lam,
                                            omega, beta, f1_1, 0.0, f0_0, relax, tau_settle)
        losses.append(loss)
        per_candidate.append(details)
    losses = np.asarray(losses)
    # the loss counts misclassified cases, so it is a step function and ties are the rule: take the
    # tied candidate closest to the geometric midpoint of the interval. The 1e-9 weight is far
    # below any real loss difference (>= 0.5), so it only breaks exact ties and never overrides
    # the data; a plain argmin would return the smallest candidate instead
    mid = np.sqrt(lower * upper)
    best = int(np.argmin(losses + 1e-9 * np.abs(np.log(candidates / mid))))
    f1_2 = float(candidates[best])
    details = per_candidate[best]
    report = {"lower": lower, "upper": upper, "candidates": candidates.tolist(),
              "losses": losses.tolist(), "details": details,
              "inert": _inert_cases(per_candidate), "method": "classification_match"}
    print(f"  2:1 match: constraint interval [{lower:.2f}, {upper:.2f}], losses "
          f"{np.array2string(losses, precision=1)} -> F1_2 = {f1_2:.3f} 1/(s deg)")
    return f1_2, report


def fit_f2_1(locking: dict, lam: float, omega: float, beta: float, f1_1: float, f1_2: float,
             f0_0: float, relax: float, tau_settle: float = 0.0) -> tuple[float, dict]:
    r"""
    Identify the conjugate/parametric coupling :math:`F^2_1`, which drives the 1:2 subharmonic
    lock-on tongue of the CFD (response at :math:`f_p/2 \approx f_b`, i.e.
    :math:`f_p \approx 2 f_b`), from the deployed classification (Herrmann et al. 2020, Eq. (21)
    with :math:`n = 1`): the constraint interval of the symmetric-tongue slope around the center
    :math:`2 f_b` is computed from the locked and unlocked non-degenerate 1:2 cases below the
    center. Note that the single-harmonic analysis set this coefficient to zero (a large value
    produced a spurious subharmonic lock-on there), while the deployed CFD classification does
    show a 1:2 tongue at :math:`f_p = 28` Hz for :math:`A_p/\alpha_0 \geq 0.20` - the extended
    model thus *predicts* the subharmonic tongue from the same parametric term that had to be
    suppressed in the single-harmonic calibration.

    A consistent interval (``lower < upper``) identifies the coefficient directly through its
    geometric midpoint; the loss does not enter the identification and no candidate scan is
    performed. The model is evaluated once at that coefficient over the sub-grid and the
    per-case comparison is stored in the report as a consistency check. Only for an empty or
    open interval does the function fall back to the placeholder box and the classification
    match of ``fit_f1_2``.

    For this campaign the constraints are consistent and give the admissible interval
    :math:`[12.12, 16.16]`; its geometric midpoint is :math:`13.992`. The bound-setting cases
    are stored in the report (``binding_cases``) so the identification map can mark them without
    inventing a loss-only scan.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: identified direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: identified magnitude :math:`|F^2_1|` in [1/(s deg)] and the report (interval,
             candidate rows, losses, per-case comparison at the selected coefficient, method flag
             and, for a consistent interval, the cases that set the bounds)
    :rtype: tuple[float, dict]
    """
    r_star = np.sqrt(lam)
    # width factor of the parametric 1:2 wedge, 2*pi (Herrmann Eq. (8)/(21) inverted with the
    # real-sine Fourier component A_p/2; no r_* because the conjugate drive scales with the
    # response amplitude, so r cancels), cf. _tongue_interval
    lower, upper, bindings = _tongue_interval(locking, "1:2", 2.0 * F_B, 2.0 * np.pi, r_star)
    if np.isfinite(upper) and lower < upper:
        # consistent constraints: the geometric midpoint fixes the coefficient, the single model
        # classification below is a consistency check only (no candidate scan, no loss selection)
        f2_1 = float(np.sqrt(lower * upper))
        loss, details = classification_loss(0.0, f2_1, SUB_FREQS_21, locking, lam, omega, beta,
                                            f1_1, 0.0, f0_0, relax, tau_settle)
        report = {"lower": lower, "upper": upper, "candidates": [f2_1],
                  "losses": [loss], "details": details, "inert": [],
                  "method": "geometric_midpoint", "binding_cases": bindings}
        print(f"  1:2 interval: constraint interval [{lower:.2f}, {upper:.2f}] -> "
              f"F2_1 = {f2_1:.3f} 1/(s deg) (geometric midpoint)")
        return f2_1, report

    # empty or open interval: same candidate box / loss / midpoint tie-break as in fit_f1_2
    upper = 2.0 * max(lower, F2_1_INITIAL)
    candidates = np.geomspace(max(lower, 1e-3), upper, 9)
    losses = []
    per_candidate = []
    for candidate in candidates:
        loss, details = classification_loss(0.0, float(candidate), SUB_FREQS_21, locking, lam,
                                            omega, beta, f1_1, 0.0, f0_0, relax, tau_settle)
        losses.append(loss)
        per_candidate.append(details)
    losses = np.asarray(losses)
    mid = np.sqrt(lower * upper)
    best = int(np.argmin(losses + 1e-9 * np.abs(np.log(candidates / mid))))
    f2_1 = float(candidates[best])
    details = per_candidate[best]
    report = {"lower": lower, "upper": upper, "candidates": candidates.tolist(),
              "losses": losses.tolist(), "details": details,
              "inert": _inert_cases(per_candidate), "method": "classification_match"}
    print(f"  1:2 match: constraint interval [{lower:.2f}, {upper:.2f}], losses "
          f"{np.array2string(losses, precision=1)} -> F2_1 = {f2_1:.3f} 1/(s deg)")
    return f2_1, report

def fit_f0_1(f_p_ref: float, lam: float, omega: float, beta: float, f1_1: float, f1_2: float,
             f2_1: float, f0_0: float, relax: float, tau_settle: float = 0.0) -> tuple[float, dict]:
    r"""
    Identify the quadratic sideband coupling :math:`F^0_1` from the real CFD spectra of the
    calibration case (feature-based, as in the single-harmonic analysis but with the tongue-driving
    coefficients fixed): with :math:`(\lambda, \omega, \beta, F^1_1, F^1_2, F^2_1, F^0_0, s)` fixed,
    the magnitude :math:`|F^0_1|` is calibrated with a Nelder-Mead search such that the model
    spectrum of the calibration case reproduces the CFD peak amplitudes of the sum sideband
    :math:`a_\mathrm{sum}` (at :math:`f_b + f_p`) and the difference sideband
    :math:`a_\mathrm{diff}` (at :math:`f_b - f_p`). The direct-drive response :math:`a_p` is NOT
    part of the loss: it is set by :math:`F^1_1`, which is identified from the tongue widths (the
    width-based and amplitude-based values of :math:`F^1_1` differ by the finite-record pull-in
    bias, which is documented in the readme). The phases are set to zero, since the spectra
    constrain magnitudes only.

    :param f_p_ref: pitching frequency of the calibration case in [Hz]
    :type f_p_ref: float
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: identified direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f2_1: identified conjugate coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: identified magnitude :math:`|F^0_1|` in [1/(s deg)] and the calibration report
             (targets, model peaks of the selected value)
    :rtype: tuple[float, dict]
    """
    # CFD targets: physical sideband peak amplitudes of the calibration case (precomputed spectra)
    cfd = pt.load(CFD_PT, weights_only=False)[CFD_KEY]
    f_p_cfd = np.asarray(cfd["f_p"])
    i_ref = int(np.argmin(np.abs(f_p_cfd - f_p_ref)))
    cl = np.asarray(cfd["cl_inter"][i_ref])
    t_arr = np.asarray(cfd["t_inter"][i_ref])
    energy = float(((cl - cl.mean())**2).sum())
    t_window = float(t_arr[-1] - t_arr[0])
    freqs_cfd, amps_cfd = np.asarray(cfd["f_cl"][i_ref]), np.asarray(cfd["a_cl"][i_ref])

    def phys_peak_cfd(f_target: float, half: float = 0.4) -> float:
        msk = np.abs(freqs_cfd - f_target) < half
        return float(np.sqrt(2.0 * amps_cfd[msk].max() * energy / t_window))

    targets = np.array([phys_peak_cfd(F_B + f_p_ref), phys_peak_cfd(F_B - f_p_ref)])

    # model evaluation on the CFD-length window of the calibration case (full-rate pipeline)
    t_eval = np.arange(0.0, (TSTAR_CFD_END + tau_settle) * CHORD / U_INF, DT)
    idx_window = ((t_eval * U_INF / CHORD > TSTAR_START + tau_settle)
                  & (t_eval * U_INF / CHORD <= TSTAR_CFD_END + tau_settle))

    def model_peaks(f0_1: float) -> np.ndarray:
        cl_model = solve_case(f_p_ref, t_eval, lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0,
                              relax, AMPLITUDE)
        cl_model = cl_model[idx_window]
        f_cl_m, a_cl_m = compute_spectrum(cl_model)
        energy_m = float(((cl_model - cl_model.mean())**2).sum())
        t_model = float(len(cl_model) * DT)

        def phys_peak_model(f_target: float, half: float = 0.4) -> float:
            msk = np.abs(f_cl_m - f_target) < half
            if not msk.any():
                return 0.0
            return float(np.sqrt(2.0 * a_cl_m[msk].max() * energy_m / t_model))

        return np.array([phys_peak_model(F_B + f_p_ref), phys_peak_model(F_B - f_p_ref)])

    def loss(theta: np.ndarray) -> float:
        peaks = model_peaks(10.0**float(theta[0]))
        if not np.all(np.isfinite(peaks)):
            return 1e6
        return float(np.sum(np.log(np.maximum(peaks, 1e-12) / np.maximum(targets, 1e-12))**2))

    result = minimize(loss, x0=np.array([np.log10(F0_1_INITIAL)]), method="Nelder-Mead",
                      options={"maxiter": 40, "xatol": 1e-2, "fatol": 1e-4})
    f0_1 = 10.0**float(result.x[0])
    peaks = model_peaks(f0_1)
    print(f"  sideband calibration ({CALIB_CASE}): targets a_sum/a_diff = "
          f"{targets[0]:.3e}/{targets[1]:.3e}, model {peaks[0]:.3e}/{peaks[1]:.3e}, "
          f"loss = {result.fun:.3f} -> F0_1 = {f0_1:.3f} 1/(s deg)")
    return f0_1, {"targets": targets.tolist(), "peaks": peaks.tolist(), "loss": float(result.fun)}


def fit_relax(f_p_res: float, lam: float, omega: float, beta: float, f1_1: float,
              f0_0: float, tau_settle: float = 0.0) -> tuple[float, dict]:
    r"""
    Identify the radial relaxation scale :math:`s` from the bounded near-resonance response of the
    real CFD data (as in the single-harmonic analysis, with :math:`F^1_1` already fixed by the
    tongue widths). The unforced identification excludes the growth transient (quasi-steady data
    only; the transient regression of the radial equation is infeasible on this data - the initial
    transient is the shock formation, not a small-amplitude Hopf growth), so the nearly neutral
    value :math:`\lambda` would leave the resonance unbounded. The scale :math:`s` is calibrated
    such that the model reproduces the CFD peak amplitude of the forced response at the
    near-resonant case :math:`f_p \approx f_b`. The scaling
    :math:`(\lambda, l) \rightarrow s (\lambda, l)` leaves the limit cycle and the far-detuned
    response untouched; at the resonance the radial balance of the locked state reads

    $$a_\mathrm{res}\, s\, |\lambda - a_\mathrm{res}^2| = \frac{\varepsilon F^1_1}{2},
      \qquad \varepsilon = A_p,$$

    so :math:`s` follows from the measured bounded response (in Herrmann et al. (2020) the
    corresponding coefficient :math:`\sigma_r` is identified from the growth transient). The
    second-harmonic and parametric contributions are off-resonant at this case (their drives sit
    at :math:`2 f_p \approx 2 f_b` and :math:`\omega_p \approx 2 \omega_0`, far detuned) and are
    set to zero during the calibration.

    :param f_p_res: pitching frequency of the near-resonant calibration case in [Hz]
    :type f_p_res: float
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :return: radial relaxation scale :math:`s` and the calibration report (target, model peak)
    :rtype: tuple[float, dict]
    """
    # CFD target: physical peak amplitude of the forced response at the near-resonant case
    cfd = pt.load(CFD_PT, weights_only=False)[CFD_KEY]
    f_p_cfd = np.asarray(cfd["f_p"])
    i_ref = int(np.argmin(np.abs(f_p_cfd - f_p_res)))
    cl = np.asarray(cfd["cl_inter"][i_ref])
    t_arr = np.asarray(cfd["t_inter"][i_ref])
    energy = float(((cl - cl.mean())**2).sum())
    t_window = float(t_arr[-1] - t_arr[0])
    freqs_cfd, amps_cfd = np.asarray(cfd["f_cl"][i_ref]), np.asarray(cfd["a_cl"][i_ref])
    msk = np.abs(freqs_cfd - f_p_res) < 0.4
    target = float(np.sqrt(2.0 * amps_cfd[msk].max() * energy / t_window))

    # model evaluation on the CFD-length window of the near-resonant case
    t_eval = np.arange(0.0, (TSTAR_CFD_END + tau_settle) * CHORD / U_INF, DT)
    idx_window = ((t_eval * U_INF / CHORD > TSTAR_START + tau_settle)
                  & (t_eval * U_INF / CHORD <= TSTAR_CFD_END + tau_settle))

    def loss(theta: np.ndarray) -> float:
        relax = 10.0**float(theta[0])
        cl_model = solve_case(f_p_res, t_eval, lam, omega, beta, f1_1, 0.0, 0.0, 0.0, f0_0,
                              relax, AMPLITUDE)
        cl_model = cl_model[idx_window]
        f_cl_m, a_cl_m = compute_spectrum(cl_model)
        energy_m = float(((cl_model - cl_model.mean())**2).sum())
        t_model = float(len(cl_model) * DT)
        msk_m = np.abs(f_cl_m - f_p_res) < 0.4
        if not msk_m.any():
            return 1e6
        model_peak = float(np.sqrt(2.0 * a_cl_m[msk_m].max() * energy_m / t_model))
        return float(np.log(model_peak / target)**2)

    result = minimize(loss, x0=np.array([np.log10(400.0)]), method="Nelder-Mead",
                      options={"maxiter": 40, "xatol": 1e-2, "fatol": 1e-4})
    relax = 10.0**float(result.x[0])
    print(f"  relaxation-scale calibration ({RES_CASE}): target a_res = {target:.3e}, "
          f"loss = {result.fun:.3f} -> s = {relax:.3e} "
          f"(amplitude relaxation 1/(2 s lambda) = {1.0 / (2.0 * relax * lam):.4f} s)")
    return relax, {"target": target, "loss": float(result.fun)}


def plot_extrapolation_waterfall(f_p_values: np.ndarray, f_cl: np.ndarray, a_cl: np.ndarray,
                                 save_path: str, slidev: bool = False, overlay: bool = True,
                                 interpolation_arrow: bool = False) -> None:
    r"""
    Waterfall over the extended sweep grid (:math:`f_p \in [1, 40]` Hz) with the CFD-identified
    range :math:`[3, 29]` Hz marked: demonstrates the extrapolation capabilities of the
    identified model — the 1:2 tongue completion around :math:`2 f_b = 29.35` Hz (the upper flank
    the CFD sweep never reached) and the low-frequency behavior. The color norm is scaled by 4x
    (no-zero-padding convention).

    :param f_p_values: pitching frequencies of the extended sweep in [Hz]
    :type f_p_values: np.ndarray
    :param f_cl: frequencies of the no-zero-padding spectra in [Hz]
    :type f_cl: np.ndarray
    :param a_cl: energy-scaled amplitudes, shape (N_frequencies_pitching, N_frequencies_cl)
    :type a_cl: np.ndarray
    :param save_path: path of the PNG export
    :type save_path: str
    :param slidev: whether to export the dark slidev variant (transparent background)
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 3))
    freqs_p, freqs_cl = expand_frequency_axes(f_p_values, f_cl, a_cl)
    ax.pcolormesh(freqs_p, freqs_cl, a_cl, norm=LogNorm(vmin=5e-11, vmax=4e-6), rasterized=True)
    if overlay:
        draw_overlay_lines(ax)

    # the CFD-identified range vs the extrapolated regions, cropped to the sweep's data range
    x_lo_data, x_hi_data = f_p_values.min() / F_B, f_p_values.max() / F_B
    ax.axvspan(x_lo_data, 3.0 / F_B, color="tab:orange", alpha=0.10, zorder=0)
    ax.axvspan(29.0 / F_B, x_hi_data, color="tab:orange", alpha=0.10, zorder=0)
    ax.axvspan(3.0 / F_B, 29.0 / F_B, color="tab:blue", alpha=0.05, zorder=0)
    ax.axvline(3.0 / F_B, color="white", linestyle="--", linewidth=0.8)
    ax.axvline(29.0 / F_B, color="white", linestyle="--", linewidth=0.8)
    # two-sided arrows mark the two extrapolation regions above the axes frame (the identified
    # range in between stays unlabeled, bounded by the white dashed lines); the labels sit
    # above the arrows in black, typeset like the other plots' labels
    trans = ax.get_xaxis_transform()
    y_arrow, tick = 1.03, 0.012
    regions = [(x_lo_data, 3.0 / F_B), (29.0 / F_B, x_hi_data)]
    labels = ["extrapolation", "extrapolation"]
    if interpolation_arrow:
        regions.insert(1, (3.0 / F_B, 29.0 / F_B))
        labels.insert(1, "interpolation")
    for (x_lo, x_hi), lbl in zip(regions, labels):
        ax.annotate("", xy=(x_lo, y_arrow), xytext=(x_hi, y_arrow), xycoords=trans,
                    arrowprops=dict(arrowstyle="<->", color="black", lw=0.8,
                                    shrinkA=0.0, shrinkB=0.0), annotation_clip=False)
        for x_end in (x_lo, x_hi):
            ax.plot([x_end, x_end], [y_arrow - tick, y_arrow + tick], color="black",
                    lw=0.8, transform=trans, clip_on=False)
        ax.annotate(r"$\mathrm{" + lbl + "}$", ((x_lo + x_hi) / 2.0, y_arrow + 2.5 * tick),
                    xycoords=trans, ha="center", va="bottom", color="black",
                    annotation_clip=False)

    finalize_waterfall(ax)
    ax.set_xlim(x_lo_data, x_hi_data)
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)   # headroom for the arrows and labels above the axes
    export_figure(save_path, slidev)
    plt.close(fig)


def cfd_spectra_nopad(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the raw-resolution (no zero-padding) energy-scaled spectra of all stored URANS cases
    of one amplitude, directly from the interpolated lift time series (the stored spectra of the
    catalogue are 4x zero-padded). The cases are returned sorted by pitching frequency.

    :param data: amplitude dictionary of the catalogue cache (``f_p``, ``cl_inter``)
    :type data: dict
    :return: pitching frequencies in [Hz], frequency grid in [Hz] (sliced to the waterfall range)
             and the energy-scaled amplitudes, shape (N_cases, N_frequencies)
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
    """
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
    return f_p_all[order], grids, np.stack(amps)


def sweep_amplitude(amplitude: float, f_p_values: np.ndarray, t_eval: np.ndarray,
                    idx_window: np.ndarray, idx_cfd_window: np.ndarray, lam: float, omega: float,
                    beta: float, f1_1: float, f1_2: float, f0_1: float, f2_1: float, f0_0: float,
                    relax: float, e_ref_density: float, tau_settle: int = 0) -> tuple:
    r"""
    Run the pitching-frequency sweep for one pitching amplitude (with resume): integrate the
    extended Stuart-Landau oscillator for every frequency, compute the energy-scaled spectra of
    the extended and the CFD-length window, the peak-to-peak amplitude (:math:`\Delta c_L`) of the
    CFD-length window and the frequency-locking classification (Herrmann criterion) of both
    windows. The spectra and classifications are persisted to
    ``run/data/spectra_model_{MODEL_TAG}_A{amplitude:.3f}_scaled.npz`` and reused on a re-run
    with identical parameters.

    :param amplitude: pitching amplitude :math:`A_p` in [deg]
    :type amplitude: float
    :param f_p_values: pitching frequencies of the sweep in [Hz]
    :type f_p_values: np.ndarray
    :param t_eval: time instants to evaluate the solutions at (starting at :math:`t = 0`) in [s]
    :type t_eval: np.ndarray
    :param idx_window: index mask of the extended quasi-steady window
    :type idx_window: np.ndarray
    :param idx_cfd_window: index mask of the CFD-length quasi-steady window
    :type idx_cfd_window: np.ndarray
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: identified direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_1: identified quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f2_1: identified conjugate coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param e_ref_density: reference energy density for the spectral scaling
    :type e_ref_density: float
    :return: pitching frequencies, frequencies and amplitudes of the extended and the CFD-length
             spectra, the peak-to-peak amplitudes of the CFD-length window and the frequency-
             locking classifications of the extended and the CFD-length windows (lists of
             ``utils.classify_locking`` dictionaries, one per case)
    :rtype: tuple
    """
    npz_path = join(DATA_DIR, f"spectra_model_{MODEL_TAG}_A{amplitude:.3f}_scaled.npz")
    f_cl, a_cl, f_cl_cfd_len, a_cl_cfd_len, delta_cl = None, None, None, None, None
    f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd = None, None, None, None
    cls_ext, cls_cfd = None, None
    if exists(npz_path):
        try:
            cached = np.load(npz_path)
            params_match = (np.isclose(cached["lam"], lam, rtol=1e-6)
                            and np.isclose(cached["omega"], omega, rtol=1e-6)
                            and np.isclose(cached["beta"], beta, rtol=1e-6)
                            and np.isclose(cached["f1_1"], f1_1, rtol=1e-6)
                            and np.isclose(cached["f1_2"], f1_2, rtol=1e-6)
                            and np.isclose(cached["f0_1"], f0_1, rtol=1e-6)
                            and np.isclose(cached["f2_1"], f2_1, rtol=1e-6)
                            and np.isclose(cached["f0_0"], f0_0, rtol=1e-6)
                            and np.isclose(cached["e_ref_density"], e_ref_density, rtol=1e-6)
                            and np.isclose(cached["relax"], relax, rtol=1e-6)
                            and np.isclose(cached["amplitude"], amplitude, rtol=1e-6)
                            and "tau_settle" in cached
                            and int(cached["tau_settle"]) == int(tau_settle)
                            and "locked_ext" in cached and "locked_cfd" in cached
                            and "f_cl_nopad_ext" in cached
                            and np.array_equal(np.asarray(cached["f_p"]), np.asarray(f_p_values)))
            if params_match:
                f_p_values = cached["f_p"]
                f_cl = cached["f_cl"]
                f_cl_cfd_len = cached["f_cl_cfd"]
                a_cl = cached["a_cl_extended"]
                a_cl_cfd_len = cached["a_cl_cfd_length"]
                delta_cl = cached["delta_cl"]
                f_cl_nopad = cached["f_cl_nopad_ext"]
                a_cl_nopad = cached["a_cl_nopad_extended"]
                f_cl_nopad_cfd = cached["f_cl_nopad_cfd"]
                a_cl_nopad_cfd = cached["a_cl_nopad_cfd_length"]
                cls_ext = [{"branch": b, "locked": bool(l), "omega_osc": float(o), "r_line": float(r),
                            "drift_cycles": np.nan, "near_degenerate": bool(d)}
                           for b, l, o, r, d in zip(cached["branch_ext"], cached["locked_ext"],
                                                    cached["omega_ext"], cached["r_line_ext"],
                                                    cached["degenerate_ext"])]
                cls_cfd = [{"branch": b, "locked": bool(l), "omega_osc": float(o), "r_line": float(r),
                            "drift_cycles": np.nan, "near_degenerate": bool(d)}
                           for b, l, o, r, d in zip(cached["branch_cfd"], cached["locked_cfd"],
                                                    cached["omega_cfd"], cached["r_line_cfd"],
                                                    cached["degenerate_cfd"])]
                print(f"reused the persisted spectra of {npz_path} (identical fitted parameters)")
        except KeyError:
            print(f"{npz_path} exists but misses the parameter keys -> re-solving")

    if f_cl is None:
        f_cl_nopad, f_cl_nopad_cfd = None, None
        a_cl_list, a_cl_cfd_list, delta_cl_list = [], [], []
        a_cl_nopad_list, a_cl_nopad_cfd_list = [], []
        cl_dec_list = []   # decimated extended-window series (the re-plotting intermediate)
        cls_ext, cls_cfd = [], []
        for i, f_p in enumerate(f_p_values):
            cl = solve_case(f_p, t_eval, lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0,
                            relax, amplitude)
            cl_window = cl[idx_window]
            # the master intermediate for re-plotting: the extended-window signal decimated to
            # 5 kHz (float32; alias-free, the model is band-limited) - the CFD-length window is
            # a slice of it, and the spectra and the classification are recomputable from it
            cl_dec_list.append(cl_window[::DECIMATION].astype(np.float32))
            _f, _a = compute_spectrum(cl_window, energy=e_ref_density * len(cl_window))
            if f_cl is None:
                f_cl = _f
            a_cl_list.append(_a)
            # no-zero-padding variant (raw resolution, display convention of the catalogue)
            _f_nopad, _a_nopad = compute_spectrum(cl_window, energy=e_ref_density * len(cl_window),
                                                  zero_padding=1)
            if f_cl_nopad is None:
                f_cl_nopad = _f_nopad
            a_cl_nopad_list.append(_a_nopad)
            cl_cfd = cl[idx_cfd_window]
            _f, _a = compute_spectrum(cl_cfd, energy=e_ref_density * len(cl_cfd))
            if f_cl_cfd_len is None:
                f_cl_cfd_len = _f
            a_cl_cfd_list.append(_a)
            _f_nopad, _a_nopad = compute_spectrum(cl_cfd, energy=e_ref_density * len(cl_cfd),
                                                  zero_padding=1)
            if f_cl_nopad_cfd is None:
                f_cl_nopad_cfd = _f_nopad
            a_cl_nopad_cfd_list.append(_a_nopad)
            delta_cl_list.append(float(cl_cfd.max() - cl_cfd.min()))
            # frequency-locking classification (Herrmann criterion) of both windows
            cls_ext.append(classify_model_case(cl_window, float(f_p)))
            cls_cfd.append(classify_model_case(cl_cfd, float(f_p)))
            if (i + 1) % 40 == 0:
                print(f"  A{amplitude:.3f}: computed {i + 1}/{len(f_p_values)} spectra")
        a_cl = np.stack(a_cl_list)
        a_cl_cfd_len = np.stack(a_cl_cfd_list)
        a_cl_nopad = np.stack(a_cl_nopad_list)
        a_cl_nopad_cfd = np.stack(a_cl_nopad_cfd_list)
        delta_cl = np.asarray(delta_cl_list)

        # persist the model spectra (with the fitted parameters) before plotting, so a failure in
        # the plotting or a re-run does not lose the sweep
        np.savez(npz_path, f_p=f_p_values, f_cl=f_cl, f_cl_cfd=f_cl_cfd_len, a_cl_extended=a_cl,
                 a_cl_cfd_length=a_cl_cfd_len, delta_cl=delta_cl, lam=lam, omega=omega, beta=beta,
                 f1_1=f1_1, f1_2=f1_2, f0_1=f0_1, f2_1=f2_1, f0_0=f0_0,
                 e_ref_density=e_ref_density, relax=relax, amplitude=amplitude,
                 f_cl_nopad_ext=f_cl_nopad, a_cl_nopad_extended=a_cl_nopad,
                 f_cl_nopad_cfd=f_cl_nopad_cfd, a_cl_nopad_cfd_length=a_cl_nopad_cfd,
                 cl_decimated=np.stack(cl_dec_list),
                 dt_decimated=DT * DECIMATION, tau_settle=tau_settle,
                 branch_ext=np.array([c["branch"] for c in cls_ext]),
                 locked_ext=np.array([c["locked"] for c in cls_ext]),
                 omega_ext=np.array([c["omega_osc"] for c in cls_ext]),
                 r_line_ext=np.array([c["r_line"] for c in cls_ext]),
                 degenerate_ext=np.array([c["near_degenerate"] for c in cls_ext]),
                 branch_cfd=np.array([c["branch"] for c in cls_cfd]),
                 locked_cfd=np.array([c["locked"] for c in cls_cfd]),
                 omega_cfd=np.array([c["omega_osc"] for c in cls_cfd]),
                 r_line_cfd=np.array([c["r_line"] for c in cls_cfd]),
                 degenerate_cfd=np.array([c["near_degenerate"] for c in cls_cfd]))

    # per-variant intermediate data for re-plotting, saved in the corresponding directories
    # (the root npz remains the resume cache with the full parameter set)
    np.savez(join(DATA_DIR, f"spectra_model_{MODEL_TAG}_padding_A{amplitude:.3f}_scaled.npz"),
             f_p=f_p_values, f_cl=f_cl, f_cl_cfd=f_cl_cfd_len, a_cl_extended=a_cl,
             a_cl_cfd_length=a_cl_cfd_len, delta_cl=delta_cl,
             branch_ext=np.array([c["branch"] for c in cls_ext]),
             locked_ext=np.array([c["locked"] for c in cls_ext]),
             omega_ext=np.array([c["omega_osc"] for c in cls_ext]),
             r_line_ext=np.array([c["r_line"] for c in cls_ext]),
             degenerate_ext=np.array([c["near_degenerate"] for c in cls_ext]),
             branch_cfd=np.array([c["branch"] for c in cls_cfd]),
             locked_cfd=np.array([c["locked"] for c in cls_cfd]),
             omega_cfd=np.array([c["omega_osc"] for c in cls_cfd]),
             r_line_cfd=np.array([c["r_line"] for c in cls_cfd]),
             degenerate_cfd=np.array([c["near_degenerate"] for c in cls_cfd]),
             lam=lam, omega=omega, beta=beta, f1_1=f1_1, f1_2=f1_2, f0_1=f0_1, f2_1=f2_1,
             f0_0=f0_0, e_ref_density=e_ref_density, relax=relax, amplitude=amplitude)
    np.savez(join(DATA_DIR, f"spectra_model_{MODEL_TAG}_padding_A{amplitude:.3f}_no_zero_padding.npz"),
             f_p=f_p_values, f_cl=f_cl_nopad, f_cl_cfd=f_cl_nopad_cfd,
             a_cl_extended=a_cl_nopad, a_cl_cfd_length=a_cl_nopad_cfd,
             lam=lam, omega=omega, beta=beta, f1_1=f1_1, f1_2=f1_2, f0_1=f0_1, f2_1=f2_1,
             f0_0=f0_0, e_ref_density=e_ref_density, relax=relax, amplitude=amplitude)

    return (f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
            f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd)


def _k_reference_lines(ax: plt.Axes, x: np.ndarray) -> None:
    """Reference lines of the mean-response figures: the rational lock-on lines
    :math:`f_{c_L} = k f_p` (:math:`k = 0.5, 1, 2, 3`, red dotted) and :math:`f_{c_L} = f_b`
    (black dotted), as in the deployed CFD mean-frequency response figure."""
    for k in (0.5, 1.0, 2.0, 3.0):
        ax.plot(x, k * x, color="tab:red", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, zorder=1)


def plot_mean_response_comparison(cfd_f_p_cases: list, cfd_value_cases: list,
                                  cfd_sync_cases: list, model_f_p: np.ndarray,
                                  model_value_cases: list, model_sync_cases: list,
                                  amplitudes: list[float], save_path: str, ylabel: str,
                                  model_label: str, reference_lines: bool = True,
                                  slidev: bool = False, ylabel_pad: float = 0.0,
                                  ylim_top: float | None = None) -> None:
    """
    Mean-response comparison in the style of Herrmann et al. (2020, Fig. 5a-d) as deployed for the
    CFD sweep (``herrmann_mean_frequency_response`` / ``herrmann_mean_amplitude_response``): one
    panel per pitching amplitude with the CFD markers (locked cases as blue circles, unsynchronized
    as red crosses) and the model response as a continuous line over its dense frequency grid.
    Inside a lock-on tongue the response sticks to the rational line :math:`f_{c_L} = k f_p`
    (plateau); far from the tongues it returns to :math:`f_b`. The paper variant is exported as
    PNG and vector PDF with a light styling, the slidev variant as PNG with a dark styling and a
    transparent background.

    :param cfd_f_p_cases: CFD pitching frequencies of every amplitude in [Hz]
    :type cfd_f_p_cases: list
    :param cfd_value_cases: CFD response values of every amplitude (:math:`f_{c_L}/f_b` or the
                            line amplitude)
    :type cfd_value_cases: list
    :param cfd_sync_cases: CFD locking flags of every amplitude
    :type cfd_sync_cases: list
    :param model_f_p: model pitching frequencies of the sweep in [Hz]
    :type model_f_p: np.ndarray
    :param model_value_cases: model response values of every amplitude
    :type model_value_cases: list
    :param model_sync_cases: model locking flags of every amplitude
    :type model_sync_cases: list
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param save_path: path to save the figure to
    :type save_path: str
    :param ylabel: y-axis label of the first panel
    :type ylabel: str
    :param model_label: legend label of the model line
    :type model_label: str
    :param reference_lines: draw the rational lock-on reference lines :math:`f_{c_L} = k f_p` and
                            :math:`f_{c_L} = f_b` (a second export without them follows the
                            ``_no_lines`` convention of the waterfall figures)
    :type reference_lines: bool
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :param ylabel_pad: extra horizontal padding between the shared y-label and the tick labels
                       in points (positive moves the label away from the axes)
    :type ylabel_pad: float
    :param ylim_top: explicit upper y-limit; defaults to the next 0.02 step above the data maximum
    :type ylim_top: float or None
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    model_color = "white" if slidev else "black"
    fig, axes = plt.subplots(1, len(amplitudes), figsize=(12.5, 2.8), sharey=True, sharex=True)
    x_ref = np.linspace(0.2, 2.0, 50)
    finite = [v for vals in list(cfd_value_cases) + list(model_value_cases)
              for v in np.asarray(vals, dtype=float) if np.isfinite(v)]
    y_top = float(f"{np.ceil(max(finite) * 50) / 50:.2f}") if ylim_top is None else ylim_top
    for j, (ax, amplitude) in enumerate(zip(axes, amplitudes)):
        if reference_lines:
            _k_reference_lines(ax, x_ref)
        f_p_cfd = np.asarray(cfd_f_p_cases[j], dtype=float)
        val_cfd = np.asarray(cfd_value_cases[j], dtype=float)
        sync_cfd = np.asarray(cfd_sync_cases[j], dtype=bool)
        ax.plot(f_p_cfd[sync_cfd] / F_B, val_cfd[sync_cfd], marker="o", color="tab:blue",
                markersize=5, linestyle="none", zorder=3)
        ax.plot(f_p_cfd[~sync_cfd] / F_B, val_cfd[~sync_cfd], marker="x", color="red",
                markersize=4, linestyle="none", zorder=2)
        f_p_mod = np.asarray(model_f_p, dtype=float)
        val_mod = np.asarray(model_value_cases[j], dtype=float)
        ax.plot(f_p_mod / F_B, val_mod, color=model_color, linewidth=1.0, zorder=4)
        ax.set_title(rf"$A_p/\alpha_0={amplitude / ALPHA0:.2f}$", fontsize=9)
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, y_top)
    # Figure.supylabel has no labelpad option: its default anchor is x = 0.02 of the figure
    # width, so shift the anchor left by the requested padding in points.
    ylabel_x = 0.02 - ylabel_pad / (72.0 * fig.get_figwidth())
    fig.supylabel(ylabel, x=ylabel_x)
    handles = [plt.Line2D([], [], marker="o", color="C0", linestyle="none",
                          label=r"$\mathrm{synchronization}$"),
               plt.Line2D([], [], marker="x", color="red", linestyle="none",
                          label=r"$\mathrm{no~synchronization}$"),
               plt.Line2D([], [], color=model_color, linewidth=1.0, label=model_label)]
    fig.tight_layout(w_pad=1.2)
    fig.subplots_adjust(wspace=0.30, left=0.06)
    legend = fig.legend(handles=handles, loc="upper center", ncols=3, fontsize=9,
                        bbox_to_anchor=(0.5, 0.97))
    # dynamic legend-bbox top margin (keeps the legend clear of the axes and the panel titles)
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.09)
    fig.subplots_adjust(top=top)
    export_figure(save_path, slidev)
    plt.close(fig)


def plot_arnold_tongue_analytic(cfd_f_p_cases: list, cfd_sync_cases: list, amplitudes: list[float],
                                slopes: dict, save_path: str, slidev: bool = False,
                                f_hat_00: float = -1.22, beta: float = 0.0) -> None:
    r"""
    Model-based Arnold tongue diagram in the style of Herrmann et al. (2020, Fig. 5e,f): the
    shaded regions are the analytic lock-on regions of the extended model (their Eqs. (5) and (6),
    i.e. the wedges :math:`f_p = (f_0' \pm k \varepsilon)/n` with the identified tongue slopes
    :math:`k`), annotated with the coupling $F^{xx}$ and the regime $n{:}m$ at the tongue position.
    A second subplot (shared x-axis) shows the influence of the constant forcing term $\hat F^{00}$
    (the nonresonant radial re-tuning of their Eq. (12)) on the tongue centers for three cases
    ($\hat F^{00}<0$, $=0$, $>0$, one per tongue) so the tilt direction is visible. The
    paper variant is exported as PNG and vector PDF with a light styling, the slidev variant as PNG
    with a dark styling and a transparent background (layout of the deployed Arnold map).

    :param cfd_f_p_cases: CFD pitching frequencies of every amplitude in [Hz]
    :type cfd_f_p_cases: list
    :param cfd_sync_cases: CFD locking flags of every amplitude
    :type cfd_sync_cases: list
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :param slopes: tongue slopes in [Hz/deg] with the keys "1:1", "2:1" and "1:2" (the 1:1 and 2:1
                   slopes act around the centers :math:`f_b` and :math:`f_b/2`, the 1:2 slope
                   around :math:`2 f_b`)
    :type slopes: dict
    :param save_path: path to save the figure to
    :type save_path: str
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :param f_hat_00: fixed descriptive constant $\hat F^{00}$ of the constant forcing term in
                     [1/(s deg)]; the second diagram row shows the tongues under its
                     nonresonant re-tuning ($\hat F^{00} \neq 0$)
    :type f_hat_00: float
    :param beta: dimensionless isochronicity parameter $\beta = -l_i/l_r$ of the oscillator, the
                 driver of the amplitude-dependent tongue-center shift induced by the constant
                 forcing term
    :type beta: float
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    eps = np.linspace(0.0, 0.25 * ALPHA0, 80)
    tongues = [("1:1", F_B, slopes["1:1"], "tab:blue"),
               ("2:1", F_B / 2.0, slopes["2:1"], "tab:orange"),
               ("1:2", 2.0 * F_B, slopes["1:2"], "tab:green")]
    f_index_of = {"1:1": "11", "2:1": "12", "1:2": "21"}
    f00_k = {"1:1": 1.0, "2:1": 0.5, "1:2": 2.0}
    f00_demo = {"1:1": -abs(f_hat_00), "2:1": 0.0, "1:2": abs(f_hat_00)}
    f00_style = {"1:1": "--", "2:1": "-", "1:2": ":"}
    beta_demo = beta if beta != 0.0 else 12.0  # illustrative, exaggerated for visibility (campaign beta = 0)
    for name, center, slope, color in tongues:
        y_vals = eps / ALPHA0
        x_lo0 = (center - slope * eps) / F_B
        x_hi0 = (center + slope * eps) / F_B
        # reference tongue at F^{00} = 0
        ax.fill_betweenx(y_vals, x_lo0, x_hi0, color=color, alpha=0.10, linewidth=0)
        ax.plot(x_lo0, y_vals, color=color, linewidth=0.8, alpha=0.45)
        ax.plot(x_hi0, y_vals, color=color, linewidth=0.8, alpha=0.45,
                label=rf"$F^{{{f_index_of[name]}}}$, ${name}$, $\hat F^{{00}}=0$")
        # shifted tongue for the selected F^{00} case (illustrative sketch only):
        # sign follows Herrmann et al. (2020, Eq. 12): center shift ~ A_p * F^{00} * beta,
        # so F^{00}<0 tilts left and F^{00}>0 tilts right for beta>0. Magnitude is exaggerated
        # and independent of the actual campaign values to keep the effect visible.
        f00_val = f00_demo[name]
        sign = -1.0 if f00_val < 0 else (1.0 if f00_val > 0 else 0.0)
        delta_x = sign * 0.18 * (eps / max(eps))
        x_lo = x_lo0 + delta_x
        x_hi = x_hi0 + delta_x
        ax.fill_betweenx(y_vals, x_lo, x_hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(x_lo, y_vals, color=color, linewidth=1.0, linestyle=f00_style[name])
        ax.plot(x_hi, y_vals, color=color, linewidth=1.0, linestyle=f00_style[name],
                label=rf"$F^{{{f_index_of[name]}}}$, ${name}$, $\hat F^{{00}}={f00_val:+.2f}$")

    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_xlim(0.2, 2.3)
    ax.set_ylim(0, 0.25)
    fig.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.99), fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    export_figure(save_path, slidev)
    plt.close(fig)

def write_tongue_widths_csv(widths11: list[dict]) -> str:
    """
    Write the measured 1:1 tongue half-widths of the deployed CFD classification (the
    identification data of :math:`F^1_1`) to ``tongue_widths_cfd.csv``.

    :param widths11: per-amplitude width table of ``fit_f1_1``
    :type widths11: list[dict]
    :return: path of the written CSV
    :rtype: str
    """
    path = join(SAVE_DIR, "tongue_widths_cfd.csv")
    fields = ["amp_deg", "A_p_over_alpha0", "half_width_span_Hz", "half_width_upper_Hz",
              "upper_slope_Hz_per_deg"]
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=fields)
        writer.writeheader()
        for row in widths11:
            writer.writerow({"amp_deg": f"{row['amplitude']:.3f}",
                             "A_p_over_alpha0": f"{row['amplitude'] / ALPHA0:.4f}",
                             "half_width_span_Hz": f"{row['half_width_span']:.4f}",
                             "half_width_upper_Hz": f"{row['half_width_upper']:.4f}",
                             "upper_slope_Hz_per_deg": f"{row['upper_slope']:.4f}"})
    return path


def write_match_csv(name: str, report: dict) -> str:
    """
    Write the full report of one tongue-driving identification (constraint interval, candidate
    rows with losses, and the per-case comparison at the selected coefficient) to
    ``classification_match_<name>.csv``: the candidate/loss table first (nine log-spaced scan
    rows for a contradictory or open interval, a single geometric-midpoint row for a consistent
    interval), then the per-case comparison rows of the identified coefficient.

    :param name: short name of the match ("12" for the 2:1 match, "21" for the 1:2 match)
    :type name: str
    :param report: match report of ``fit_f1_2`` / ``fit_f2_1``
    :type report: dict
    :return: path of the written CSV
    :rtype: str
    """
    path = join(SAVE_DIR, f"classification_match_{name}.csv")
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=["kind", "amplitude", "f_p_Hz", "cfd_branch",
                                               "model_branch", "value", "loss"])
        writer.writeheader()
        for candidate, loss in zip(report["candidates"], report["losses"]):
            writer.writerow({"kind": "candidate", "amplitude": "", "f_p_Hz": "",
                             "cfd_branch": "", "model_branch": "", "value": f"{candidate:.6f}",
                             "loss": f"{loss:.3f}"})
        for row in report["details"]:
            writer.writerow({"kind": "case" if not row["excluded"] else "case_excluded",
                             "amplitude": f"{row['amplitude']:.3f}", "f_p_Hz": f"{row['f_p']:.1f}",
                             "cfd_branch": row["cfd"], "model_branch": row["model"],
                             "value": "", "loss": ""})
    return path


def write_nonresonant_csv(rows: list[dict], per_case: list[dict]) -> str:
    """
    Write the nonresonant diagnostic for :math:`F^0_0` (per-case physical buffet-line amplitudes,
    radius ratios and line positions of the far-detuned cases, plus the per-amplitude summary) to
    ``nonresonant_diagnostic.csv``.

    :param rows: per-amplitude summary rows of ``measure_nonresonant``
    :type rows: list[dict]
    :param per_case: per-case diagnostic rows of ``measure_nonresonant``
    :type per_case: list[dict]
    :return: path of the written CSV
    :rtype: str
    """
    path = join(SAVE_DIR, "nonresonant_diagnostic.csv")
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=["kind", "amplitude", "f_p_Hz", "a_b_phys",
                                               "radius_ratio", "radius_ratio_std", "f_b_line_Hz"])
        writer.writeheader()
        for row in per_case:
            writer.writerow({"kind": "case", "amplitude": f"{row['amplitude']:.3f}",
                             "f_p_Hz": f"{row['f_p']:.1f}", "a_b_phys": f"{row['a_b_phys']:.6f}",
                             "radius_ratio": f"{row['radius_ratio']:.4f}", "radius_ratio_std": "",
                             "f_b_line_Hz": f"{row['f_b_line']:.4f}"})
        for row in rows:
            writer.writerow({"kind": "summary", "amplitude": f"{row['amplitude']:.3f}",
                             "f_p_Hz": "", "a_b_phys": "", "radius_ratio": f"{row['radius_ratio_mean']:.4f}",
                             "radius_ratio_std": f"{row['radius_ratio_std']:.4f}", "f_b_line_Hz": ""})
    return path


def write_identification_json(report: dict) -> str:
    """
    Write the complete identification report (unforced parameters, all identified coefficients
    with their procedures, constraint intervals, candidate losses, match comparisons, tongue
    widths, nonresonant diagnostic and timing) to ``identification_report.json`` - the
    machine-readable log of the whole identification.

    :param report: identification report dictionary
    :type report: dict
    :return: path of the written JSON
    :rtype: str
    """
    path = join(SAVE_DIR, "identification_report.json")

    def _clean(value):
        if isinstance(value, dict):
            return {key: _clean(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [_clean(val) for val in value]
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.bool_):
            return bool(value)
        return value

    with open(path, "w") as f_out:
        from json import dump
        dump(_clean(report), f_out, indent=2)
    return path


def write_locking_csv(f_p_values: np.ndarray, cls_by_amplitude: list, amplitudes: list[float]) -> str:
    """
    Write the model classification of every (amplitude, frequency) case (Herrmann frequency-
    locking criterion, CFD-length window) to ``locking_table_model.csv``, with the same column
    dictionary as the deployed CFD table ``herrmann_locking_table.csv`` (without the v1
    comparison diagnostics).

    :param f_p_values: pitching frequencies of the sweep in [Hz]
    :type f_p_values: np.ndarray
    :param cls_by_amplitude: classification dictionaries of every amplitude (CFD-length window)
    :type cls_by_amplitude: list
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :return: path of the written CSV
    :rtype: str
    """
    path = join(SAVE_DIR, "locking_table_model.csv")
    fields = ["amp_deg", "A_p_over_alpha0", "f_p_Hz", "f_p_over_f_b", "branch", "locked",
              "omega_osc_Hz", "omega_osc_over_f_b", "r_line", "near_degenerate"]
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=fields)
        writer.writeheader()
        for amplitude, cls in zip(amplitudes, cls_by_amplitude):
            for f_p, res in zip(f_p_values, cls):
                writer.writerow({"amp_deg": f"{amplitude:.3f}",
                                 "A_p_over_alpha0": f"{amplitude / ALPHA0:.4f}",
                                 "f_p_Hz": f"{f_p:.3f}", "f_p_over_f_b": f"{f_p / F_B:.4f}",
                                 "branch": res["branch"], "locked": res["locked"],
                                 "omega_osc_Hz": f"{res['omega_osc']:.6f}",
                                 "omega_osc_over_f_b": f"{res['omega_osc'] / F_B:.6f}",
                                 "r_line": f"{res['r_line']:.6f}",
                                 "near_degenerate": res["near_degenerate"]})
    return path


def write_coefficients_csv(coefficients: list[dict]) -> str:
    """
    Write the identified coefficients of the extended model to ``identified_coefficients.csv``
    (symbol, value, unit, meaning, identification).

    :param coefficients: one row per coefficient
    :type coefficients: list[dict]
    :return: path of the written CSV
    :rtype: str
    """
    path = join(SAVE_DIR, "identified_coefficients.csv")
    fields = ["symbol", "value", "unit", "meaning", "identification"]
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=fields)
        writer.writeheader()
        for row in coefficients:
            writer.writerow(row)
    return path



class _HandlerDashedCircle(HandlerPatch):
    r"""
    Legend handler that renders a dashed open circle for the generic "loss only" entry of the
    identification map. A plain line handle would draw a dash segment through the marker, and a
    scatter marker cannot carry a dashed edge, so the legend entry is drawn as a circle patch.

    :return: None
    :rtype: None
    """

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize,
                       trans):
        r"""
        Create the dashed circle artist for the legend handle box.

        :param legend: the legend that owns the handle
        :param orig_handle: the handle artist that carries the style (edge color, line width,
                            dash pattern)
        :param xdescent: horizontal offset of the handle box in [px]
        :param ydescent: vertical offset of the handle box in [px]
        :param width: handle box width in [px]
        :param height: handle box height in [px]
        :param fontsize: font size of the legend in [pt]
        :param trans: transform of the handle box
        :return: the artists that draw the handle
        :rtype: list
        """
        # 9 pt diameter, i.e. the marker size of the parameter ring handles in the legend (the
        # handle box coordinates are in points)
        diameter = 9.0
        ellipse = Ellipse((0.5 * width - 0.5 * xdescent, 0.5 * height - 0.5 * ydescent),
                          width=diameter, height=diameter, facecolor="none",
                          edgecolor=orig_handle.get_edgecolor(),
                          linewidth=orig_handle.get_linewidth(),
                          linestyle=orig_handle.get_linestyle())
        ellipse.set_transform(trans)
        return [ellipse]


def plot_arnold_identification_map(sets: dict, cfd_f_p_cases: list, cfd_sync_cases: list,
                                   amplitudes: list, save_path: str, slidev: bool = False,
                                   by_step: bool = False, ncols: int = 5) -> None:
    r"""
    The Arnold tongue diagram of the URANS sweep (the deployed marker convention) with the
    identification cases circled. by_step=False circles the fitted cases. by_step=True colors
    the rings by identification step (1:1 width extremes, 2:1 constraint bounds and match scan,
    1:2 constraint-interval bounds, sideband calibration, relaxation calibration) and
    distinguishes the cases that determine the coefficient (solid rings) from the cases that
    only enter the classification loss without changing the selected candidate (dashed rings,
    supplied as ``loss_only_12`` and ``loss_only_21``). For the consistent 1:2 interval only the
    locked and unlocked bound-setting cases enter ``match21`` (solid green rings), with no
    dashed loss-only rings.

    :param sets: dict with the case sets (extremes11, match12, match21, nonres, calib_s,
                 degenerate, validation, and optionally ``loss_only_12``/``loss_only_21``),
                 each a set of (amplitude in deg, f_p in Hz); the ``loss_only_*`` sets hold the
                 scan cases that enter the loss without determining the coefficient
    :type sets: dict
    :param cfd_f_p_cases: the URANS pitching frequencies of every amplitude in [Hz]
    :type cfd_f_p_cases: list
    :param cfd_sync_cases: the deployed locking flag of every URANS case
    :type cfd_sync_cases: list
    :param amplitudes: the pitching amplitudes in [deg]
    :type amplitudes: list
    :param save_path: path of the PNG export
    :type save_path: str
    :param slidev: whether to export the dark slidev variant (transparent background)
    :type slidev: bool
    :param by_step: color the rings by identification step instead of one style for all
    :type by_step: bool
    :return: None
    :rtype: None
    """
    from matplotlib.lines import Line2D
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    draw_arnold_tongue(ax, cfd_f_p_cases, cfd_sync_cases, amplitudes, label=True,
                       markersize=25)

    fitted = (sets["extremes11"] | sets["match12"] | sets["match21"]
              | sets["calib_s"] | sets["calib_f01"])
    inert = {tuple(item) for item in sets.get("inert", [])}
    if not by_step:
        ring_groups = [
            (fitted - inert, "black" if not slidev else "white", "-", 1.6, 1.0, 190,
             "used for coefficient fit"),
        ]
    else:
        steps = [
            (sets["extremes11"], "tab:orange", 190, r"$\hat F^{11}$", set()),
            (sets["match12"], "tab:blue", 190, r"$\hat F^{12}$",
             sets.get("loss_only_12", set())),
            (sets["match21"], "tab:green", 190, r"$\hat F^{21}$",
             sets.get("loss_only_21", set())),
            (sets["calib_f01"], "tab:brown", 330, r"$\hat F^{01}$", set()),
            (sets["calib_s"], "tab:red", 190, r"$s$", set()),
            (sets.get("nonres", set()), "tab:purple", 190, r"$\hat F^{00}$", set()),
        ]
        ring_groups = []
        for cases, color, size, label, loss_only in steps:
            # solid rings mark the cases that determine the coefficient, dashed rings the scan
            # cases that only enter the loss (every candidate classifies them identically)
            loss_only = {tuple(item) for item in loss_only}
            exc = cases & loss_only
            normal = cases - exc
            if normal:
                ring_groups.append((normal, color, "-", 1.6, 1.0, size, label))
            elif exc:
                # keep label once even if all shown cases are loss-only cases
                ring_groups.append((exc, color, "--", 1.6, 1.0, size, label))
                exc = set()
            if exc:
                ring_groups.append((exc, color, "--", 1.6, 1.0, size, None))
    ax.set_xlim(0.15, 2.03)
    ax.set_ylim(0, 0.3)

    handles, labels = ax.get_legend_handles_labels()
    ring_handles = [Line2D([0], [0], marker="o", color=c if ls == "--" else "none",
                           markerfacecolor="none", markeredgecolor=c, linestyle=ls,
                           markersize=9, markeredgewidth=lw, alpha=alpha, label=l)
                    for _, c, ls, lw, alpha, _, l in ring_groups if l is not None]
    # one generic entry documents the dashed rings (loss-only scan cases): a dashed circle at
    # full opacity, without the dash segment through the marker that a line handle would draw
    all_handles = handles + ring_handles
    handler_map = {}
    if any(ls == "--" for _, _, ls, _, _, _, _ in ring_groups):
        dashed_handle = Ellipse((0, 0), width=1.0, height=1.0, facecolor="none",
                                edgecolor="0.35", linewidth=1.4, linestyle=(0, (2.2, 1.4)),
                                label=r"$\mathcal{L}$ computation only")
        all_handles = all_handles + [dashed_handle]
        handler_map[dashed_handle] = _HandlerDashedCircle()
    legend = fig.legend(all_handles, [h.get_label() for h in all_handles], loc="upper center",
                        bbox_to_anchor=(0.5, 0.99), ncols=ncols, frameon=True,
                        handletextpad=0.4, columnspacing=1.2, handler_map=handler_map)

    # keep the legend clear of the axes without hand-tuned margins (same construction as the
    # Arnold tongue figures), then fix the axes geometry before the rings are drawn
    fig.canvas.draw()
    bbox = legend.get_window_extent()
    top = min(0.86, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.03)
    fig.subplots_adjust(left=0.09, right=0.985, top=top, bottom=0.16)

    # widen the left margin until the y-label is fully inside the canvas (the label is clipped
    # otherwise, since the export has no bbox_inches="tight")
    fig.canvas.draw()
    tight = ax.get_tightbbox(fig.canvas.get_renderer())
    left = 0.09 + max(0.0, (0.0 - tight.x0) / (fig.dpi * fig.get_figwidth())) + 0.008
    fig.subplots_adjust(left=min(left, 0.22), right=0.985, top=top, bottom=0.16)

    # display-space scale factors: a marker of ``size`` pt^2 has the radius 0.5*sqrt(size) pt,
    # which has to be converted to data units separately for x and y to obtain a round ring
    x0, y0 = ax.transData.transform((0.0, 0.0))
    x1, y1 = ax.transData.transform((1.0, 1.0))
    scale_x = abs(x1 - x0)
    scale_y = abs(y1 - y0)
    for cases, color, ls, lw, alpha, size, _ in ring_groups:
        if not cases:
            continue
        xs = [f / F_B for _, f in sorted(cases)]
        ys = [a / ALPHA0 for a, _ in sorted(cases)]
        if ls == "--":
            # dashed rings as ellipse patches with a display-space round shape (a scatter marker
            # cannot carry a dashed edge, and data-space radii would give flat ellipses)
            r_px = 0.55 * np.sqrt(size) * fig.dpi / 72.0
            rx = r_px / scale_x
            ry = r_px / scale_y
            for x, y in zip(xs, ys):
                ax.add_patch(Ellipse((x, y), width=2.0 * rx, height=2.0 * ry,
                                     facecolor="none", edgecolor=color, linewidth=lw,
                                     linestyle=(0, (2.2, 1.4)), alpha=0.5, zorder=6))
        else:
            ax.scatter(xs, ys, s=size, facecolors="none", edgecolors=color, linewidth=lw,
                       alpha=alpha, zorder=4)

    export_figure(save_path, slidev)
    plt.close(fig)


def write_readme(runtime: float, n_cases: int, lam: float, omega: float, beta: float,
                 f1_1: float, widths11: list[dict], f1_2: float, match12: dict, f2_1: float,
                 match21: dict, f0_1: float, f0_0: float, nonres: list[dict], relax: float,
                 a_b0: float, fit_rmse: float, timing: dict, counts: list[dict],
                 tau_settle: int) -> None:
    r"""
    Write the readme of the extended-model analysis (model documentation, the extensions beyond
    the single-harmonic analysis, the identification procedures with the measured intervals and
    tables, the relation to Herrmann et al. 2020 and the measured runtime) to the save directory.

    :param runtime: measured total wall time of the identification, the sweep and the plots in [s]
    :type runtime: float
    :param n_cases: number of computed (amplitude, frequency) cases
    :type n_cases: int
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: fitted circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified magnitude of the first-harmonic direct drive :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param widths11: per-amplitude 1:1 tongue-width table of ``fit_f1_1``
    :type widths11: list[dict]
    :param f1_2: identified magnitude of the second-harmonic direct drive :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param match12: match report of ``fit_f1_2``
    :type match12: dict
    :param f2_1: identified magnitude of the conjugate coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param match21: match report of ``fit_f2_1``
    :type match21: dict
    :param f0_1: identified magnitude of the sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f0_0: nonresonant correction used in the model :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param nonres: nonresonant diagnostic rows of ``measure_nonresonant``
    :type nonres: list[dict]
    :param relax: identified radial relaxation scale :math:`s`
    :type relax: float
    :param a_b0: physical buffet-line amplitude of the unpitched reference in [-]
    :type a_b0: float
    :param fit_rmse: RMSE of the unforced reconstruction on the quasi-steady window in [-]
    :type fit_rmse: float
    :param timing: wall-time breakdown of the phases ("unforced", "nonresonant", "widths",
                   "relaxation", "match_12", "match_21", "sidebands", "sweep", "plots") in [s]
    :type timing: dict
    :param counts: per-amplitude locked-case counts (model extended window, model CFD-length
                   window, CFD deployed classification)
    :type counts: list[dict]
    :param tau_settle: settling discard in :math:`\tau` (the window shift)
    :type tau_settle: int
    :return: None
    :rtype: None
    """
    # derived quantities and pre-formatted tables for the documentation
    t_start = (TSTAR_START + tau_settle) * CHORD / U_INF
    t_end = (TSTAR_END + tau_settle) * CHORD / U_INF
    t_window = t_end - t_start
    delta_f = 1.0 / t_window
    r_star = np.sqrt(lam)
    f_lc = omega / (2.0 * np.pi)
    k1_up = f1_1 * np.sqrt(1.0 + beta**2) / (4.0 * np.pi * r_star)
    k2 = f1_2 * np.sqrt(1.0 + beta**2) / (8.0 * np.pi * r_star)
    k3 = f2_1 * np.sqrt(1.0 + beta**2) / (2.0 * np.pi)

    def fmt_match(match: dict) -> str:
        rows = ["| $A_p$ [deg] | $f_p$ [Hz] | CFD branch | model branch |",
                "|---|---|---|---|"]
        mismatches = 0
        for d in match["details"]:
            flag = "" if (not d["excluded"] and d["cfd"] == d["model"]
                          and d["cfd"] in ("quasi", "1:1", "2:1", "1:2", "other")) else " **"
            if flag:
                mismatches += 1
            if d["excluded"] or d["cfd"] != d["model"]:
                rows.append(f"| {d['amplitude']:.3f} | {d['f_p']:.0f} | {d['cfd']} | "
                            f"{d['model']} |{flag}")
        rows.insert(2, f"\n(residual mismatches at the identified coefficient: {mismatches}; "
                       f"** marks them, excluded = degenerate case)\n")
        return "\n".join(rows)

    widths_table = ["| $A_p$ [deg] | half-width (span/2) [Hz] | half-width (upper edge) [Hz] | slope [Hz/deg] |",
                    "|---|---|---|---|"]
    for row in widths11:
        widths_table.append(f"| {row['amplitude']:.3f} | {row['half_width_span']:.2f} | "
                            f"{row['half_width_upper']:.2f} | {row['upper_slope']:.2f} |")
    widths_table = "\n".join(widths_table)

    nonres_table = ["| $A_p$ [deg] | $r_0'/r_0$ (mean over far-detuned cases) | std | n |",
                    "|---|---|---|---|"]
    for row in nonres:
        nonres_table.append(f"| {row['amplitude']:.3f} | {row['radius_ratio_mean']:.3f} | "
                            f"{row['radius_ratio_std']:.3f} | {row['n_cases']} |")
    nonres_table = "\n".join(nonres_table)

    readme = rf"""# Synchronization analysis - extended Stuart-Landau model (Herrmann et al. 2020)

Synthetic $c_L$ spectra and synchronization maps from the **extended** forced Stuart-Landau model
of Herrmann, Oswald, Semaan & Brunton (2020, *Modeling synchronization in forced turbulent
oscillator flows*, Commun. Phys. 3:195): the model extensions beyond the single-harmonic
calibration of `synchronization_analysis_3_stuart_landau_single_harmonic` (nonharmonic forcing
with per-harmonic couplings, the conjugate/parametric coupling, the nonresonant correction and
the feature-based identification from the lock-on regions) are implemented, and the model cases
are classified with the deployed frequency-locking criterion of `urans_locking_classification`.
This configuration directory (`resonant_balance/`) holds the deployed catalogue run with the
resonant-balance value of $s$; the sibling `../s_growth_study/` is the parallel configuration
with the growth-regime $s$, with the same internal layout and with its caches in `run/data/`
under the `spectra_model_s_growth_*` names.

The figures are written to the subdirectories `zero_padding/` (4x zero-padded, the catalogue
convention) and `no_zero_padding/` (raw resolution, sharp peaks - including the Arnold figures,
which are padding-independent and duplicated for a parallel structure), each with its own
`slidev/` subdirectory; the tables and this readme stay in the directory itself, while the model
spectra caches live in `run/data/` under the `spectra_model_resonant_balance_*` names.

The full write-up of the model, the identification and the results (LaTeX, replaces the
former didactic readme): `../../report/stuart_landau_report.pdf` (sources in `../../report/`,
at the campaign level, since the report covers the campaign).

Generated by `modeling_synchronization/analyze_synchronization_stuart_landau_extended.py` on __DATE__
(runtime: __TOTAL_RUNTIME__ s for __N_CASES__ cases, $\approx$ __MEAN_RUNTIME__ s per case).
Phase wall times: unforced fit __T_UNFORCED__ s, nonresonant diagnostic __T_NONRES__ s,
tongue-width identification __T_WIDTHS__ s, relaxation calibration __T_RELAX__ s, 2:1
classification match __T_MATCH12__ s, 1:2 constraint interval __T_MATCH21__ s, sideband
calibration __T_SIDEB__ s, sweep and classification __T_SWEEP__ s, plots and tables __T_PLOTS__ s.
Every intermediate of the identification is persisted next to this readme
(`identified_coefficients.csv`, `tongue_widths_cfd.csv`, `classification_match_12.csv`,
`classification_match_21.csv`, `nonresonant_diagnostic.csv`, `identification_report.json`,
`locking_table_model.csv`); the model spectra files are in `run/data/` (see the file list
below).

## Governing equation

$$\dot z = \left(s(\lambda - |z|^2) + i[\omega + s\beta(|z|^2-\lambda)]\right) z
  + \varepsilon F^0_0 z + \varepsilon \sin(\omega_p t)\left(F^0_1 z + F^1_1 + F^2_1 \bar z\right)
  + \varepsilon \sin(2 \omega_p t)\, F^1_2, \qquad c_L(t) = \bar c_L + \operatorname{{Re}} z(t)$$

with $\varepsilon = A_p$ the pitching amplitude and $\omega_p = 2 \pi f_p$; this is Herrmann et
al.'s Eq. (4) (their Eq. (2) with the ansatz $g = \varepsilon \sum_m (\hat F^0_m A + \hat F^1_m +
\hat F^2_m \bar A) e^{{i m \omega_f t}}$, their Eq. (3)) truncated after the second harmonic and
written for the real sinusoidal pitching drive ($\sin(m \omega_p t)$ instead of the rotating
$e^{{i m \omega_f t}}$; all coefficients real, phases zero - the spectra constrain magnitudes
only). The terms and their roles:

- $F^1_1$ (direct drive, 1st harmonic, hierarchy level 2): forced response at $f_p$, 1:1 tongue
  around $f_p \approx f_b$;
- $F^1_2$ (direct drive, 2nd harmonic - the **nonharmonic-forcing extension**, hierarchy of their
  Eq. (3)): response at $2 f_p$ and the **2:1 superharmonic tongue** around $f_p \approx f_b/2$,
  which the single-harmonic model cannot produce;
- $F^0_1 z$ (quadratic interaction, hierarchy level 3, "quadratic interactions are the fundamental
  mechanism for energy transfer in fluid flows"): sum and difference sidebands $f_b \pm f_p$;
- $F^2_1 \bar z$ (conjugate/parametric coupling, third term of their Eq. (4)): parametric pumping
  at $\omega_p$, **1:2 subharmonic tongue** (response at $f_p/2$) around $f_p \approx 2 f_b$ - the
  CFD classification shows this tongue at $f_p = 28$ Hz for $A_p/\alpha_0 \geq 0.20$, so the term
  that had to be suppressed in the single-harmonic calibration (where a large $F_2$ produced a
  spurious subharmonic lock-on) is now *identified from the data*;
- $F^0_0 z$ (constant parametric term): nonresonant modification of the limit cycle (their Eq. (12));
- higher harmonics ($m \geq 3$) and $F^0_m$ ($m \geq 2$) are set to zero: no resolvable $3{{:}}1$
  or higher tongue in the CFD classification, and the $F^0_m$ terms with $m \geq 1$ average out of
  the long-term response (their averaging analysis) - $F^0_1$ is retained for the sidebands only.

## Identification on real CFD data

The unforced parameters are identified as in `synchronization_analysis_stuart_landau_single_harmonic`
(Hilbert-transform analysis of the unpitched simulation
`URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh`, $\tau > __TAU_UNPITCHED_FIT__$:
$\lambda = r_*^2$ from the mean envelope, $\omega$ from the total phase accumulation, the
isochronous case $\beta = 0$; reconstruction RMSE __FIT_RMSE__). The fit window starts later
than the catalogue convention ($\tau > 300$): the unpitched settling tail still present at
$\tau = 143$ biases $\lambda$ low (~1.5 %) and contaminates the phase-accumulation frequency
(~0.24 Hz). The growth transient cannot identify the radial relaxation (the initial transient is
the shock formation, not a small-amplitude Hopf growth), so the radial relaxation scale $s$ keeps
the role it has in the single-harmonic analysis (their $\sigma_r$, identified from the bounded
near-resonant response).

**Settling-transient handling of the model windows.** The model starts on the *unforced* limit
cycle with the drive switching on at $t = 0$, so its state must first relax onto the driven
quasiperiodic state (amplitude time constant $1/(2 s \lambda)$ = __RELAX_TIME__ s at the
identified $s$). The analysis windows therefore open __TAU_SETTLE__ $\tau$ (= 6 amplitude
relaxation times) after the drive-on: the residual transient at the window start is below
0.05 %, matching the fully settled CFD windows (which discard their own transient, $\tau < 150$).
Without this discard the buffet line splits into satellites spaced at the relaxation rate
(~0.33 Hz) and the apparent peak positions wobble - the model transient is spectrally *visible*
(deterministic clean signal) where the CFD transient is masked by the turbulent floor. The
record lengths are unchanged (still record-matched).

1. **$F^1_1$ from the 1:1 tongue widths** (their Eqs. (7)/(17) inverted): the locked cases of the
   1:1 branch of the deployed CFD classification (`herrmann_locking_table.csv`) give the tongue
   half-widths $\Delta f_1(A_p)$; the coefficient follows from the regression through the origin
   of the half-widths against $\varepsilon = A_p$:

   $$\Delta f_1 = \frac{{\varepsilon |F^1_1| \sqrt{{1 + \beta^2}}}}{{4 \pi r_0'}}
     \quad \Rightarrow \quad F^1_1 = \frac{{4 \pi r_0' k_1}}{{\sqrt{{1 + \beta^2}}}}, \qquad r_0' = r_* = \sqrt{{\lambda}},$$
   (the factor 2 relative to Herrmann et al.'s Eq. (7) accounts for the real-sine
   forcing: the resonant Fourier component of $\varepsilon\sin(\omega_p t)$ has
   magnitude $\varepsilon/2$).

   using the **upper edge** of the tongue (uncontaminated; the lower edge merges with the 2:1
   tongue at $f_p \approx f_b/2$, where the deployed classification counts the merged region as
   1:1 whenever the forced line dominates, which inflates the span). Slope $k_1$ =
   __K1_UP__ Hz/deg (upper edge) vs __K1_SPAN__ Hz/deg (span/2):

   __WIDTHS11_TABLE__

2. **$s$ from the bounded near-resonant response** (case __RES_CASE__, $\tau > __TAU_FORCED__$):
   as in the single-harmonic analysis, with $F^1_1$ now fixed by the tongue widths; the radial
   balance at the resonance reads $a_\mathrm{{res}}\, s\, |\lambda - a_\mathrm{{res}}^2| =
   \varepsilon F^1_1/2$ (the resonant Fourier component of the real pitching
   signal has magnitude $\varepsilon/2$).

3. **$F^1_2$ from the 2:1 tongue** (their Eq. (17) with $n = 2$): the constraint interval of the
   symmetric-tongue slope comes from the locked/unlocked non-degenerate 2:1 cases below the center
   $f_b/2$. __MATCH12_DESC__

   __MATCH12_TABLE__

4. **$F^2_1$ from the 1:2 tongue** (their Eq. (21) with $n = 1$): the constraint interval around
   the center $2 f_b$ is computed from the non-degenerate 1:2 cases below the center (the
   degenerate case $f_p = 29$ Hz, $f_p/2$ within $1/T$ of $f_b$, is excluded on both sides).
   __MATCH21_DESC__

   __MATCH21_TABLE__

5. **$F^0_1$ from the sidebands** (case __CALIB_CASE__, $\tau > __TAU_FORCED__$): with all
   tongue-driving coefficients fixed, the sideband coupling is calibrated on the sum and
   difference sideband amplitudes ($f_b \pm f_p$) of the calibration case (Nelder-Mead on the
   squared log-ratios, as in the single-harmonic analysis). The direct-drive response $a_p$ is
   deliberately NOT part of the loss: it is set by $F^1_1$, which is identified from the tongue
   widths (see the finite-record caveat below).

6. **$F^0_0$ diagnostic** (their Eq. (12)): the modified limit-cycle radius $r_0'$ is measured
   from the buffet-line amplitude of the far-detuned CFD cases ($f_p$ = __NONRES__ Hz, high side -
   the forced line and its skirt lie outside the $\pm 0.4$ Hz window around $f_b$), referenced to
   the unpitched line amplitude __A_B0__:

   __NONRES_TABLE__

   The radius modification is not a constant per unit amplitude (it grows nonlinearly with
   $\varepsilon$, consistent with the energy redistribution into the sideband families rather than
   with a linear correction of the radial growth), so the model is run with $F^0_0$ = __F0_0__
   and this diagnostic is documented instead. The corresponding frequency shift is within the
   measurement scatter of the line positions.

| symbol | identified value | meaning |
|---|---|---|
| $\lambda$ | __LAMBDA__ | squared limit-cycle radius; amplitude $\sqrt{{\lambda}}$ = __LC_AMPLITUDE__ |
| $\omega$ | __OMEGA__ rad/s (limit cycle at $f_{{LC}}$ = __F_LC__ Hz, cf. $f_b$ = 14.675 Hz) | circular frequency parameter |
| $\beta$ | 0 (isochronous) | dimensionless ratio $-l_i/l_r$; the chirp diagnostic shows no significant amplitude dependence |
| $F^1_1$ | __F1_1__ 1/(s deg) | direct drive, 1st harmonic (1:1 tongue, response at $f_p$) |
| $F^1_2$ | __F1_2__ 1/(s deg) | direct drive, 2nd harmonic (2:1 tongue, response at $2 f_p$) |
| $F^2_1$ | __F2_1__ 1/(s deg) | conjugate/parametric coupling (1:2 tongue, response at $f_p/2$) |
| $F^0_1$ | __F0_1__ 1/(s deg) | quadratic sideband coupling (sidebands $f_b \pm f_p$) |
| $F^0_0$ | __F0_0__ (fixed) | fixed to zero in this run; the diagnostic shows an amplitude-dependent radius effect and does not fit a coefficient |
| $s$ | __RELAX__ | radial relaxation scale; amplitude relaxation time $1/(2 s \lambda)$ = __RELAX_TIME__ s |

Tongue slopes of the identified model (half-width per unit pitching amplitude, analytic):
1:1 $k_1$ = __K1_UP__ Hz/deg, 2:1 $k_2 = |F^1_2| \sqrt{{1+\beta^2}}/(8 \pi r_*)$ = __K2__ Hz/deg,
1:2 $k_3 = |F^2_1| \sqrt{{1+\beta^2}}/(2 \pi)$ = __K3__ Hz/deg.

Locked-case counts of the classification (deployed criterion; the model counts are pure
predictions of the identified model):

__COUNTS_TABLE__

## Relation to Herrmann et al. (2020)

- code variables: $\lambda=r_0^2=\sigma_r/l_r$, $s=l_r$,
  $\omega=\omega_0=\sigma_i-l_i\lambda$, and $\beta=-l_i/l_r$; hence
  $\dot\theta=\omega+s\beta(r^2-\lambda)$ and $\sqrt{{1+\beta^2}}=\sqrt{{1+(l_i/l_r)^2}}$;
- model: their Eq. (4) truncated after the second harmonic, written for the real sinusoidal
  pitching drive with $F^0_m = 0$ ($m \geq 2$) and real coefficients (see the governing equation);
- their Eq. (7)/(17): $\Delta_1 = \varepsilon |F^1_n| \sqrt{{1 + (l_i/l_r)^2}} / (n r_0')$ - the
  $n{{:}}1$ lock-on half-width in the forcing frequency, used to identify $F^1_1$ (step 1) and to
  bound $F^1_2$ (step 3); with $\beta = 0$ and $l_r = 1$ (normalized coefficients) the slope
  relations above result;
- their Eq. (8)/(21): $\Delta_2 = 2 \varepsilon |F^2_n| \sqrt{{1 + (l_i/l_r)^2}} / n$ - the
  $n{{:}}2$ subharmonic lock-on half-width, used to identify $F^2_1$ (step 4);
- their Eq. (12): $r_0'^2 = r_0^2 + \varepsilon \hat F^0_0 / l_r$ and
  $\omega_0' = \omega_0 - \varepsilon \hat F^0_0 l_i / l_r$ - the nonresonant modification of the
  limit cycle, diagnosed in step 6;
- their $\sigma_r$ is identified from the growth transient of the unforced data, which is
  infeasible here (shock-formation transient, quasi-steady identification); the radial relaxation
  scale $s$ takes its role and is identified from the bounded near-resonant response (step 2);
- their identification uses the widths of the lock-on regions (their Fig. 4 procedure) - here the
  same feature-based idea is applied to the deployed frequency-locking classification of the CFD
  sweep; a consistent constraint interval is reduced to its geometric midpoint, and a
  classification match decides only when the interval is contradictory or open (1 Hz grid
  quantization).

## Model dynamics

- outside the tongues the motion is quasiperiodic: peaks at $f_b$ and $f_p$ plus the mixing
  products $f_p \pm f_b$ (sidebands, from $F^0_1$);
- inside the 1:1 tongue: single peak at $f_p$, buffet peak suppressed;
- **new**: inside the 2:1 tongue ($f_p \approx f_b/2$): response locked at $2 f_p$ (the CFD
  branch observed at $f_p = 6, 7$ Hz for $A_p/\alpha_0 \geq 0.15$);
- **new**: inside the 1:2 tongue ($f_p \approx 2 f_b$): subharmonic response at $f_p/2$ (the CFD
  branch observed at $f_p = 28$ Hz for $A_p/\alpha_0 \geq 0.20$);
- the forced response stays bounded near the resonances (the limit cycle saturates the growth);
- near the tongue edges the pull-in transient slows down (critical slowing down) and can exceed
  the record length, so the spectra there show beats instead of fully locked lines.

## Numerical setup and post-processing

- integration: `scipy.integrate.solve_ivp` (DOP853, rtol = 1e-8, atol = 1e-10) of the real 2D
  system, from $t = 0$ on a uniform grid with $\Delta t = 10^{{-6}}$ s (tongue classification
  checks and fallback matches at $2 \times 10^{{-4}}$ s, admitted by the criterion band), initial
  condition on the limit cycle $z(0) = \sqrt{{\lambda}}$;
- quasi-steady window: the standalone waterfall evaluates $\tau = t U_\infty / c \in
  (__TAU_START__, __TAU_END__]$ ($t \in (__T_START_S__, __T_END_S__]$ s, $T$ = __T_WINDOW_S__ s,
  $\Delta f \approx __DELTA_F__$ Hz); the side-by-side comparisons use the settled CFD-length
  window $(__TAU_START__, __TAU_CFD_END__]$ for the model against $[150, 678]$ for the CFD (same
  record length; the model window is shifted by the settling discard __TAU_SETTLE__ $\tau$);
- frequency grid: __N_CASES__ model cases (8 amplitudes x 313 pitching frequencies, 1 - 40 Hz in
  0.125 Hz steps) against the 27 CFD cases (1 Hz steps) per amplitude;
- spectra: `utils.compute_fft` (Welch periodogram, boxcar, 4x zero-padding), scaled with the fixed
  unpitched reference energy - identical to `analyze_synchronization_stuart_landau`;
- classification: `utils.classify_locking` - the frequency-locking criterion of Herrmann et al.
  (2020) as deployed in `urans_locking_classification` (band $[0.5, 1.8] f_b$, forced-family
  isolation, dominant-peak branch, phase-drift test, degeneracy flag); the CFD panel of every
  comparison is loaded from the deployed `herrmann_locking_table.csv` (64 of 135 cases locked), so
  both sides of every comparison use one and the same criterion;
- waterfalls and response surfaces: identical layout to `analyze_synchronization_stuart_landau`
  (paper + slidev variants, `_no_lines` versions);
- mean frequency response (`herrmann_mean_frequency_response_comparison.png`, plus a `_no_lines`
  variant without the rational reference lines, as for the waterfalls): $f_{{c_L}}/f_b$
  over $f_p/f_b$, one panel per amplitude - the CFD markers (locked/unlocked) against the model
  line (their Fig. 5c,d);
- mean amplitude response (`herrmann_mean_amplitude_response_comparison.png`): the dominant-band
  line amplitude $r_{{c_L}}$ over $f_p/f_b$ - the resonance curves (their Fig. 5a,b);
- analytic Arnold tongues (`Arnold_tongue_analytic.png`): the lock-on regions of the identified
  model (wedges $f_p = (f_0' \pm k \varepsilon)/n$ with the slopes above) overlaid with the locked
  CFD cases (their Fig. 5e,f), without in-figure tongue labels (the wedges are identified in the
  captions);
- extrapolation demonstration (`zero_padding/extrapolation/` and
  `no_zero_padding/extrapolation/frequency_sweep_extrapolation_A{{amp}}.png`, one per amplitude,
  + slidev):
  the model waterfall over the EXTENDED sweep grid $f_p \in [1, 40]$ Hz with the
  CFD-identified range $[3, 29]$ Hz marked (blue) vs the extrapolated regions (orange) -
  demonstrates the 1:2 tongue completion around $2 f_b = 29.35$ Hz (the upper flank the CFD
  sweep never reached) and the low-frequency behavior; the comparison waterfalls use the same
  extended grid for the model panel, so the model contour fills the same visual range as the
  CFD panel (removing the pcolormesh cell-width artifact at the domain edge);
- single-spectrum comparison (`FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A0.350.png`):
  the raw (unscaled) spectra WITHOUT zero-padding ($\Delta f = 1/T$) of one URANS case and the
  extended model at $f_p / f_b = 0.27$ ($A_p = 0.35$ deg, $f_p = 4$ Hz), plotted in the
  `results_fft_low_frequency` style of `analyze_forces.ipynb` (Strouhal number abscissa,
  logarithmic with the 1-2-5 ticks $0.01 \ldots 0.4$ and the limits $Sr \in [0.01, 0.4]$,
  PSD ordinate logarithmic in $[10^{{-8}}, 2 \times 10^{{-2}}]$, the default color cycle, the
  notebook case label $f_p / f_b = 0.27$, red triadic markers - filled $\times$ for $n f_p$,
  open circle/diamond/square for $n f_b$, $n f_b \pm f_p$ and $f_b - 2 f_p$ - at the local
  maxima of both spectra, labeled once) - generated by
  `post_processing/plot_fft_comparison_extended_no_padding.py`; note that the raw peak heights
  depend on the line width, so positions and relative content are comparable, not the absolute
  peak levels;
- tables: `locking_table_model.csv` (model classification, CFD-length window, same column
  dictionary as the deployed CFD table) and `identified_coefficients.csv`.

## Expected vs. observed pattern and caveats

- the model reproduces the 1:1 tongue with linearly scaling width and adds the 2:1 tongue and the
  1:2 tongue from the identified $F^1_2$ and $F^2_1$ - directly comparable against the deployed
  CFD classification in the Arnold tongue diagrams;
- **finite-record width bias**: the width-based $F^1_1$ = __F1_1__ 1/(s deg) is smaller than the
  amplitude-based calibration of `analyze_synchronization_stuart_landau`
  ($F_1$ = 8.92 1/(s deg)): with only ~32 $f_b$ cycles per record the pull-in transient
  (critical slowing down) keeps the measured tongue narrower than the asymptotic one, while the
  far-detuned response amplitude is a bounded steady-state feature - the two identifications
  bracket the true coefficient; the width-based value is the record-matched one (model and CFD
  are evaluated on the same record length), so the model reproduces the *measured* CFD tongue;
  the amplitude-based value would reproduce the far-detuned response amplitude. The model
  $a_p(f_p)$ away from the calibration case is therefore expected to undershoot the CFD level by
  the same factor ($\approx$ 1.6 in amplitude);
- the (0.35 deg, $f_p = 7$ Hz) CFD case is classified drift-fail (dominant line at $f_b$, 4.6 %
  above $2 f_p$) while the linear tongue width would include it at larger amplitudes - the
  classification match resolves this tension in favor of the locked cases at larger amplitudes
  (see the match tables above);
- the merged 1:1/2:1 region at $f_p \approx 0.5 f_b$: the deployed CFD classification counts the
  merged region as 1:1 whenever the forced line dominates, while the model (symmetric tongues)
  classifies the same cases 2:1 there - both locked, branch mismatch (weight 0.5 in the match);
- the far-detuned buffet-line amplitude decreases with amplitude (down to $\approx 0.6 r_*$ at
  $A_p = 0.875$ deg) - not representable by a constant $F^0_0$ (diagnostic above); the model
  therefore overpredicts the far-detuned buffet line at the largest amplitudes;
- no 3:1 or higher tongues are implemented (no resolvable CFD evidence on this grid; the $f_p = 5$
  Hz CFD cases sit at the triadic coincidence $3 f_p \approx f_b$ and are classified "other");
- **red crosses inside the analytic 2:1 wedge** (`Arnold_tongue_analytic.png`): the wedges are the
  asymptotic lock-on regions (infinite averaging), while the CFD records hold ~32 $f_b$ cycles -
  near the wedge edge the pull-in transient (critical slowing down) exceeds the record, so a
  solution that exists is not established (or verifiable) within the measurement. The three
  crosses inside the 2:1 wedge ($A_p = 0.175/0.35$ deg at $f_p = 7$-$8$ Hz, wedge margins
  11-55 %) are such pull-in cases; from $A_p = 0.525$ deg the margins exceed the record and the
  cases lock (the onset row is where record length and tongue width cross over). Above the wedge
  center the 1:1 and 2:1 tongues overlap and the direct forced line at $f_p$ wins the dominance
  contest, so locked cases there are labeled 1:1 (blue, different branch). The model pulls in
  faster than the turbulent CFD (deterministic dynamics, on-limit-cycle initial condition) and
  classifies the near-edge cases as locked - the residual mismatches of
  `classification_match_12.csv`.

## Intermediate data files

- `identified_coefficients.csv` - the identified coefficients (symbol, value, unit, meaning,
  identification);
- `tongue_widths_cfd.csv` - the measured 1:1 tongue half-widths per amplitude (identification
  data of $F^1_1$, from the deployed CFD classification);
- `classification_match_12.csv` / `classification_match_21.csv` - the full reports of the 2:1 and
  1:2 identifications: constraint interval, candidate rows with losses (nine log-spaced scan rows
  for a contradictory or open interval, the single geometric-midpoint row for a consistent
  interval), and the per-case comparison at the identified coefficient;
- `nonresonant_diagnostic.csv` - the $F^0_0$ diagnostic: per-case physical buffet-line amplitude,
  radius ratio $r_0'/r_0$ and parabolic line position of the far-detuned cases, plus the
  per-amplitude summary;
- `identification_report.json` - the complete machine-readable log of the identification
  (parameters, intervals, candidate losses, match comparisons, timings);
- `locking_table_model.csv` - the model classification of every case (CFD-length window, same
  column dictionary as the deployed CFD table);
- `run/data/spectra_model_resonant_balance_A*.npz` (`_scaled` suffix) - the model spectra of
  the extended and CFD-length windows, the peak-to-peak amplitudes and the classifications of
  both windows, together with the identified parameters (reused on a re-run with identical
  parameters, validated against the sweep grid and the settling discard);
- `run/data/spectra_model_resonant_balance_padding_A*_scaled.npz` and
  `run/data/spectra_model_resonant_balance_padding_A*_no_zero_padding.npz` - the per-variant
  intermediate data for re-plotting (spectra, classifications, parameters);
- `cl_decimated` inside the root `run/data/spectra_model_resonant_balance_A*_scaled.npz` - the
  decimated extended-window time series per case (5 kHz, float32), the master intermediate: the
  spectra, the classification and every figure are recomputable from it without any re-solve;
- `FITS_ONLY = False   # full run (user go 2026-11-24): sweep + figures + readme` (script constant) runs the identifications only and writes the
  coefficient outputs, skipping the sweep and the figures (smoke test, ~1 min);
- `../../report/` - the LaTeX internal report of the analysis (see its `ai_task_log.md`).

## How to run

```
pitching_venv/bin/python modeling_synchronization/analyze_synchronization_stuart_landau_extended.py
```

The model spectra and classifications are persisted to
`run/data/spectra_model_resonant_balance_A{{amplitude}}_scaled.npz` (together with the
identified parameters); on a re-run with identical parameters they are reused instead of
re-solved. The CFD cache and the unpitched forces are read from the local copies in `run/data/`
(copied from the external drive, so the analyses run without it mounted; the notebooks still
reference the old external-drive paths), and the deployed CFD classification table must exist in
`run/plots/urans_locking_classification`.
"""
    readme = readme.replace("__DATE__", datetime.now().strftime("%Y-%m-%d %H:%M"))
    readme = readme.replace("__TOTAL_RUNTIME__", f"{runtime:.1f}")
    readme = readme.replace("__MEAN_RUNTIME__", f"{runtime / n_cases:.2f}")
    readme = readme.replace("__N_CASES__", str(n_cases))
    readme = readme.replace("__T_START_S__", f"{t_start:.4f}")
    readme = readme.replace("__T_END_S__", f"{t_end:.4f}")
    readme = readme.replace("__TAU_START__", f"{TSTAR_START + tau_settle:.0f}")
    readme = readme.replace("__TAU_CFD_END__", f"{TSTAR_CFD_END + tau_settle:.0f}")
    readme = readme.replace("__TAU_END__", f"{TSTAR_END + tau_settle:.0f}")
    readme = readme.replace("__TAU_SETTLE__", f"{tau_settle:d}")
    readme = readme.replace("__TAU_UNPITCHED_FIT__", f"{TSTAR_UNPITCHED_FIT:.0f}")
    readme = readme.replace("__T_WINDOW_S__", f"{t_window:.4f}")
    readme = readme.replace("__DELTA_F__", f"{delta_f:.4f}")
    readme = readme.replace("__TAU_FORCED__", f"{TSTAR_FIT_FORCED:.0f}")
    readme = readme.replace("__CALIB_CASE__", CALIB_CASE)
    readme = readme.replace("__RES_CASE__", RES_CASE)
    readme = readme.replace("__LAMBDA__", f"{lam:.4e}")
    readme = readme.replace("__LC_AMPLITUDE__", f"{r_star:.4f}")
    readme = readme.replace("__OMEGA__", f"{omega:.4f}")
    readme = readme.replace("__F_LC__", f"{f_lc:.4f}")
    readme = readme.replace("__K1_UP__", f"{k1_up:.2f}")
    k1_span = float(sum(w["amplitude"] * w["half_width_span"] for w in widths11)
                    / sum(w["amplitude"]**2 for w in widths11))
    readme = readme.replace("__K1_SPAN__", f"{k1_span:.2f}")
    readme = readme.replace("__WIDTHS11_TABLE__", widths_table)
    readme = readme.replace("__F1_1__", f"{f1_1:.4e}")
    readme = readme.replace("__F1_2__", f"{f1_2:.4e}")
    readme = readme.replace("__INTERVAL12__", f"[{match12['lower']:.2f}, {match12['upper']:.2f}]")
    readme = readme.replace("__F2_1__", f"{f2_1:.4e}")
    readme = readme.replace("__INTERVAL21__", f"[{match21['lower']:.2f}, {match21['upper']:.2f}]")
    readme = readme.replace("__F0_1__", f"{f0_1:.4e}")
    readme = readme.replace("__F0_0__", f"{f0_0:.1f}")
    readme = readme.replace("__K2__", f"{k2:.2f}")
    readme = readme.replace("__K3__", f"{k3:.2f}")
    readme = readme.replace("__NONRES__", ", ".join(f"{v:.0f}" for v in NONRES_FREQS))
    readme = readme.replace("__A_B0__", f"{a_b0:.4f}")
    readme = readme.replace("__NONRES_TABLE__", nonres_table)
    def fmt_match_desc(match: dict, symbol: str, value: float, sub_freqs: list[float]) -> str:
        # method-conditional identification prose shared by the 2:1 and 1:2 sections
        interval = f"[{match['lower']:.2f}, {match['upper']:.2f}]"
        subs = ", ".join(f"{f_p:g}" for f_p in sub_freqs)
        if match.get("method") == "geometric_midpoint":
            return (f"The constraints are consistent and give the admissible interval {interval} "
                    f"1/(s deg), so the geometric midpoint identifies the coefficient directly, "
                    f"${symbol}$ = {value:.4e} 1/(s deg), without a candidate scan. The model is "
                    f"still evaluated once at that coefficient over the sub-grid "
                    f"$f_p \\in [{subs}]$ Hz (5 kHz evaluation, degenerate cases excluded); the "
                    f"per-case comparison below is a consistency check only and its loss does "
                    f"not enter the identification.")
        losses = ", ".join(f"{loss:g}" for loss in match["losses"])
        return (f"The bounds do not define a consistent interval, so the upper end is replaced by "
                f"a placeholder box around the lower bound, {interval} 1/(s deg), and the "
                f"coefficient is refined by a classification match: the model is classified over "
                f"the sub-grid $f_p \\in [{subs}]$ Hz for nine log-spaced candidates (5 kHz "
                f"evaluation, degenerate cases excluded) and compared case by case with the "
                f"deployed CFD classification. The candidate with the minimal mismatch count is "
                f"selected; exact ties are broken by the candidate closest to the geometric "
                f"midpoint of the box (the loss is a step function with plateaus). Candidate "
                f"losses: [{losses}]; ${symbol}$ = {value:.4e} 1/(s deg).")

    readme = readme.replace("__MATCH12_DESC__",
                            fmt_match_desc(match12, "F^1_2", f1_2, SUB_FREQS_12))
    readme = readme.replace("__MATCH21_DESC__",
                            fmt_match_desc(match21, "F^2_1", f2_1, SUB_FREQS_21))
    readme = readme.replace("__MATCH12_TABLE__", fmt_match(match12))
    readme = readme.replace("__MATCH21_TABLE__", fmt_match(match21))
    readme = readme.replace("__RELAX__", f"{relax:.4e}")
    readme = readme.replace("__RELAX_TIME__", f"{1.0 / (2.0 * relax * lam):.4f}")
    readme = readme.replace("__FIT_RMSE__", f"{fit_rmse:.3e}")

    timing_map = {"unforced": "__T_UNFORCED__", "nonresonant": "__T_NONRES__", "widths": "__T_WIDTHS__",
                  "relaxation": "__T_RELAX__", "match_12": "__T_MATCH12__", "match_21": "__T_MATCH21__",
                  "sidebands": "__T_SIDEB__", "sweep": "__T_SWEEP__", "plots": "__T_PLOTS__"}
    for phase, placeholder in timing_map.items():
        readme = readme.replace(placeholder, f"{timing.get(phase, 0.0):.1f}")

    counts_table = ["| $A_p/\\alpha_0$ | model, extended window | model, CFD-length window | CFD (deployed) |",
                    "|---|---|---|---|"]
    for row in counts:
        counts_table.append(f"| {row['amplitude'] / ALPHA0:.2f} | {row['model_ext']} | "
                            f"{row['model_cfd']} | {row['cfd']} |")
    readme = readme.replace("__COUNTS_TABLE__", "\n".join(counts_table))

    with open(join(SAVE_DIR, "readme.md"), "w") as f_out:
        f_out.write(readme)


def main() -> None:
    """
    Identify the extended Stuart-Landau model on the real CFD data (unforced parameters, tongue
    widths, classification matches, sidebands, relaxation scale), sweep the pitching frequencies
    for all amplitudes, classify every model case with the deployed frequency-locking criterion,
    plot the waterfalls, response surfaces, Arnold tongues and the Herrmann-style mean-response
    comparisons, write the classification and coefficient tables and the readme.

    :return: None
    :rtype: None
    """
    t0 = time.perf_counter()
    timing = {}
    makedirs(SAVE_DIR, exist_ok=True)
    makedirs(FIG_DIR_PADDLED, exist_ok=True)
    makedirs(SLIDEV_DIR, exist_ok=True)
    makedirs(FIG_DIR_NOPAD, exist_ok=True)
    makedirs(SLIDEV_DIR_NOPAD, exist_ok=True)
    makedirs(join(FIG_DIR_PADDLED, "extrapolation"), exist_ok=True)
    makedirs(join(FIG_DIR_NOPAD, "extrapolation"), exist_ok=True)

    # fit the unforced parameters on the real unpitched buffet simulation (quasi-steady window)
    t_phase = time.perf_counter()
    t_unpitched, cl_unpitched = load_cl(UNPITCHED_DIR, TSTAR_FIT_UNPITCHED)
    lam, omega, beta, fit_rmse = fit_unforced(t_unpitched, cl_unpitched,
                                              tau_start=TSTAR_UNPITCHED_FIT)
    timing["unforced"] = time.perf_counter() - t_phase
    assert lam > 0.0, f"the fitted squared limit-cycle radius must be positive, got {lam:.3e}"
    r_star = np.sqrt(lam)
    print(f"unforced fit: lambda = {lam:.4e} [-], f_LC = {omega / (2.0 * np.pi):.4f} Hz, "
          f"beta = {beta:.4f}, sqrt(lambda) = {r_star:.4f}, reconstruction RMSE = {fit_rmse:.3e}")

    # unpitched reference line amplitude for the nonresonant diagnostic
    a_b0 = unforced_reference_amplitude(t_unpitched, cl_unpitched, tau_start=TSTAR_UNPITCHED_FIT)
    print(f"unforced buffet line amplitude (physical): {a_b0:.4f} (limit-cycle radius {r_star:.4f})")

    # deployed CFD classification (Herrmann frequency locking) - the identification data source
    locking = load_locking_table()

    # Diagnostic q=(R^2-1)/Ap trends from about 0 to -0.76 1/deg as Ap rises.
    # That amplitude dependence does not identify one constant F0_0; this model fixes it to zero.
    t_phase = time.perf_counter()
    nonres, nonres_per_case = measure_nonresonant(a_b0)
    timing["nonresonant"] = time.perf_counter() - t_phase
    f0_0 = 0.0
    print("nonresonant diagnostic (r0'/r0 over the far-detuned cases): "
          + ", ".join(f"A{row['amplitude']:.3f}: {row['radius_ratio_mean']:.3f}" for row in nonres))

    # F1_1 from the 1:1 tongue widths of the deployed classification
    t_phase = time.perf_counter()
    f1_1, widths11 = fit_f1_1(locking, lam, beta)
    timing["widths"] = time.perf_counter() - t_phase
    print(f"F1_1 (1:1 tongue widths, upper-edge regression): {f1_1:.4e} 1/(s deg)")

    # radial relaxation scale from the bounded near-resonant response (needs F1_1 only; the
    # second-harmonic and parametric drives are off-resonant at the near-resonant case)
    t_phase = time.perf_counter()
    # two-pass relaxation calibration: pass 1 on the current window gives the s estimate that
    # defines the settling discard (SETTLE_RELAXATION_TIMES amplitude-relaxation times,
    # converted to tau); pass 2 re-fits s on the settled window
    relax0, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0)
    tau_settle = int(np.ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax0 * lam) * U_INF / CHORD))
    print(f"settling discard: {SETTLE_RELAXATION_TIMES:.0f} relaxation times "
          f"(1/(2 s0 lambda) = {1.0 / (2.0 * relax0 * lam):.3f} s) = {tau_settle} tau "
          f"= {tau_settle * CHORD / U_INF:.3f} s -> windows shift to "
          f"tau ({TSTAR_START + tau_settle:.0f}, {TSTAR_CFD_END + tau_settle:.0f}] (CFD length) "
          f"and ({TSTAR_START + tau_settle:.0f}, {TSTAR_END + tau_settle:.0f}] (extended)")
    relax, relax_report = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, tau_settle)
    timing["relaxation"] = time.perf_counter() - t_phase

    # F1_2 from the 2:1 tongue (constraint interval: geometric midpoint or fallback match)
    t_phase = time.perf_counter()
    f1_2, match12 = fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, relax, tau_settle)
    timing["match_12"] = time.perf_counter() - t_phase

    # F2_1 from the 1:2 tongue (constraint interval: geometric midpoint or fallback match)
    t_phase = time.perf_counter()
    f2_1, match21 = fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, relax, tau_settle)
    timing["match_21"] = time.perf_counter() - t_phase

    # F0_1 from the sidebands of the calibration case (tongue-driving coefficients fixed)
    t_phase = time.perf_counter()
    f0_1, f01_report = fit_f0_1(F_P_CALIB, lam, omega, beta, f1_1, f1_2, f2_1, f0_0, relax,
                                tau_settle)

    # the identified coefficients (constructed here so the FITS_ONLY smoke test persists them)
    coefficients = [
        {"symbol": "lambda", "value": f"{lam:.6e}", "unit": "-", "meaning": "squared limit-cycle radius",
         "identification": "unforced quasi-steady window (Hilbert envelope)"},
        {"symbol": "omega", "value": f"{omega:.6e}", "unit": "rad/s", "meaning": "unforced limit-cycle circular frequency",
         "identification": "unforced quasi-steady window (phase accumulation)"},
        {"symbol": "beta", "value": f"{beta:.6g}", "unit": "-", "meaning": "dimensionless non-isochronicity ratio (-li/lr)",
         "identification": "chirp diagnostic (isochronous)"},
        {"symbol": "F1_1", "value": f"{f1_1:.6e}", "unit": "1/(s deg)",
         "meaning": "direct drive, 1st harmonic (1:1 tongue)",
         "identification": "1:1 tongue widths, upper-edge regression (Eq. 17)"},
        {"symbol": "F1_2", "value": f"{f1_2:.6e}", "unit": "1/(s deg)",
         "meaning": "direct drive, 2nd harmonic (2:1 tongue)",
         "identification": f"constraint interval [{match12['lower']:.2f}, {match12['upper']:.2f}] "
                           + ("geometric midpoint (Eq. 17, n=2)"
                              if match12.get("method") == "geometric_midpoint"
                              else "+ classification match (Eq. 17, n=2)")},
        {"symbol": "F2_1", "value": f"{f2_1:.6e}", "unit": "1/(s deg)",
         "meaning": "conjugate/parametric coupling (1:2 tongue)",
         "identification": f"constraint interval [{match21['lower']:.2f}, {match21['upper']:.2f}] "
                           + ("geometric midpoint (Eq. 21, n=1)"
                              if match21.get("method") == "geometric_midpoint"
                              else "+ classification match (Eq. 21, n=1)")},
        {"symbol": "F0_1", "value": f"{f0_1:.6e}", "unit": "1/(s deg)",
         "meaning": "quadratic sideband coupling",
         "identification": f"sideband amplitudes of {CALIB_CASE} (Nelder-Mead)"},
        {"symbol": "F0_0", "value": f"{f0_0:.1f}", "unit": "1/(s deg)",
         "meaning": "nonresonant correction", "identification": "diagnostic only; fixed to zero, not estimated"},
        {"symbol": "s", "value": f"{relax:.6e}", "unit": "1/s",
         "meaning": "radial relaxation scale",
         "identification": f"bounded near-resonant response of {RES_CASE} (sigma_r analog)"},
        {"symbol": "tau_settle", "value": f"{tau_settle:d}", "unit": "tau",
         "meaning": "settling discard before the analysis windows",
         "identification": f"{SETTLE_RELAXATION_TIMES:.0f} amplitude-relaxation times at the "
                           "pass-1 s estimate"},
    ]
    coefficients_path = write_coefficients_csv(coefficients)

    # the analytic tongue slopes (the wedge overlays of the Arnold figures; also used in the
    # FITS_ONLY report and the analytic Arnold figure)
    slopes = {"1:1": f1_1 * np.sqrt(1.0 + beta**2) / (4.0 * np.pi * r_star),
              "2:1": f1_2 * np.sqrt(1.0 + beta**2) / (8.0 * np.pi * r_star),
              "1:2": f2_1 * np.sqrt(1.0 + beta**2) / (2.0 * np.pi)}

    # the identification map: which URANS cases enter the identification and which validate
    locking_cfd_early = load_locking_table()
    locked_by_amp = {}
    for (a_key, f_key), row in locking_cfd_early.items():
        locked_by_amp.setdefault(a_key, []).append((float(f_key), row["locked"],
                                                    row["branch"]))
    extremes11 = set()
    for a_key, cases_k in locked_by_amp.items():
        one_one = sorted(f_k for f_k, l_k, b_k in cases_k if l_k and b_k == "1:1")
        if one_one:
            extremes11.add((float(a_key), one_one[0]))
            extremes11.add((float(a_key), one_one[-1]))
    match12_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match12["details"]}
    if match21.get("method") == "geometric_midpoint":
        # consistent interval: only the bound-setting cases determine F2_1, no loss-only scan
        match21_set = {(float(a), float(f)) for a, f in match21["binding_cases"]["lower"]}
        match21_set |= {(float(a), float(f)) for a, f in match21["binding_cases"]["upper"]}
    else:
        match21_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                       if not d["excluded"]}
    # a single marked frequency per amplitude for the nonresonant diagnostic (the appendix
    # documents the single-frequency marking); all four tested frequencies enter the diagnostic
    nonres_set = {(float(a), 24.0) for a in AMPLITUDES}
    calib_s = {(float(AMPLITUDES[1]), F_P_RES)}
    calib_f01 = {(float(AMPLITUDES[1]), F_P_CALIB)}
    inert12 = {(float(a), float(f)) for a, f in match12.get("inert", [])}
    inert21 = ({(float(a), float(f)) for a, f in match21.get("inert", [])}
               if match21.get("method") != "geometric_midpoint" else set())
    # a case is decisive if at least one step it belongs to classifies it differently for
    # different candidates (the 1:1 extremes and the calibrations always do)
    ringed = extremes11 | match12_set | match21_set | nonres_set | calib_s | calib_f01
    decisive = (extremes11 | calib_s | (match12_set - inert12) | (match21_set - inert21))
    degenerate_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                      if d["excluded"]}
    ident_sets = {
        "extremes11": extremes11,
        "match12": match12_set,
        "match21": match21_set - degenerate_set,
        "nonres": nonres_set,
        "calib_s": calib_s,
        "calib_f01": calib_f01,
        "degenerate": degenerate_set,
        # the scan cases that enter the loss without determining the coefficient are drawn
        # dashed (the by-step legend labels them "L computation only")
        "loss_only_12": inert12,
        "loss_only_21": inert21,
        "inert": ringed - decisive,
        "validation": {(float(a), float(f)) for a in AMPLITUDES
                       for f in np.arange(3, 30, 1.0)},
    }
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    cfd_f_p_cases_early = [np.array(sorted(f_k for (a_k, f_k) in locking_cfd_early
                                           if a_k == a_str), dtype=float)
                           for a_str in AMPLITUDES]
    cfd_sync_cases_early = [np.array([locking_cfd_early[(a_str, float(f_k))]["locked"]
                                      for f_k in f_list], dtype=bool)
                            for a_str, f_list in zip(AMPLITUDES, cfd_f_p_cases_early)]
    for d_map, s_map in ((FIG_DIR_PADDLED, SLIDEV_DIR), (FIG_DIR_NOPAD, SLIDEV_DIR_NOPAD)):
        plot_arnold_identification_map(ident_sets, cfd_f_p_cases_early,
                                       cfd_sync_cases_early, amplitudes_deg,
                                       join(d_map, "identification_map.png"),
                                       slidev=False, by_step=False)
        plot_arnold_identification_map(ident_sets, cfd_f_p_cases_early,
                                       cfd_sync_cases_early, amplitudes_deg,
                                       join(s_map, "identification_map.png"),
                                       slidev=True, by_step=False)
        plot_arnold_identification_map(ident_sets, cfd_f_p_cases_early,
                                       cfd_sync_cases_early, amplitudes_deg,
                                       join(d_map, "identification_map_by_step.png"),
                                       slidev=False, by_step=True)
        plot_arnold_identification_map(ident_sets, cfd_f_p_cases_early,
                                       cfd_sync_cases_early, amplitudes_deg,
                                       join(s_map, "identification_map_by_step.png"),
                                       slidev=True, by_step=True)
    print("identification map written")

    # the analytic tongue slopes were computed before the identification-map phase (the wedge
    # overlays use them there as well)

    if FITS_ONLY:
        identification_report = {
            "unforced": {"lam": lam, "omega": omega, "beta": beta, "fit_rmse": fit_rmse,
                         "r_star": r_star, "f_lc": omega / (2.0 * np.pi),
                         "a_b0": a_b0},
            "coefficients": coefficients,
            "tongue_widths_11": widths11,
            "slopes_Hz_per_deg": slopes,
            "match_12": match12,
            "match_21": match21,
            "sideband_calibration": f01_report,
            "relaxation_calibration": relax_report,
            "nonresonant": {"summary": nonres, "per_case": nonres_per_case},
            "tau_settle": tau_settle,
            "timing_s": timing,
            "fits_only": True,
        }
        report_path = write_identification_json(identification_report)
        runtime = time.perf_counter() - t0
        print(f"FITS_ONLY smoke test done in {runtime:.1f} s -> {coefficients_path}, {report_path}")
        return
    timing["sidebands"] = time.perf_counter() - t_phase

    # fixed reference energy for the model spectra (as in the single-harmonic analysis)
    e_ref_density = float(np.mean(cl_unpitched**2))

    # pitching frequency grid and evaluation grid from t = 0 (initial condition on the limit cycle)
    f_p_values = np.arange(F_P_SWEEP_START, F_P_SWEEP_END + 0.0625, 0.125)
    t_eval = np.arange(0.0, (TSTAR_END + tau_settle) * CHORD / U_INF, DT)
    tau = t_eval * U_INF / CHORD
    idx_window = tau > TSTAR_START + tau_settle
    idx_cfd_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_CFD_END + tau_settle)

    # CFD data of all amplitudes for the comparisons and the response surface
    amplitudes_cfd = pt.load(CFD_PT, weights_only=False)

    # sweep all pitching amplitudes (the coefficients are per unit degree, hence the sweep is a
    # pure prediction of the model at every amplitude)
    delta_cl_model = []
    arnold_f_p_model, arnold_sync_model, arnold_sync_model_cfd_length = [], [], []
    model_omega_cfd_length, model_r_line_cfd_length = [], []
    cls_by_amplitude = []
    cfd_nopad_store = {}
    t_phase = time.perf_counter()
    for a_str in AMPLITUDES_SWEEP:
        amplitude = float(a_str)
        (f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
         f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd) = sweep_amplitude(
            amplitude, f_p_values, t_eval, idx_window, idx_cfd_window, lam, omega, beta,
            f1_1, f1_2, f0_1, f2_1, f0_0, relax, e_ref_density, tau_settle)

        # CFD spectra of the same amplitude from the precomputed .pt file for the comparison;
        # the extrapolated sweep amplitudes have no URANS counterpart, so the comparison panels
        # are skipped for them (the standalone model waterfalls, the extrapolation figures and
        # the classification are produced for every sweep amplitude)
        has_cfd = a_str in amplitudes_cfd
        if has_cfd:
            cfd = amplitudes_cfd[a_str]

            # CFD spectra without zero-padding for the comparison panels (own-energy scaling, as
            # the stored catalogue spectra; the model panels use the fixed reference energy)
            f_p_cfd_sorted, f_cfd_nopad, a_cfd_nopad = cfd_spectra_nopad(cfd)
            cfd_nopad_store[a_str] = (f_p_cfd_sorted, f_cfd_nopad, a_cfd_nopad)

        # waterfalls of this amplitude as paper and slidev (dark background) versions; the model
        # panels use the FULL extrapolated grid (f_p in [1, 40] Hz), so the model contour fills
        # the same visual range as the CFD panel (the pcolormesh cell-width artifact at the
        # domain edge is removed)
        for slidev in (False, True):
            figure_dir = SLIDEV_DIR if slidev else FIG_DIR_PADDLED
            plot_waterfall(f_p_values, f_cl, a_cl,
                           join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}.png"),
                           slidev=slidev)
            plot_waterfall(f_p_values, f_cl, a_cl,
                           join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_no_lines.png"),
                           overlay=False, slidev=slidev)
            if has_cfd:
                plot_comparison(np.asarray(cfd["f_p"]), np.asarray(cfd["f_cl"]), np.asarray(cfd["a_cl"]),
                                f_p_values, f_cl_cfd_len, a_cl_cfd_len,
                                join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison.png"),
                                slidev=slidev)
                plot_comparison(np.asarray(cfd["f_p"]), np.asarray(cfd["f_cl"]), np.asarray(cfd["a_cl"]),
                                f_p_values, f_cl_cfd_len, a_cl_cfd_len,
                                join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison_no_lines.png"),
                                overlay=False, slidev=slidev)

        # no-zero-padding variants (raw resolution; the color norm is scaled by 4x since the line
        # energy sits in ~4x fewer bins) - same figure set, written to no_zero_padding/
        for slidev in (False, True):
            figure_dir_nopad = SLIDEV_DIR_NOPAD if slidev else FIG_DIR_NOPAD
            plot_waterfall(f_p_values, f_cl_nopad, a_cl_nopad,
                           join(figure_dir_nopad, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}.png"),
                           slidev=slidev, norm_limits=(2e-8, 4e-6))
            plot_waterfall(f_p_values, f_cl_nopad, a_cl_nopad,
                           join(figure_dir_nopad, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_no_lines.png"),
                           overlay=False, slidev=slidev, norm_limits=(2e-8, 4e-6))
            if has_cfd:
                plot_comparison(f_p_cfd_sorted, f_cfd_nopad, a_cfd_nopad,
                                f_p_values, f_cl_nopad_cfd, a_cl_nopad_cfd,
                                join(figure_dir_nopad, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison.png"),
                                slidev=slidev, norm_limits=(4e-9, 4e-6))
                plot_comparison(f_p_cfd_sorted, f_cfd_nopad, a_cfd_nopad,
                                f_p_values, f_cl_nopad_cfd, a_cl_nopad_cfd,
                                join(figure_dir_nopad, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison_no_lines.png"),
                                overlay=False, slidev=slidev, norm_limits=(4e-9, 4e-6))

        # the extrapolation demonstration figure (a separate new figure: the extended sweep grid
        # with the CFD-identified range [3, 29] Hz marked vs the extrapolated regions) - for all
        # amplitudes; padded and no-padding variants
        # the extrapolation demonstration figures: the paper variants in the extrapolation/
        # subdirectory of zero_padding/ and no_zero_padding/ respectively, the dark slidev
        # variants in the respective slidev/ subdirectory
        for d_pad, d_slidev, f_cl_v, a_cl_v in ((FIG_DIR_PADDLED, SLIDEV_DIR, f_cl, a_cl),
                                                (FIG_DIR_NOPAD, SLIDEV_DIR_NOPAD, f_cl_nopad,
                                                 a_cl_nopad)):
            plot_extrapolation_waterfall(f_p_values, f_cl_v, a_cl_v,
                                         join(d_pad, "extrapolation",
                                              f"frequency_sweep_extrapolation_A{amplitude:.3f}.png"),
                                         slidev=False)
            plot_extrapolation_waterfall(f_p_values, f_cl_v, a_cl_v,
                                         join(d_slidev, f"frequency_sweep_extrapolation_A{amplitude:.3f}.png"),
                                         slidev=True)
            plot_extrapolation_waterfall(f_p_values, f_cl_v, a_cl_v,
                                         join(d_pad, "extrapolation",
                                              f"frequency_sweep_extrapolation_A{amplitude:.3f}_no_lines.png"),
                                         slidev=False, overlay=False)
            plot_extrapolation_waterfall(f_p_values, f_cl_v, a_cl_v,
                                         join(d_slidev, f"frequency_sweep_extrapolation_A{amplitude:.3f}_no_lines.png"),
                                         slidev=True, overlay=False)
        delta_cl_model.append(delta_cl)

        # Arnold tongue classification of the model cases (deployed criterion): the extended
        # window for the standalone diagram and the CFD-length window for the comparisons
        arnold_f_p_model.append(np.array(f_p_values, dtype=float))
        arnold_sync_model.append(np.array([c["locked"] for c in cls_ext], dtype=bool))
        arnold_sync_model_cfd_length.append(np.array([c["locked"] for c in cls_cfd], dtype=bool))
        model_omega_cfd_length.append(np.array([c["omega_osc"] / F_B for c in cls_cfd], dtype=float))
        model_r_line_cfd_length.append(np.array([c["r_line"] for c in cls_cfd], dtype=float))
        cls_by_amplitude.append(cls_cfd)
        print(f"  A{amplitude:.3f}: locked (Herrmann criterion) "
              f"{int(arnold_sync_model[-1].sum())}/{len(f_p_values)} on the extended window, "
              f"{int(arnold_sync_model_cfd_length[-1].sum())}/{len(f_p_values)} "
              f"on the CFD-length window")
    delta_cl_model = np.stack(delta_cl_model)
    # intermediate CFD data of the no-padding comparison panels (for re-plotting)
    np.savez(join(DATA_DIR, "spectra_cfd_no_zero_padding.npz"),
             amplitudes=np.array([float(a) for a in AMPLITUDES]),
             **{f"f_p_{k}": v[0] for k, v in cfd_nopad_store.items()},
             **{f"f_{k}": v[1] for k, v in cfd_nopad_store.items()},
             **{f"a_{k}": v[2] for k, v in cfd_nopad_store.items()})
    timing["sweep"] = time.perf_counter() - t_phase
    t_phase = time.perf_counter()

    # CFD locking flags and mean responses from the deployed classification table
    locking_cfd = load_locking_table()
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    cfd_f_p_cases, cfd_sync_cases, cfd_omega_cases, cfd_r_line_cases = [], [], [], []
    for a_str in AMPLITUDES:
        cfd = amplitudes_cfd[a_str]
        f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
        rows = [locking_cfd[(a_str, float(f_p))] for f_p in f_p_cfd]
        cfd_f_p_cases.append(f_p_cfd)
        cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
        cfd_omega_cases.append(np.array([row["omega_osc"] / F_B for row in rows], dtype=float))
        cfd_r_line_cases.append(np.array([row["r_line"] for row in rows], dtype=float))
        print(f"  CFD A{a_str}: locked {int(cfd_sync_cases[-1].sum())}/{len(f_p_cfd)} "
              f"(deployed Herrmann classification)")

    # CFD response surface (peak-to-peak of every case) and the model response surface
    delta_cl_cfd = np.stack([np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).max(axis=1)
                             - np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).min(axis=1)
                             for key in AMPLITUDES])

    # response surfaces and Arnold tongue diagrams as paper and slidev (dark background) versions
    amplitudes_sweep_deg = [float(a) for a in AMPLITUDES_SWEEP]
    for slidev in (False, True):
        figure_dir = SLIDEV_DIR if slidev else FIG_DIR_PADDLED
        plot_response_surface(delta_cl_model, f_p_values, amplitudes_sweep_deg,
                              join(figure_dir, "response_surface_model.png"),
                              "Stuart-Landau (extended)", slidev=slidev)
        # the comparison response surface stays on the CFD-matched sub-range (restart log 18):
        # the frequencies [3, 29] Hz and the five CFD amplitudes keep the 3D panels aligned; the
        # extrapolated surface lives in response_surface_model.png (full grid, all 8 amplitudes)
        cfd_range = (f_p_values >= 3.0) & (f_p_values <= 29.0)
        plot_response_surface_comparison(delta_cl_cfd,
                                         np.asarray(amplitudes_cfd[AMPLITUDES[0]]["f_p"], dtype=float),
                                         delta_cl_model[:5, cfd_range], f_p_values[cfd_range],
                                         amplitudes_deg, amplitudes_deg,
                                         join(figure_dir, "response_surface_comparison.png"),
                                         slidev=slidev)
        # the model map covers all eight amplitudes including the extrapolated rows: the
        # paper variant belongs to the extrapolation subdirectory, the slidev variant stays
        # flat in slidev/
        arnold_model_path = (join(figure_dir, "extrapolation", "Arnold_tongue_model.png")
                             if not slidev else join(figure_dir, "Arnold_tongue_model.png"))
        plot_arnold_tongue(arnold_f_p_model, arnold_sync_model, amplitudes_sweep_deg,
                           arnold_model_path, slidev=slidev, ylim=0.45, slopes=slopes,
                           xlim=(f_p_values.min() / F_B, f_p_values.max() / F_B))
        plot_arnold_tongue_comparison(cfd_f_p_cases, cfd_sync_cases, arnold_f_p_model[:5],
                                      arnold_sync_model_cfd_length[:5], amplitudes_deg[:5],
                                      join(figure_dir, "Arnold_tongue_CFD_comparison.png"),
                                      slidev=slidev)
        for reference_lines in (True, False):
            suffix = "" if reference_lines else "_no_lines"
            plot_mean_response_comparison(cfd_f_p_cases, cfd_omega_cases, cfd_sync_cases,
                                          f_p_values, model_omega_cfd_length,
                                          arnold_sync_model_cfd_length, amplitudes_deg,
                                          join(figure_dir, f"herrmann_mean_frequency_response_comparison{suffix}.png"),
                                          r"$f_{c_L} \, / \, f_b \quad [-]$",
                                          "Stuart-Landau (extended)",
                                          reference_lines=reference_lines, slidev=slidev)
        for reference_lines in (True, False):
            suffix = "" if reference_lines else "_no_lines"
            plot_mean_response_comparison(cfd_f_p_cases, cfd_r_line_cases, cfd_sync_cases,
                                          f_p_values, model_r_line_cfd_length,
                                          arnold_sync_model_cfd_length, amplitudes_deg,
                                          join(figure_dir, f"herrmann_mean_amplitude_response_comparison{suffix}.png"),
                                          r"$r_{c_L} \quad [-]$",
                                          "Stuart-Landau (extended)",
                                          reference_lines=reference_lines, slidev=slidev)
        plot_arnold_tongue_analytic(cfd_f_p_cases, cfd_sync_cases, amplitudes_deg, slopes,
                                    join(figure_dir, "Arnold_tongue_analytic.png"), slidev=slidev)

        # the Arnold figures are padding-independent (the classification is computed from the
        # time series) - they are duplicated into no_zero_padding/ so that the directory mirrors
        # the padded set
        src_dir = SLIDEV_DIR if slidev else FIG_DIR_PADDLED
        dst_dir = SLIDEV_DIR_NOPAD if slidev else FIG_DIR_NOPAD
        for name in ("Arnold_tongue_model.png", "Arnold_tongue_CFD_comparison.png",
                     "Arnold_tongue_analytic.png"):
            # the paper variant of the model tongue lives in extrapolation/, the slidev
            # variant stays flat in slidev/; their no-padding mirrors keep the same layout
            if name == "Arnold_tongue_model.png" and not slidev:
                src_name = join("extrapolation", name)
                dst_name = join("extrapolation", name)
            else:
                src_name = name
                dst_name = name
            copy(join(src_dir, src_name), join(dst_dir, dst_name))

    # tables, identification report and readme (the coefficients CSV was written after the fits)
    locking_path = write_locking_csv(f_p_values, cls_by_amplitude, amplitudes_deg)
    coefficients_path = join(SAVE_DIR, "identified_coefficients.csv")
    widths_path = write_tongue_widths_csv(widths11)
    match12_path = write_match_csv("12", match12)
    match21_path = write_match_csv("21", match21)
    nonres_path = write_nonresonant_csv(nonres, nonres_per_case)
    counts = [{"amplitude": amplitude, "model_ext": int(arnold_sync_model[j].sum()),
               "model_cfd": int(arnold_sync_model_cfd_length[j].sum()),
               "cfd": int(cfd_sync_cases[j].sum())} for j, amplitude in enumerate(amplitudes_deg)]
    identification_report = {
        "unforced": {"lam": lam, "omega": omega, "beta": beta, "fit_rmse": fit_rmse,
                     "r_star": r_star, "f_lc": omega / (2.0 * np.pi),
                     "a_b0": a_b0},
        "coefficients": coefficients,
        "tongue_widths_11": widths11,
        "slopes_Hz_per_deg": slopes,
        "match_12": match12,
        "match_21": match21,
        "sideband_calibration": f01_report,
        "relaxation_calibration": relax_report,
        "nonresonant": {"summary": nonres, "per_case": nonres_per_case},
        "counts": counts,
        "tau_settle": tau_settle,
        "timing_s": timing,
        "n_cases": len(AMPLITUDES) * len(f_p_values),
    }
    report_path = write_identification_json(identification_report)
    runtime = time.perf_counter() - t0
    timing["plots"] = runtime - timing["sweep"] - sum(v for k, v in timing.items() if k != "sweep")
    write_readme(runtime, len(AMPLITUDES) * len(f_p_values), lam, omega, beta, f1_1, widths11,
                 f1_2, match12, f2_1, match21, f0_1, f0_0, nonres, relax, a_b0, fit_rmse,
                 timing, counts, tau_settle)
    print(f"tables: {locking_path}, {coefficients_path}, {widths_path}, {match12_path}, "
          f"{match21_path}, {nonres_path}, {report_path}")
    print(f"Done in {runtime:.1f} s -> {SAVE_DIR}")


if __name__ == "__main__":
    main()
