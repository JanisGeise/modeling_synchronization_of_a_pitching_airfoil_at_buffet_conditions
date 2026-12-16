r"""
    Implements the forced Stuart-Landau model of the buffet lift response with pitching, fitted
    on the URANS data: the unforced parameters (:math:`\lambda`, :math:`\omega`, :math:`\beta`)
    are identified from the unpitched buffet simulation via a Hilbert-transform analysis (the
    joint regression of the library ``[z, |z|^2 z]`` of the ``stuart-landau_tests.ipynb``
    notebook is ill-conditioned on limit-cycle data, so a well-posed constrained identification
    is used instead: the limit-cycle amplitude fixes :math:`\lambda`, the total phase
    accumulation fixes the limit-cycle frequency and the isochronous case :math:`\beta = 0` is
    used since the instantaneous-frequency diagnostic shows no significant amplitude dependence).
    The pitching forcing follows the hierarchy of Herrmann et al. (2020, "Modeling
    synchronization in forced turbulent oscillator flows", Commun. Phys. 3:195): a purely additive
    drive (their level 2) produces no sidebands, while the quadratic interactions
    :math:`\Delta\alpha_p (F_0 z + F_2 \bar z)` generate the sum and difference sidebands
    :math:`f_b \pm f_p` observed in the CFD spectra; the three magnitudes (phases zero) are
    calibrated against the CFD spectrum of one pitching case, all on the real CFD data.

    The forced oscillator is then solved for the same pitching frequency grid as in
    ``analyze_synchronization_ode.py`` (:math:`A_p = 0.35` deg, 3 - 29 Hz in 0.125 Hz steps,
    extended quasi-steady window), the spectra are computed with the identical pipeline
    (Welch periodogram, 4x zero-padding, energy scaling) and plotted as a waterfall with the
    overlay lines of ``analyze_synchronization_slidev.ipynb``.

    In contrast to the linear forced oscillator, the Stuart-Landau model is a nonlinear
    self-sustained oscillator: it can reproduce the synchronization phenomenology of the CFD
    (1:1 lock-in tongue around :math:`f_p/f_b = 1`, suppression of the buffet peak inside the
    tongue, sidebands :math:`f_p \pm f_b` outside of it). A side-by-side comparison against the
    CFD spectra (from ``run/data/all_cl_and_ffts_scaled_zero_padding.pt``) is written next to
    the model waterfall.

    The plots and the readme (model documentation, fitted parameters incl. the measured runtime)
    are written to ``run/plots/synchronization_analysis_3_stuart_landau_single_harmonic``.

    The Arnold tongue diagrams classify every case with the frequency-locking criterion of
    Herrmann et al. (2020), exactly as deployed for the CFD sweep in the
    ``urans_locking_classification`` directory: the CFD panel is loaded from the deployed
    ``herrmann_locking_table.csv`` and the model cases are classified with the identical
    processing (``utils.classify_locking``), replacing the retired amplitude-based rule.
"""
import time

import numpy as np
import matplotlib.pyplot as plt
import torch as pt

from os import makedirs
from datetime import datetime
from csv import DictReader, DictWriter
from scipy.signal import hilbert, detrend
from matplotlib.colors import LogNorm
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from os.path import abspath, dirname, join, exists

from utils import load_force_coeffs, interpolate_uniform, compute_fft, classify_locking

# validation @ Ma = 0.73 (as in analyze_synchronization.ipynb)
U_INF = 242.16629  # m/s
ALPHA0 = 3.5  # deg
CHORD = 1  # m

# local copies of the drive data (run/data/, gitignored like all of /run/) so the analyses run
# without the external drive mounted; the originals remain on the drive
# (Janis/2D_buffet_simulation/...)
LOCAL_DATA = join(dirname(abspath(__file__)), "..", "run", "data")
# unpitched buffet simulation used to fit the unforced Stuart-Landau parameters
UNPITCHED_DIR = join(LOCAL_DATA, "URANS_2D_Ma0.73_Re3e6", "URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh")
# pitching (mesh motion) simulations: the .pt file provides the CFD spectra for the comparison
PITCHING_DIR = join(LOCAL_DATA, "URANS_2D_Ma0.73_Re3e6_pitching_mesh_motion")
CFD_PT = join(LOCAL_DATA, "all_cl_and_ffts_scaled_zero_padding.pt")

# pitching amplitude of this study and the calibration case of the forcing identification
AMPLITUDE = 0.35  # deg
CFD_KEY = "0.35"
CALIB_CASE = "A0.35_f10"
F_P_CALIB = 10.0  # Hz
# near-resonant case used to identify the radial relaxation scale (f_p ~ f_b)
RES_CASE = "A0.35_f14"
F_P_RES = 14.0  # Hz
# all pitching amplitudes of the parameter study (the coefficients are identified at AMPLITUDE,
# the remaining amplitudes are pure predictions of the model)
AMPLITUDES = ["0.175", "0.35", "0.525", "0.7", "0.875"]

# buffet frequency of the synchronization analysis, used to normalize the waterfall axes
# (consistent with the CFD comparison; the model limit cycle is fitted and sits at 14.71 Hz)
F_B = 14.675  # Hz

# pitching frequency grid, identical to analyze_synchronization_ode.py
F_P_START = 3.0  # Hz
F_P_END = 29.0  # Hz
F_P_STEP = 0.125  # Hz

# analysis windows in the nondimensional time tau = t * u_inf / chord: all fits use the
# quasi-steady window (the constrained identification does not need the growth transient), the
# model is evaluated on the extended window (5x the CFD record, see
# analyze_synchronization_ode.py) and on the CFD-length window for the side-by-side comparison
TSTAR_FIT_UNPITCHED = 300.0        # tau, unforced (lambda, omega) fit window start (settled)
TSTAR_FIT_FORCED = 300.0           # tau, the unforced-fit default of fit_unforced (settled)
TSTAR_START = 143.0                # tau, the BASE analysis window start (shifted by the discard)
TSTAR_END = 2818.0                 # tau, the BASE extended window end (shifted by the discard)
TSTAR_CFD_END = 678.0              # tau, the BASE CFD-length window end (shifted by the discard)
SETTLE_RELAXATION_TIMES = 6.0      # the settling discard in amplitude-relaxation times

# uniform sampling and FFT settings, identical to analyze_synchronization.ipynb
DT = 1e-6  # s
ZERO_PADDING = 4
N_FREQ = 1000

# decimation of the model signals for the frequency-locking classification (the deployed
# criterion decimates the turbulent CFD signals to 5 kHz; the model signals are band-limited by
# construction, so plain slicing is alias-free)
DECIMATION = 200

# deployed CFD classification with the same criterion (Herrmann frequency locking), computed by
# herrmann_synchronization.py - the CFD panel of the Arnold tongue comparison is loaded from
# there instead of re-classifying the spectra with the retired amplitude-based rule
LOCKING_CSV = join(dirname(abspath(__file__)), "..", "run", "plots",
                   "urans_locking_classification", "herrmann_locking_table.csv")

SAVE_DIR = join(dirname(abspath(__file__)), "..", "run", "plots",
                "synchronization_analysis_3_stuart_landau_single_harmonic")
SLIDEV_DIR = join(SAVE_DIR, "slidev")

# use latex fonts (as in the other post-processing scripts)
plt.style.use("default")
plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42, "figure.dpi": 360})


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


def load_cl(load_path: str, tstar_start: float) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Load the lift-coefficient time series of a simulation, remove the initial transient,
    interpolate it to equidistant instants and subtract the mean.

    :param load_path: path to the simulation directory (containing ``postProcessing/forces``)
    :type load_path: str
    :param tstar_start: first nondimensional time :math:`\tau = t U_\infty / c` to keep
    :type tstar_start: float
    :return: equidistant time instants in [s] and the mean-subtracted :math:`c_L` fluctuation
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    cl = load_force_coeffs(load_path, usecols=[0, 4], names=["t", "cy"])

    # remove the transient phase and duplicates (resulting from dt < write precision)
    idx_start = np.argmin(np.abs(np.asarray(cl["t"].values) * U_INF / CHORD - tstar_start))
    cl.drop(list(range(0, idx_start)), inplace=True)
    cl.reset_index(inplace=True, drop=True)

    # interpolate to equidistant instants and subtract the mean
    t, cl_fluc = interpolate_uniform(cl["t"].values, cl["cy"].values, DT)
    return t, cl_fluc - cl_fluc.mean()


def fit_unforced(t: np.ndarray, cl: np.ndarray, tau_start: float = TSTAR_FIT_FORCED) -> tuple[float, float, float, float]:
    r"""
    Identify the unforced Stuart-Landau parameters from one time series via a Hilbert-transform
    analysis, following the idea of ``stuart-landau_tests.ipynb`` but with a well-posed
    constrained identification (the joint regression of the library ``[z, |z|^2 z]`` is
    ill-conditioned here: most samples lie on the limit cycle where both regressors are nearly
    collinear, which lets the fit degenerate):

    - limit-cycle amplitude from the mean envelope of the analytic signal over the quasi-steady
      window, with :math:`\lambda = r_*^2` (the model limit cycle matches the measured amplitude
      by construction);
    - circular frequency from the total phase accumulation over the quasi-steady window,
      :math:`\omega_{LC} = \Delta\varphi / \Delta t`;
    - isochronous limit cycle (:math:`\beta = 0`): the binned diagnostic of the smoothed
      instantaneous frequency against the squared envelope shows no significant amplitude
      dependence within the reliable envelope range (:math:`r^2 \gtrsim 0.45 \lambda`), the
      apparent chirp at small envelopes is phase noise of the transient;
    - validation RMSE of the reconstructed :math:`c_L` on the quasi-steady window (unforced
      simulation started from the measured state, notebook-style).

    :param t: equidistant time instants in [s]
    :type t: np.ndarray
    :param cl: mean-subtracted :math:`c_L` fluctuation
    :type cl: np.ndarray
    :param tau_start: start of the fit window in :math:`\tau` (default: the catalogue convention;
                      a later start excludes the settling tail of the amplitude)
    :type tau_start: float
    :return: squared limit-cycle radius :math:`\lambda` in [-], limit-cycle circular frequency
             :math:`\omega` in [rad/s], dimensionless non-isochronicity ratio
             :math:`\beta=-l_i/l_r` in [-] and the RMSE of the reconstruction on the
             quasi-steady window in [-]
    :rtype: tuple[float, float, float, float]
    """
    # analytic signal, envelope and phase
    z = hilbert(cl)
    r = np.abs(z)
    phi = np.unwrap(np.angle(z))

    # limit-cycle amplitude and frequency over the quasi-steady window
    tau = t * U_INF / CHORD
    stat = tau > tau_start
    r_star = float(np.mean(r[stat]))
    lam = r_star**2
    omega = float((phi[stat][-1] - phi[stat][0]) / (t[stat][-1] - t[stat][0]))
    beta = 0.0

    # notebook-style validation: unforced simulation from the measured state over the quasi-steady window
    z_stat = z[stat]
    # This is unforced: f1=p=q=0, so the drive term is zero for any fp and amplitude.
    # The settled unforced data contain no disturbance from which to identify amplitude recovery.
    # relax scales radial recovery toward the limit cycle, so use 1 as the unscaled default here;
    # it is not an empirically identified recovery rate (the scale is fitted from forced cases).
    sol = solve_ivp(rhs, (t[stat][0], t[stat][-1]), [float(np.real(z_stat[0])), float(np.imag(z_stat[0]))],
                    t_eval=t[stat], args=(lam, omega, beta, 0.0, 0.0, 0.0, 1.0, 1.0, AMPLITUDE), method="DOP853",
                    rtol=1e-8, atol=1e-10)
    rmse = float(np.sqrt(np.mean((cl[stat] - sol.y[0])**2)))
    return lam, omega, beta, rmse


def fit_forcing(f_p_ref: float, lam: float, omega: float, beta: float) -> tuple[float, float, float]:
    r"""
    Identify the magnitudes of the forcing coefficients :math:`F_1` and :math:`F_0` from the real
    CFD spectra (feature-based identification in the spirit of Herrmann et al. 2020): the CFD peak
    amplitudes of the forced response :math:`a_p`, the sum sideband :math:`a_\mathrm{sum}` (at
    :math:`f_b + f_p`) and the difference sideband :math:`a_\mathrm{diff}` (at :math:`f_b - f_p`)
    of the calibration case are reproduced by the model spectrum through a Nelder-Mead calibration
    of the two magnitudes. The phases are set to zero, since the spectra constrain magnitudes
    only. The conjugate coupling :math:`F_2` is set to zero: with the real (sinusoidal) driving it
    is redundant with :math:`F_0` (both generate both sidebands), and a large :math:`F_2` acts as
    parametric pumping that produces a spurious subharmonic lock-on at :math:`f_p/2` near
    :math:`\omega_p \approx 2 \omega_{LC}` which the CFD does not show.

    :param f_p_ref: pitching frequency of the calibration case in [Hz]
    :type f_p_ref: float
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` from the unforced fit in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :return: magnitudes of :math:`F_1` and :math:`F_0` in [1/(s deg)] and the fixed
             :math:`F_2 = 0`
    :rtype: tuple[float, float, float]
    """
    # CFD targets: physical peak amplitudes of the calibration case (from the precomputed spectra)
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

    targets = np.array([phys_peak_cfd(f_p_ref), phys_peak_cfd(F_B + f_p_ref),
                        phys_peak_cfd(F_B - f_p_ref)])

    # model evaluation on the CFD-length window of the calibration case
    t_eval = np.arange(0.0, TSTAR_CFD_END * CHORD / U_INF, DT)
    idx_window = (t_eval * U_INF / CHORD > TSTAR_START) & (t_eval * U_INF / CHORD <= TSTAR_CFD_END)

    def loss(theta: np.ndarray) -> float:
        f1, f0, f2 = float(theta[0]), float(theta[1]), 0.0
        sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [np.sqrt(lam), 0.0], t_eval=t_eval,
                        args=(lam, omega, beta, f1, f0 + f2, f0 - f2, f_p_ref, 1.0, AMPLITUDE),
                        method="DOP853", rtol=1e-8, atol=1e-10)
        if (not sol.success) or (not np.all(np.isfinite(sol.y[0]))) or np.max(np.abs(sol.y[0])) > 10.0:
            return 1e6
        cl_model = sol.y[0][idx_window]
        f_cl_m, a_cl_m = compute_spectrum(cl_model)
        energy_m = float(((cl_model - cl_model.mean())**2).sum())
        t_model = float(len(cl_model) * DT)

        def phys_peak_model(f_target: float, half: float = 0.4) -> float:
            msk = np.abs(f_cl_m - f_target) < half
            if not msk.any():
                return 0.0
            return float(np.sqrt(2.0 * a_cl_m[msk].max() * energy_m / t_model))

        model_peaks = np.array([phys_peak_model(f_p_ref), phys_peak_model(F_B + f_p_ref),
                                phys_peak_model(F_B - f_p_ref)])
        return float(np.sum(np.log(np.maximum(model_peaks, 1e-12) / np.maximum(targets, 1e-12))**2))

    result = minimize(loss, x0=np.array([4.7, 13.7]), method="Nelder-Mead",
                      options={"maxiter": 60, "xatol": 1e-2, "fatol": 1e-4})
    f1, f0 = float(result.x[0]), float(result.x[1])
    print(f"  calibration: targets a_p/a_sum/a_diff = {targets[0]:.3e}/{targets[1]:.3e}/{targets[2]:.3e}, "
          f"loss = {result.fun:.3f}")
    return f1, f0, 0.0


def fit_relaxation_scale(f_p_res: float, lam: float, omega: float, beta: float, f1: float,
                         f0: float, f2: float) -> float:
    r"""
    Identify the radial relaxation scale :math:`s` from the bounded near-resonance response of the
    real CFD data. The unforced identification excludes the growth transient (quasi-steady data
    only), so the amplitude relaxation rate is not observable there and the nearly neutral value
    :math:`\lambda` would leave the resonance unbounded. Following the feature-based spirit of
    Herrmann et al. (2020) - whose :math:`\sigma_r` is identified from the growth transient - the
    scale :math:`s` is calibrated such that the model reproduces the CFD peak amplitude of the
    forced response at the near-resonant case :math:`f_p \approx f_b`. The scaling
    :math:`(\lambda, l) \rightarrow s (\lambda, l)` leaves the limit cycle and the far-detuned
    response untouched.

    :param f_p_res: pitching frequency of the near-resonant calibration case in [Hz]
    :type f_p_res: float
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` from the unforced fit in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1: identified magnitude of the direct drive :math:`F_1` in [1/(s deg)]
    :type f1: float
    :param f0: identified magnitude of the sum-sideband coupling :math:`F_0` in [1/(s deg)]
    :type f0: float
    :param f2: identified magnitude of the difference-sideband coupling :math:`F_2` in [1/(s deg)]
    :type f2: float
    :return: radial relaxation scale :math:`s`
    :rtype: float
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
    t_eval = np.arange(0.0, TSTAR_CFD_END * CHORD / U_INF, DT)
    idx_window = (t_eval * U_INF / CHORD > TSTAR_START) & (t_eval * U_INF / CHORD <= TSTAR_CFD_END)

    def loss(theta: np.ndarray) -> float:
        relax = 10.0**float(theta[0])
        sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [np.sqrt(lam), 0.0], t_eval=t_eval,
                        args=(lam, omega, beta, f1, f0 + f2, f0 - f2, f_p_res, relax, AMPLITUDE),
                        method="DOP853", rtol=1e-8, atol=1e-10)
        if (not sol.success) or (not np.all(np.isfinite(sol.y[0]))) or np.max(np.abs(sol.y[0])) > 10.0:
            return 1e6
        cl_model = sol.y[0][idx_window]
        f_cl_m, a_cl_m = compute_spectrum(cl_model)
        energy_m = float(((cl_model - cl_model.mean())**2).sum())
        t_model = float(len(cl_model) * DT)
        msk_m = np.abs(f_cl_m - f_p_res) < 0.4
        if not msk_m.any():
            return 1e6
        model_peak = float(np.sqrt(2.0 * a_cl_m[msk_m].max() * energy_m / t_model))
        return float(np.log(model_peak / target)**2)

    result = minimize(loss, x0=np.array([3.8]), method="Nelder-Mead",
                      options={"maxiter": 30, "xatol": 1e-2, "fatol": 1e-4})
    relax = 10.0**float(result.x[0])
    print(f"  relaxation-scale calibration: target a_p(f_p = {f_p_res:.0f} Hz) = {target:.3e}, "
          f"loss = {result.fun:.3f}")
    return relax


def rhs(t: float, state: np.ndarray, lam: float, omega: float, beta: float, f1: float,
        p: float, q: float, f_p: float, relax: float, amplitude: float) -> list[float]:
    r"""
    Right-hand side of the modified (forced) Stuart-Landau oscillator
    :math:`\dot z = [s(\lambda-|z|^2)+i(\omega+s\beta(|z|^2-\lambda))]z + g(z, t)` with the forcing
    :math:`g = \Delta\alpha_p(t) (F_1 + F_0 z + F_2 \bar z)` (Herrmann et al. 2020, Eq. (4) for a
    single real harmonic): :math:`F_1` is the direct drive (response at :math:`f_p`), while
    :math:`F_0 z` and :math:`F_2 \bar z` are the quadratic interactions generating the sum and
    difference sidebands :math:`f_b \pm f_p`. The combinations :math:`p = F_0 + F_2` and
    :math:`q = F_0 - F_2` act on the real and imaginary parts of :math:`z`; the coefficients are
    real (phases zero). Here :math:`\omega` is the unforced limit-cycle frequency and
    :math:`\beta=-l_i/l_r`, so :math:`\dot\theta=\omega+s\beta(r^2-\lambda)` matches the
    classical phase equation. The radial relaxation is scaled by ``relax``: the scaling
    :math:`(\lambda, l) \rightarrow s (\lambda, l)` leaves the limit cycle (amplitude
    :math:`\sqrt{\lambda}`, frequency) and the far-detuned response untouched, but shortens the
    amplitude relaxation time and thereby bounds the resonant response.

    :param t: time instant :math:`t` in [s]
    :type t: float
    :param state: state vector :math:`[\operatorname{Re} z, \operatorname{Im} z]`
    :type state: np.ndarray
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1: magnitude of the direct drive :math:`F_1` in [1/(s deg)]
    :type f1: float
    :param p: combination :math:`p = F_0 + F_2` in [1/(s deg)]
    :type p: float
    :param q: combination :math:`q = F_0 - F_2` in [1/(s deg)]
    :type q: float
    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param amplitude: pitching amplitude :math:`A_p` in [deg]
    :type amplitude: float
    :return: time derivative of the state vector
    :rtype: list[float]
    """
    x, y = state
    r2 = x**2 + y**2
    drive = amplitude * np.sin(2.0 * np.pi * f_p * t)
    angular = omega + relax * beta * (r2 - lam)
    return [(relax * (lam - r2)) * x - angular * y
            + (np.real(f1) + np.real(p) * x - np.imag(q) * y) * drive,
            (relax * (lam - r2)) * y + angular * x
            + (np.imag(f1) + np.imag(p) * x + np.real(q) * y) * drive]


def solve_case(f_p: float, t_eval: np.ndarray, lam: float, omega: float, beta: float,
               f1: float, f0: float, f2: float, relax: float, amplitude: float) -> np.ndarray:
    r"""
    Integrate the modified (forced) Stuart-Landau oscillator for one pitching frequency, starting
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
    :param f1: magnitude of the direct drive :math:`F_1` in [1/(s deg)]
    :type f1: float
    :param f0: magnitude of the sum-sideband coupling :math:`F_0` in [1/(s deg)]
    :type f0: float
    :param f2: magnitude of the difference-sideband coupling :math:`F_2` in [1/(s deg)]
    :type f2: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param amplitude: pitching amplitude :math:`A_p` in [deg]
    :type amplitude: float
    :return: :math:`c_L(t) = \operatorname{Re} z(t)` at the evaluation instants (mean-subtracted)
    :rtype: np.ndarray
    """
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [np.sqrt(lam), 0.0], t_eval=t_eval,
                    args=(lam, omega, beta, f1, f0 + f2, f0 - f2, f_p, relax, amplitude),
                    method="DOP853", rtol=1e-8, atol=1e-10)
    assert sol.success, f"Integration failed for f_p = {f_p} Hz: {sol.message}"
    # copy the solution, since the view would keep the full solver buffer alive
    return sol.y[0].copy()


def compute_spectrum(cl: np.ndarray, energy: float | None = None,
                     zero_padding: int = ZERO_PADDING) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the energy-scaled FFT of one c_L signal with the identical pipeline as
    ``analyze_synchronization.ipynb``: Welch periodogram (boxcar window, nperseg = N),
    4x zero-padding, scaled with the energy of the signal.

    :param cl: (quasi-steady) c_L values at equidistant instants
    :type cl: np.ndarray
    :param energy: reference energy for the scaling; if None, the energy of the signal itself is
                   used (notebook convention). A fixed reference energy makes the spectra of
                   different cases comparable in absolute amplitude.
    :type energy: float | None
    :param zero_padding: zero-padding factor of the FFT (4 = catalogue convention; 1 = no
                         zero-padding, raw resolution)
    :type zero_padding: int
    :return: frequencies in [Hz] and energy-scaled amplitudes (first ``N_FREQ`` bins)
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    f_cl, a_cl = compute_fft(cl, DT, zero_padding=zero_padding)

    # scale wrt the energy of the signal (as in the notebook); the slices are copied, since numpy
    # views would keep the full-length FFT buffers of every case alive (memory leak over the sweep).
    # the bin count adapts to the record length, so the spectra always cover the waterfall range
    a_cl /= ((cl - cl.mean())**2).sum() if energy is None else energy
    n_bins = max(N_FREQ, int(np.ceil(2.1 * F_B * zero_padding * len(cl) * DT)) + 1)
    return f_cl[:n_bins].copy(), a_cl[:n_bins].copy()


def classify_model_case(cl_window: np.ndarray, f_p: float) -> dict:
    """
    Apply the frequency-locking synchronization criterion of Herrmann et al. (2020) to one model
    :math:`c_L` window (identical processing as the deployed CFD classification in
    ``urans_locking_classification/herrmann_synchronization.py``: linear detrend, decimation to
    5 kHz, Hann-windowed zero-padded band spectrum, forced-family isolation, dominant-peak
    branch and phase-drift test). The model signals are band-limited by construction (limit
    cycle, forcing and their nonlinear mixing products only, no turbulent background), so plain
    slicing decimation is alias-free and much cheaper than the FIR decimation required for the
    turbulent CFD signals.

    :param cl_window: :math:`c_L` values of the (quasi-steady) window at equidistant instants
    :type cl_window: np.ndarray
    :param f_p: pitching frequency of the case in [Hz]
    :type f_p: float
    :return: classification dictionary of ``utils.classify_locking``
    :rtype: dict
    """
    x = detrend(cl_window, type="linear")
    x_dec = x[::DECIMATION]
    t_window = len(cl_window) * DT
    return classify_locking(x_dec, 1.0 / (DT * DECIMATION), t_window, f_p, F_B)


def load_locking_table() -> dict:
    """
    Load the deployed CFD classification of the pitching sweep (Herrmann frequency-locking
    criterion, computed by ``herrmann_synchronization.py`` in the ``urans_locking_classification``
    directory) from its CSV table. The CFD panel of the Arnold tongue comparison is taken from
    this table instead of re-classifying the stored spectra with the retired amplitude-based
    rule, so both panels of the comparison use one and the same criterion.

    :return: classification rows keyed by ``(amplitude string, pitching frequency in [Hz])``
    :rtype: dict
    """
    locking = {}
    with open(LOCKING_CSV) as f_in:
        for row in DictReader(f_in):
            key = (f"{float(row['amp_deg']):g}", float(row["f_p_Hz"]))
            locking[key] = {"branch": row["branch"], "locked": row["locked"] == "True",
                            "omega_osc": float(row["omega_osc_Hz"]), "r_line": float(row["r_line"]),
                            "near_degenerate": row["near_degenerate"] == "True"}
    return locking


def draw_overlay_lines(ax: plt.Axes, label: bool = True, fb_color: str = "white") -> None:
    r"""
    Draw the overlay lines of the deployed sweep figures on one axes, with the main frequency
    families (notation follows Herrmann et al. Fig. 2b where the same family is shown):

    - :math:`f_{c_L} = f_b` (dotted, ``fb_color``) - response fundamental (Herrmann
      :math:`\Omega = \omega`),
    - :math:`f_{c_L} = n f_p` (red, dashed) - forcing harmonics (Herrmann :math:`m \omega_f`),
    - :math:`f_{c_L} = f_b + f_p` (orange, dash-dotted) - sum sideband of the buffet fundamental
      (Herrmann :math:`\omega + \omega_f`, i.e. the :math:`n=m=1` member),
    - :math:`f_{c_L} = |n f_b - f_p|$ (blue, dashed, :math:`n = 1, 2, 3`) - difference sidebands
      around the buffet harmonics (family :math:`n f_b \pm f_p`). The :math:`n=1` member coincides
      with Herrmann's :math:`\omega - \omega_f`; for :math:`n>1` this indexes the buffet harmonic
      (not Herrmann's :math:`|f_b - m f_p|`, which indexes the forcing harmonic). The absolute
      value folds the positive-frequency image at :math:`f_p = f_b`.

    The labels for the legend are only attached if ``label`` is set, so that multi-panel figures
    do not collect duplicate legend entries.

    :param ax: axes to draw the lines on
    :type ax: plt.Axes
    :param label: attach the legend labels to the lines
    :type label: bool
    :param fb_color: color of the :math:`f_{c_L} = f_b` line (black reads better over the bright
                     spectral peak of the paper figures, white over the dark slidev styling)
    :type fb_color: str
    :return: None
    :rtype: None
    """
    # mark f_cl = f_b
    ax.axhline(y=1, color=fb_color, linestyle=":", label="$f_{c_L} = f_b$" if label else None)

    # harmonics of the pitching frequency (n:1 lock-in tongues); the lines are drawn to
    # x = 2.5 so that they cover the complete plot up to an ordinate limit of 2.5 (owner
    # request 2026-12-16; the axes clip them)
    ax.plot([0, 2.5], [0, 2.5], color="red", linestyle="--")
    ax.plot([0, 2.5], [0, 5.0], color="red", linestyle="--")
    ax.plot([0, 2.5], [0, 10.0], color="red", linestyle="--")
    ax.plot([0, 2.5], [0, 7.5], color="red", linestyle="--", label=r"$f_{c_L} = n f_p$" if label else None)
    ax.plot([0, 2.5], [0, 12.5], color="red", linestyle="--")

    # sum sideband of the buffet fundamental and the forcing (Herrmann's omega + omega_f)
    ax.plot([0, 2.5], [1, 3.5], color="orange", linestyle="-.",
            label=r"$f_{c_L} = f_b + f_p$" if label else None)

    # difference sidebands around the buffet harmonics (family n*f_b +/- f_p): n=1 is Herrmann's
    # omega - omega_f, n>1 indexes the buffet harmonic (distinct from |f_b - m*f_p|, which indexes
    # the forcing harmonic). The absolute value folds the positive-frequency image at f_p = f_b.
    x = np.array([0.0, 1.0, 2.5])
    ax.plot(x, np.abs(1.0 - x), color="blue", linestyle="--",
            label=r"$f_{c_L} = |n f_b - f_p|$" if label else None)
    ax.plot(x, np.abs(2.0 - x), color="blue", linestyle="--")
    ax.plot(x, np.abs(3.0 - x), color="blue", linestyle="--")


def finalize_waterfall(ax: plt.Axes, ylim: float = 2.0,
                       xlim: tuple = (0.2, 2.02)) -> None:
    """
    Apply the shared layout of the waterfall plots (labels, limits, legend position).

    :param ax: axes of the waterfall plot
    :type ax: plt.Axes
    :param ylim: upper limit of the ordinate :math:`f_{c_L} / f_b`; the default 2 shows the
                 first lock-in tongue, larger values expose the higher harmonics / sidebands
    :type ylim: float
    :param xlim: limits of the abscissa :math:`f_p / f_b`
    :type xlim: tuple
    :return: None
    :rtype: None
    """
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    ax.set_ylim(0, ylim)
    ax.set_xlim(*xlim)


def expand_frequency_axes(f_p_values: np.ndarray, f_cl: np.ndarray,
                          a_cl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Expand the pitching frequencies and the FFT frequencies to the dimensions of the amplitude
    matrix (N_frequencies_pitching, N_frequencies_cl). The FFT frequencies may be given either as
    a 1D array (identical for all cases, e.g. from ``compute_spectrum``) or as a 2D array with one
    (identical) row per case (e.g. the stored CFD spectra of the ``.pt`` file).

    :param f_p_values: pitching frequencies in [Hz], shape (N_frequencies_pitching,)
    :type f_p_values: np.ndarray
    :param f_cl: FFT frequencies in [Hz], shape (N_frequencies_cl,) or
                 (N_frequencies_pitching, N_frequencies_cl)
    :type f_cl: np.ndarray
    :param a_cl: amplitude matrix defining the target shape
    :type a_cl: np.ndarray
    :return: frequency axes normalized by :math:`f_b`, matching the shape of the amplitude matrix
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    f_p_values, f_cl = np.asarray(f_p_values), np.asarray(f_cl)
    freqs_p = np.repeat(f_p_values[:, None], a_cl.shape[1], axis=1)
    if f_cl.ndim == 1:
        freqs_cl = np.tile(f_cl, (a_cl.shape[0], 1))
    else:
        freqs_cl = f_cl
    return freqs_p / F_B, freqs_cl / F_B


def plot_waterfall(f_p_values: np.ndarray, f_cl: np.ndarray, a_cl: np.ndarray, save_path: str,
                   overlay: bool = True, slidev: bool = False,
                   norm_limits: tuple = (5e-9, 1e-6), ylim: float = 2.0,
                   fb_color: str = "white", xlim: tuple = (0.2, 2.02)) -> None:
    """
    Plot the waterfall (pcolormesh) of the energy-scaled model spectra versus the pitching
    frequency, optionally with the overlay lines of ``analyze_synchronization_slidev.ipynb``.
    The paper variant is exported as PNG and vector PDF with a light styling, the slidev variant
    as PNG with a dark styling and a transparent background (the presentation theme shows
    through).

    :param f_p_values: pitching frequencies of the sweep in [Hz]
    :type f_p_values: np.ndarray
    :param f_cl: frequencies of the spectra in [Hz], shape (N_frequencies_pitching, N_frequencies_cl)
    :type f_cl: np.ndarray
    :param a_cl: energy-scaled amplitudes of the spectra, shape (N_frequencies_pitching, N_frequencies_cl)
    :type a_cl: np.ndarray
    :param save_path: path to save the figure to
    :type save_path: str
    :param overlay: draw the overlay lines and the legend
    :type overlay: bool
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :param norm_limits: color-scale limits; without zero-padding the line energy sits in ~4x
                        fewer bins, so the no-padding variants use 4x higher limits
    :type norm_limits: tuple
    :param ylim: upper limit of the ordinate :math:`f_{c_L} / f_b` (default 2 = first lock-in
                 tongue; larger values expose the higher harmonics and sidebands)
    :type ylim: float
    :param fb_color: color of the :math:`f_{c_L} = f_b` overlay line
    :type fb_color: str
    :param xlim: limits of the abscissa :math:`f_p / f_b`
    :type xlim: tuple
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 3))

    # expand the frequency axes to match the dimensions of the amplitudes
    freqs_p, freqs_cl = expand_frequency_axes(f_p_values, f_cl, a_cl)
    # rasterized=True: the mesh is embedded as ONE controlled-resolution raster in the PDF
    # (deployment convention of the FFT waterfall figures; without it the PDF carries ~200k
    # vector quads, which bloats the file and renders with visible quad seams)
    ax.pcolormesh(freqs_p, freqs_cl, a_cl, norm=LogNorm(vmin=norm_limits[0], vmax=norm_limits[1], clip=True),
                  rasterized=True)
    if overlay:
        draw_overlay_lines(ax, fb_color=fb_color)
    legend = fig.legend(loc="upper center", ncols=4) if overlay else None
    finalize_waterfall(ax, ylim, xlim)

    fig.tight_layout()
    if overlay:
        # dynamic legend-bbox top margin (the Arnold-map pattern): the axes start just below
        # the legend instead of a fixed 0.86 band, which left a lot of white space
        fig.canvas.draw()
        bbox = legend.get_window_extent()
        fig.subplots_adjust(top=max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.03))
    else:
        fig.subplots_adjust(top=0.94)
    export_figure(save_path, slidev)
    plt.close(fig)


def plot_comparison(cfd_f_p: np.ndarray, cfd_f_cl: np.ndarray, cfd_a_cl: np.ndarray,
                    model_f_p: np.ndarray, model_f_cl: np.ndarray, model_a_cl: np.ndarray,
                    save_path: str, overlay: bool = True, slidev: bool = False,
                    norm_limits: tuple = (1e-9, 1e-6)) -> None:
    """
    Plot the CFD spectra (from the pitching mesh-motion study) and the Stuart-Landau model
    spectra in two stacked rows with a shared color scale, shared x- and y-axes (the axis labels of
    the top panel are suppressed; no panel titles - the panels are identified in the readme) and,
    optionally, the overlay lines of ``analyze_synchronization_slidev.ipynb`` with the legend above
    the panels. The paper variant is exported as PNG and vector PDF with a light styling, the
    slidev variant as PNG with a dark styling and a transparent background (the presentation theme
    shows through).

    :param cfd_f_p: pitching frequencies of the CFD cases in [Hz]
    :type cfd_f_p: np.ndarray
    :param cfd_f_cl: frequencies of the CFD spectra in [Hz], shape (N_cases, N_frequencies_cl)
    :type cfd_f_cl: np.ndarray
    :param cfd_a_cl: energy-scaled amplitudes of the CFD spectra, shape (N_cases, N_frequencies_cl)
    :type cfd_a_cl: np.ndarray
    :param model_f_p: pitching frequencies of the model sweep in [Hz]
    :type model_f_p: np.ndarray
    :param model_f_cl: frequencies of the model spectra in [Hz], shape (N_cases, N_frequencies_cl)
    :type model_f_cl: np.ndarray
    :param model_a_cl: energy-scaled amplitudes of the model spectra, shape (N_cases, N_frequencies_cl)
    :type model_a_cl: np.ndarray
    :param save_path: path to save the figure to
    :type save_path: str
    :param overlay: draw the overlay lines and the legend
    :type overlay: bool
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, axes = plt.subplots(2, 1, figsize=(6, 6.6), sharex=True, sharey=True)
    panels = [(cfd_f_p, cfd_f_cl, cfd_a_cl),
              (model_f_p, model_f_cl, model_a_cl)]

    for j, (ax, (f_p_values, f_cl, a_cl)) in enumerate(zip(axes, panels)):
        # expand the frequency axes to match the dimensions of the amplitudes
        freqs_p, freqs_cl = expand_frequency_axes(f_p_values, f_cl, a_cl)
        # rasterized=True: one controlled-resolution raster for the mesh in the PDF (deployment
        # convention of the FFT waterfall figures, see plot_waterfall)
        ax.pcolormesh(freqs_p, freqs_cl, a_cl,
                      norm=LogNorm(vmin=norm_limits[0], vmax=norm_limits[1], clip=True), rasterized=True)
        if overlay:
            # only the first panel attaches the legend labels (avoids duplicate entries)
            draw_overlay_lines(ax, label=ax is axes[0])
        finalize_waterfall(ax)
        # shared axes, no panel titles: per-panel labels are suppressed - the figure carries one
        # supylabel for both panels and the bottom panel the shared x-label (notebook convention)
        ax.set_xlabel("")
        ax.set_ylabel("")

    axes[1].set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    fig.supylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    legend = fig.legend(loc="upper center", ncols=4) if overlay else None
    fig.tight_layout()
    if overlay:
        # dynamic legend-bbox top margin: the panels start just below the legend
        fig.canvas.draw()
        bbox = legend.get_window_extent()
        fig.subplots_adjust(top=max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.03),
                            hspace=0.12, left=0.13)
    else:
        fig.subplots_adjust(top=0.95, hspace=0.12, left=0.13)
    export_figure(save_path, slidev)
    plt.close(fig)


def draw_arnold_tongue(ax: plt.Axes, f_p_cases: list[np.ndarray], sync_cases: list[np.ndarray],
                       amplitudes: list[float], label: bool, markersize: float,
                       ylim: float = 0.3) -> None:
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
    :return: None
    :rtype: None
    """
    for j, (f_p, sync) in enumerate(zip(f_p_cases, sync_cases)):
        f_p = np.asarray(f_p, dtype=float)
        sync = np.asarray(sync, dtype=bool)
        y = amplitudes[j] / ALPHA0
        lbl = label and j == 0
        ax.scatter(f_p[sync] / F_B, np.full(int(sync.sum()), y), marker="o", color="C0", s=markersize,
                   label=r"$\mathrm{synchronization}$" if lbl else None)
        ax.scatter(f_p[~sync] / F_B, np.full(int((~sync).sum()), y), marker="x", color="red", s=markersize,
                   label=r"$\mathrm{no~synchronization}$" if lbl else None)
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_xlim(0.2, 2)
    ax.set_ylim(0, ylim)


def plot_arnold_tongue(f_p_cases: list[np.ndarray], sync_cases: list[np.ndarray],
                       amplitudes: list[float], save_path: str, markersize: float = 10.0,
                       slidev: bool = False, ylim: float = 0.3,
                       slopes: dict | None = None, xlim: tuple | None = None) -> None:
    """
    Plot the Arnold tongue diagram of the model sweep (all pitching amplitudes) with the layout of
    ``analyze_synchronization.ipynb``. The paper variant is exported as PNG and vector PDF with a
    light styling, the slidev variant as PNG with a dark styling and a transparent background (the
    presentation theme shows through).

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
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 1.9))
    if slopes is not None:
        # the analytic lock-in wedges beneath the markers (the style of the CFD overlay figure:
        # shaded wedges plus thin flank lines, built from the identified tongue slopes)
        a_deg = np.linspace(0.0, ylim * ALPHA0, 60)
        tongues = [("1:1", F_B, slopes["1:1"], "tab:blue"),
                   ("2:1", F_B / 2.0, slopes["2:1"], "tab:orange"),
                   ("1:2", 2.0 * F_B, slopes["1:2"], "tab:green")]
        for name, center, k, color in tongues:
            ax.fill_betweenx(a_deg / ALPHA0, (center - k * a_deg) / F_B,
                             (center + k * a_deg) / F_B,
                             color=color, alpha=0.30, linewidth=0, zorder=1)
            for sign in (-1.0, 1.0):
                ax.plot((center + sign * k * a_deg) / F_B, a_deg / ALPHA0, color=color,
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


def plot_arnold_tongue_comparison(cfd_f_p_cases: list[np.ndarray], cfd_sync_cases: list[np.ndarray],
                                  model_f_p_cases: list[np.ndarray], model_sync_cases: list[np.ndarray],
                                  amplitudes: list[float], save_path: str,
                                  slidev: bool = False) -> None:
    """
    Plot the Arnold tongue diagram of the CFD cases (from the precomputed spectra of the pitching
    mesh-motion study) and of the model sweep in two stacked panels with shared x- and y-axes and
    a single supylabel (per-panel labels suppressed; no panel titles - the panels are identified
    in the readme), classified with the identical frequency-locking criterion. The paper variant is
    exported as PNG and vector PDF with a light styling, the slidev variant as PNG with a dark
    styling and a transparent background (the presentation theme shows through).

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
    draw_arnold_tongue(axes[0], cfd_f_p_cases, cfd_sync_cases, amplitudes, label=True, markersize=36.0)
    draw_arnold_tongue(axes[1], model_f_p_cases, model_sync_cases, amplitudes, label=False, markersize=10.0)
    # shared axes, no panel titles: per-panel labels are suppressed - the figure carries one
    # supylabel for both panels and the bottom panel the shared x-label (notebook convention)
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


def write_coefficients_csv(coefficients: list[dict]) -> str:
    """
    Write the identified coefficients of the single-harmonic model to
    ``identified_coefficients.csv`` (symbol, value, unit, meaning, identification), so the
    identification results are available as machine-readable intermediate data next to the
    readme and the npz parameter keys.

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


def write_readme(runtime: float, n_cases: int, lam: float, omega: float, beta: float,
                 f1: float, f0: float, f2: float, relax: float, fit_rmse: float,
                 counts_model_ext: list[int], counts_model_cfd: list[int],
                 counts_cfd: list[int], n_frequencies: int                , tau_settle: int = 0) -> None:
    r"""
    Write the readme of the analysis (model documentation, fitted parameters, post-processing
    equations, expected synchronization pattern and the measured runtime) to the save directory.

    :param runtime: measured total wall time of the fit, the sweep and the plots in [s]
    :type runtime: float
    :param n_cases: number of computed (amplitude, frequency) cases
    :type n_cases: int
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: fitted circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1: identified magnitude of the direct drive :math:`F_1` in [1/(s deg)]
    :type f1: float
    :param f0: identified magnitude of the sum-sideband coupling :math:`F_0` in [1/(s deg)]
    :type f0: float
    :param f2: identified magnitude of the difference-sideband coupling :math:`F_2` in [1/(s deg)]
    :type f2: float
    :param relax: identified radial relaxation scale :math:`s`
    :type relax: float
    :param fit_rmse: RMSE of the unforced reconstruction on the quasi-steady window in [-]
    :type fit_rmse: float
    :param counts_model_ext: number of locked model cases per amplitude (extended window)
    :type counts_model_ext: list[int]
    :param counts_model_cfd: number of locked model cases per amplitude (CFD-length window)
    :type counts_model_cfd: list[int]
    :param counts_cfd: number of locked CFD cases per amplitude (deployed classification)
    :type counts_cfd: list[int]
    :param n_frequencies: number of model cases per amplitude (sweep grid size)
    :type n_frequencies: int
    :return: None
    :rtype: None
    """
    # derived quantities for the documentation
    t_start = TSTAR_START * CHORD / U_INF
    t_end = TSTAR_END * CHORD / U_INF
    t_window = t_end - t_start
    delta_f = 1.0 / t_window
    f_lc = omega / (2.0 * np.pi)
    lc_amplitude = np.sqrt(lam)

    readme = rf"""# Synchronization analysis - forced Stuart-Landau model (fitted on CFD)

Synthetic $c_L$ spectra from a nonlinear self-sustained oscillator instead of URANS pitching
simulations: a Stuart-Landau oscillator whose unforced parameters are fitted on the *real*
unpitched buffet simulation and whose pitching forcing is fitted on one *real* pitching case.
In contrast to the linear forced oscillator (`synchronization_analysis_2_linear_ode`), this model
can reproduce the synchronization phenomenology of the CFD (1:1 lock-in tongue, suppression of
the buffet peak, sidebands). The coefficients are identified at $A_p = 0.35$ deg per unit degree
of pitching; the sweep then covers **all five pitching amplitudes** of the parameter study
($A_p = 0.175 - 0.875$ deg), which are pure predictions of the model.

This analysis realizes the third model of the Herrmann et al. 2020 hierarchy (their Fig. 2c):
the forced single-harmonic Stuart--Landau model with the quadratic interactions
$g = A \hat{F}^0 + \hat{F}^1 + A^* \hat{F}^2$. The *extended* version adds the fourth step,
the nonharmonic external forcing expanded as a Fourier series (the second-harmonic terms
$F^1_2$ and the nonresonant correction $F^0_0$), and retains the quadratic-interaction terms
of this third step including the parametric $F^2_1 \bar z$, which the identified variant of
this analysis fixes to zero (the fitting degeneracy). It is analyzed in
`../synchronization_analysis_4_stuart_landau_extended/resonant_balance/` - see its `readme.md`
and the plain-language walkthrough `readme_stuart_landau_explained.md` (retired; the full
write-up lives in `../report/` at the campaign level).

Generated by `modeling_synchronization/analyze_synchronization_stuart_landau.py` on __DATE__
(runtime: __TOTAL_RUNTIME__ s for __N_CASES__ cases, $\approx$ __MEAN_RUNTIME__ s per case).

## Governing equation

$$\dot z = \left(s(\lambda - |z|^2) + i[\omega + s\beta(|z|^2-\lambda)]\right) z + \Delta\alpha_p(t)\left(F_1 + F_0 z\right), \qquad c_L(t) = \bar c_L + \operatorname{{Re}} z(t)$$

- the unforced oscillator sustains a limit cycle of amplitude $\sqrt{{\lambda}}$ at the circular
  frequency $\omega$ (the buffet oscillation);
- the pitching motion $\Delta\alpha_p(t) = A_p \sin(2 \pi f_p t)$ enters through the forcing
  function $g$ following the model hierarchy of Herrmann et al. (2020, *Modeling synchronization
  in forced turbulent oscillator flows*, Commun. Phys. 3:195), corresponding to the
  `oscillatingRotatingMotion` of the mesh-motion setup (rotation about the quarter-chord
  $(0.25, 0, 0)$, amplitude in $[^\circ]$, $\omega_p = 2 \pi f_p$):
  - the **direct drive** $F_1 \Delta\alpha_p$ (hierarchy level 2) produces only the response at
    $f_p$ - no sidebands;
  - the **quadratic interaction** $\Delta\alpha_p F_0 z$ (hierarchy level 3, "quadratic
    interactions are the fundamental mechanism for energy transfer in fluid flows") multiplies
    the limit cycle with the real driving and generates both sidebands $f_b \pm f_p$ observed in
    the CFD spectra;
  - the conjugate coupling $F_2 \bar z$ of the general form (Eq. (4) in Herrmann et al. 2020) is
    set to zero: under the real driving it is redundant with $F_0$, and a large $F_2$ acts as
    parametric pumping that produces a spurious subharmonic lock-on at $f_p/2$ near
    $\omega_p \approx 2 \omega_{{LC}}$ which the CFD does not show.

## Identification on real CFD data (Hilbert-transform least squares, as in `stuart-landau_tests.ipynb`)

1. unforced parameters from the unpitched simulation
   (`URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh`, $\tau > __TAU_UNPITCHED__$,
   quasi-steady window): with the analytic signal $z = c_L + i\,\mathcal{{H}}[c_L]$ the
   limit-cycle amplitude is measured as $r_* = \langle|z|\rangle$ over the quasi-steady window
   and $\lambda = r_*^2$ (the model limit cycle matches the measured amplitude by construction);
   the limit-cycle frequency follows from the total phase accumulation,
   $\omega_{{LC}} = \Delta\varphi / \Delta t$; the isochronous case $\beta = 0$ is used since the
   binned diagnostic of the instantaneous frequency against the squared envelope shows no
   significant amplitude dependence within the reliable envelope range
   ($r^2 \gtrsim 0.45\,\lambda$; diagnostic over the full unpitched record including the growth
   transient, the apparent chirp at small envelopes is phase noise).

   > **Note:** the joint least-squares regression of the library $[z, |z|^2 z]$ used in the
   > notebook degenerates on this data (most samples lie on the limit cycle, where the two
   > regressors are nearly collinear), hence the constrained identification above.

2. forcing coefficients from the CFD spectra of the calibration case __CALIB_CASE__
   ($\tau > __TAU_FORCED__$, quasi-steady window): with $(\lambda, \omega, \beta)$ fixed, the
   two magnitudes $|F_1|$, $|F_0|$ ($F_2 = 0$, phases zero) are calibrated with a Nelder-Mead
   search such that the model spectrum of the calibration case reproduces the CFD peak amplitudes
   of the forced response $a_p$, the sum sideband $a_\mathrm{{sum}}$ (at $f_b + f_p$) and the
   difference sideband $a_\mathrm{{diff}}$ (at $f_b - f_p$) - a feature-based identification in
   the spirit of Herrmann et al. (2020), who identify the forcing coefficients from the
   nonresonant response and the lock-on region widths. The CFD targets are the maxima of the
   energy-scaled spectra within $\pm 0.4$ Hz windows around the three target frequencies,
   converted to physical amplitudes via

   $$a_k = \sqrt{{2\, a_{{k,\mathrm{{scaled}}}}\, E_c / T_c}}, \qquad
   E_c = \sum_i (c_{{L,i}} - \bar c_L)^2,$$

   and the calibration loss is the sum of the squared log-ratios

   $$L = \sum_k \ln^2\left(a_{{k,\mathrm{{model}}}} / a_{{k,\mathrm{{target}}}}\right),
   \qquad k \in \{{p,\ \mathrm{{sum}},\ \mathrm{{diff}}\}}.$$

3. radial relaxation scale from the near-resonant case __RES_CASE__ ($\tau > __TAU_FORCED__$):
   the scaling $(\lambda, l) \rightarrow s (\lambda, l)$ leaves the limit cycle (amplitude
   $\sqrt{{\lambda}}$, frequency) and the far-detuned response unchanged; $s$ is calibrated such
   that the model reproduces the CFD peak amplitude $a_\mathrm{{res}}$ of the forced response at
   $f_p \approx f_b$. At the resonance the radial balance of the locked state reads

   $$a_\mathrm{{res}}\, s\, |\lambda - a_\mathrm{{res}}^2| = \varepsilon F_1,
   \qquad \varepsilon = A_p,$$

   so $s$ follows from the measured bounded response (the steady unforced data do not constrain
   the amplitude relaxation rate; in Herrmann et al. (2020) the corresponding coefficient
   $\sigma_r$ is identified from the growth transient). The calibration adjusts $s$ numerically
   (Nelder-Mead on the log-ratio of the model and CFD peak amplitudes).

### Relation to Herrmann et al. (2020)

- code variables: $\lambda=r_0^2=\sigma_r/l_r$, $s=l_r$,
  $\omega=\omega_0=\sigma_i-l_i\lambda$, and $\beta=-l_i/l_r$;
- model: their Eq. (4) with a single real harmonic of the driving and $F_2 = 0$ (see the
  governing equation above);
- their Eq. (7), $\Delta_1 = \varepsilon |F_1| \sqrt{{1 + (l_i/l_r)^2}} / r_0'$, gives the 1:1
  lock-on half-width - with $\beta = 0$ and $l_r = 1$ this is the relation between $F_1$, the
  tongue width and the far-detuned response used in step 2;
- their Eq. (12), $r_0'^2 = r_0^2 + \varepsilon \hat F_{{00}} / l_r$, describes the nonresonant
  modification of the limit-cycle radius - the CFD envelope far from the resonance is unchanged
  within the measurement uncertainty, so this correction is absorbed in the fixed reference
  energy of the spectral scaling;
- their $\sigma_r$ is identified from the growth transient of the unforced data, which is
  excluded here; the radial relaxation scale $s$ takes its role and is identified from the
  bounded near-resonant response (step 3).

| symbol | identified value | meaning |
|---|---|---|
| $\lambda$ | __LAMBDA__ | squared limit-cycle radius; amplitude $\sqrt{{\lambda}}$ = __LC_AMPLITUDE__ (cf. $A_B \approx 0.14$ of the unpitched analysis) |
| $\omega$ | __OMEGA__ rad/s (limit cycle at $f_{{LC}}$ = __F_LC__ Hz, cf. $f_b = 14.675$ Hz) | circular frequency parameter |
| $\beta$ | 0 (isochronous) | dimensionless ratio $-l_i/l_r$; the chirp diagnostic shows no significant amplitude dependence |
| $F_1$ | __F_ONE__ 1/(s deg) | direct drive magnitude (response at $f_p$; phase zero) |
| $F_0$ | __F_ZERO__ 1/(s deg) | quadratic coupling magnitude, generates both sidebands $f_b \pm f_p$ (phase zero) |
| $F_2$ | 0 (fixed) | conjugate coupling: redundant with $F_0$ under the real driving; a large $F_2$ produced a spurious subharmonic lock-on at $f_p/2$ near $\omega_p \approx 2 \omega_{{LC}}$ |
| $s$ | __RELAX__ | radial relaxation scale; amplitude relaxation time $1/(2 s \lambda)$ = __RELAX_TIME__ s, identified from the bounded near-resonant CFD response |
| reconstruction RMSE (unforced) | __FIT_RMSE__ | unforced simulation vs. CFD on the quasi-steady window |

## Model dynamics

- outside the lock-in region the motion is quasiperiodic: the spectrum contains the peaks at
  $f_b$ and $f_p$ **and** the nonlinear mixing products $f_p \pm f_b$ (sidebands);
- inside the 1:1 lock-in tongue (width set by the forcing strength, $\propto |F_1| A_p$ plus the
  quadratic contributions, around $f_p = f_b$) the oscillator
  entrains to the pitching frequency: a single peak at $f_p$, the buffet peak is suppressed
  (amplitude death of the quasiperiodic component);
- the forced response stays bounded near the resonance (the limit cycle saturates the growth),
  in contrast to the secular blow-up of the undamped linear oscillator;
- a single Stuart-Landau oscillator reproduces the 1:1 tongue only: the n:1 tongues
  ($f_{{c_L}} = n f_p$ at low $f_p$) and higher harmonics are not captured (single-mode
  limitation);
- near the tongue edge the pull-in transient slows down (critical slowing down) and can exceed
  the record length, so the spectrum there shows beats instead of a fully locked line;
- the **resonant response amplitude is bounded by the identified relaxation scale**
  $s$ = __RELAX__: the steady unforced data exclude the growth transient, so the unforced
  identification leaves the resonance unbounded (the model amplitude would grow to
  $\approx 12 r_*$ at $f_p \approx f_b$, while the CFD response stays bounded at
  $\approx r_*$); the scaling $(\lambda, l) \rightarrow s (\lambda, l)$ bounds the resonant
  response to the CFD level without changing the limit cycle or the far-detuned response. The
  model spectra are scaled with the **fixed unpitched reference energy** (not each case's own
  energy), which keeps the relative amplitudes comparable across cases.

## Numerical setup and post-processing

- integration: `scipy.integrate.solve_ivp` (DOP853, rtol = 1e-8, atol = 1e-10) of the real
  2D system for $\operatorname{{Re}} z$, $\operatorname{{Im}} z$, from $t = 0$ on a uniform grid
  with $\Delta t = 10^{{-6}}$ s (as the CFD pipeline `interpolate_uniform`), initial condition
  on the limit cycle $z(0) = \sqrt{{\lambda}}$;
- quasi-steady window: the standalone waterfall evaluates $\tau = t U_\infty / c \in (__TAU_START__, __TAU_END__]$
  ($t \in (__T_START_S__, __T_END_S__]$ s, $T = __T_WINDOW_S__$ s, $\Delta f \approx __DELTA_F__$ Hz),
  i.e. the extended record of `analyze_synchronization_ode.py`; the CFD data ends at
  $\tau = 678$, so the side-by-side comparison uses the CFD-length window $(__TAU_START__, __TAU_CFD_END__]$ for the
  model against the CFD window $(150, 678]$ (record lengths differ by 1 %);
- settling discard: the model windows open __TAU_SETTLE__ $\tau$ (six amplitude-relaxation
  times at the pass-1 relaxation estimate) after the drive-on, matching the settled convention
  of the extended analysis; the identification runs on the settled windows (the unforced fit
  window $\tau > 300$), so the coefficients are free of the drive-on transient;
- frequency grid: the model sweeps __N_CASES__ pitching frequencies (3 - 29 Hz in 0.125 Hz steps),
  much denser than the 27 CFD cases (3 - 29 Hz in 1 Hz steps) - a model case costs seconds instead
  of the CFD runtime, so the lock-in tongue and the sideband structure are resolved
  quasi-continuously while the CFD samples them coarsely (visible as the column spacing of the
  CFD panel in the comparison figure);
- FFT: `utils.compute_fft` (Welch periodogram, boxcar window, nperseg = N, nfft = 4N
  zero-padding), scaled amplitudes $a_k \leftarrow a_k / \sum_i (c_{{L,i}} - \bar c_L)^2$,
  first 1000 bins kept - identical to `analyze_synchronization.ipynb`;
- waterfall: `pcolormesh` with `LogNorm(vmin = 1e-9, vmax = 1e-6)` (embedded as a single raster at
  300 dpi in the PDF exports, `rasterized=True`, per the deployment convention) and the overlay lines of
  `analyze_synchronization_slidev.ipynb`: $f_{{c_L}} = f_b$ (white, dotted), $f_{{c_L}} = n f_p$
  (red, dashed), $f_{{c_L}} = f_p \pm f_b$ (orange, dash-dotted) and $f_{{c_L}} = -f_p + n f_b$
  (yellow, dashed). The model spectra are scaled with the fixed unpitched reference energy (the
  CFD cases use their own energy, as in the notebook) - see the resonant-amplitude limitation
  above;
- response surface: the peak-to-peak amplitude $\Delta c_L = \max(c_L) - \min(c_L)$ of the
  CFD-length window of every case, plotted over the amplitude-frequency plane
  ($f_p/f_b$ vs $A_p/\alpha_0$, height $= \Delta c_L$) for the CFD and the model side by side;
- Arnold tongue: synchronization classification of every case with the frequency-locking
  criterion of Herrmann et al. (2020), exactly as deployed for the CFD sweep in
  `URANS_blockMesh/synchronization_analysis_mesh_motion/urans_locking_classification`
  (`herrmann_synchronization.py`): the significant spectral lines are located in the oscillator
  band $B = [0.5, 1.8]\, f_b$ (linear detrend, decimation to 5 kHz, Hann window, 4x zero-padded);
  peaks within $2/T$ of $n f_p / 2$ ($n = 1 \ldots 8$) belong to the forced family (the direct
  forced response and its harmonics/subharmonics) and carry no synchronization information, while
  any independent line outside the family ($f_b$ itself or a sideband) means quasiperiodic; if
  only the family remains, the dominant peak sets the branch ($f_p \rightarrow$ 1:1,
  $2 f_p \rightarrow$ 2:1 superharmonic, $f_p/2 \rightarrow$ 1:2 subharmonic) and the phase-drift
  test $|(f_{{c_L}} - k f_p)\, T| < 0.5$ verifies the lock; locked cases with $k f_p$ within $1/T$
  of $f_b$ are flagged degenerate ($f_p = 15$ Hz and $f_p = 29$ Hz on the 1 Hz grid). This
  replaces the retired amplitude-based rule ($a_b / a_p < 0.1$ of `analyze_synchronization.ipynb`),
  which conflated suppression of the buffet peak with entrainment: a strong forced line at $f_p$
  makes $a_b / a_p$ small even when the buffet oscillation is alive at $f_b$, while
  synchronization is a frequency/phase statement. The CFD panel is loaded from the deployed
  classification table `herrmann_locking_table.csv` (64 of the 135 cases locked), and the model
  cases are classified with the identical processing (`utils.classify_locking`; the band-limited
  model signals are decimated by slicing, which is alias-free without a turbulent background).
  Scattered over the amplitude-frequency plane ($f_p/f_b$ vs $A_p/\alpha_0$, cropped to the
  deployed range $A_p/\alpha_0 \leq 0.3$, without panel titles; the comparison figure shares its
  axes): the model sweep on
  the extended window (`Arnold_tongue_model.png`) and the CFD cases against the model sweep, both
  evaluated on the CFD-length record so that the finite-record artifacts are comparable
  (`Arnold_tongue_CFD_comparison.png`). Caveats: (i) near the tongue edge the pull-in transient
  (critical slowing down) keeps the quasiperiodic motion alive within the finite record, so the
  measured tongue is narrower than the asymptotic one (the phase-drift test fails during pull-in);
  the model tongue widens accordingly on the extended record; (ii) the classification is
  degenerate at $f_p/f_b \approx 1.02$ ($f_p = 15$ Hz) and $\approx 2.0$ ($f_p = 29$ Hz), where
  $k f_p$ coincides with $f_b$ within the spectral resolution $1/T$; (iii) at $f_p \approx
  0.5\, f_b$ the 1:1 and 2:1 tongues touch on the 1 Hz grid and the dominant-line branch cannot
  separate them (the CFD 1:1 lower edge saturates at $f_p/f_b = 0.545$); (iv) by convention a
  suppressed (quenched) buffet line under a dominant forced response counts as synchronized 1:1,
  consistent with the deployed CFD classification. Locked-case counts (Herrmann criterion):

  __COUNTS_TABLE__

  The per-case classifications of the model (branch, locked flag, refined line frequency and
  amplitude, degeneracy flag, both windows) are persisted in the
  `run/data/spectra_model_single_harmonic_A*_scaled.npz` files
  (keys `branch_ext`, `locked_ext`, `omega_ext`, `r_line_ext`, `degenerate_ext` and the `_cfd`
  counterparts for the CFD-length window) and the identified coefficients in
  `identified_coefficients.csv`; the deployed CFD classification (single source of the CFD panel)
  is `herrmann_locking_table.csv` in the `urans_locking_classification` directory.

## Expected vs. observed pattern

Pre-registered expectations: outside the tongue two peaks plus sidebands; inside the tongue a
single peak at $f_p$ with the buffet peak suppressed; bounded forced response; no n:1 tongues.
The comparison figure quantifies how much of the CFD synchronization phenomenology a single
fitted oscillator reproduces. Since the sweep covers **all five pitching amplitudes** as pure
predictions, the linear scaling of the tongue width and of the response amplitude with $A_p$ is
tested directly against the CFD data - the response surfaces ($\Delta c_L$ over the
amplitude-frequency plane) make this scaling visible at a glance, and the Arnold tongue diagram
shows the corresponding lock-in region: the model reproduces the 1:1 tongue with linearly scaling
width (edges $\approx f_b \pm A_p |F_1| / (2 \pi r_*)$, softened at the edge by the finite-record
pull-in), while the CFD 2:1 tongue ($f_p/f_b \approx 0.41 - 0.48$, $A_p/\alpha_0 \geq 0.15$) and
the 1:2 candidates ($f_p/f_b \approx 1.9 - 2.0$, degenerate) are not captured (single-mode
limitation, frequency dependence of the real coupling - see the calibration caveat below).

> **Calibration caveat:** the forcing coefficients are calibrated on the single case `A0.35_f10`
> and the relaxation scale on `A0.35_f14` (both at $A_p = 0.35$ deg). The prediction for the
> remaining amplitudes therefore rests on the model structure: the coefficients are per unit
> degree of pitching, so the tongue width and the response amplitude scale linearly with $A_p$ -
> directly testable against the CFD data of the remaining amplitudes. Deviations of the
> $a_p(f_p)$ levels away from the calibration cases quantify the frequency dependence of the
> real coupling; a consistency check of $F_1$, $F_0$ fitted on all 27 CFD cases of the amplitude
> sweep is the natural follow-up.

## How to run

```
pitching_venv/bin/python modeling_synchronization/analyze_synchronization_stuart_landau.py
```

The model spectra are persisted to `run/data/spectra_model_single_harmonic_A{{amplitude}}_scaled.npz`
(together with the fitted parameters and the per-case frequency-locking classifications); on a
re-run with identical fitted parameters they are reused instead of re-solved. The identified
coefficients are additionally written to
`identified_coefficients.csv`. A second version of each waterfall without the overlay lines is saved
with the suffix `_no_lines`, the response surfaces ($\Delta c_L$ over the amplitude-frequency plane, CFD
and model side by side) are saved as `response_surface_model.png` and
`response_surface_comparison.png`, and the Arnold tongue diagrams of the synchronization
classification as `Arnold_tongue_model.png` and `Arnold_tongue_CFD_comparison.png`. Every figure
is additionally exported as a slidev variant (dark presentation styling, transparent background)
to the `slidev` subdirectory, as PNG.

> **Data note:** the CFD cache and the unpitched forces are read from the local copies in
> `run/data/` (copied from the external drive so the analyses run without it mounted; the
> notebooks still reference the old external-drive paths).
"""
    readme = readme.replace("__DATE__", datetime.now().strftime("%Y-%m-%d %H:%M"))
    readme = readme.replace("__TOTAL_RUNTIME__", f"{runtime:.1f}")
    readme = readme.replace("__MEAN_RUNTIME__", f"{runtime / n_cases:.2f}")
    readme = readme.replace("__N_CASES__", str(n_cases))
    readme = readme.replace("__T_START_S__", f"{t_start:.4f}")
    readme = readme.replace("__T_END_S__", f"{t_end:.4f}")
    readme = readme.replace("__T_WINDOW_S__", f"{t_window:.4f}")
    readme = readme.replace("__DELTA_F__", f"{delta_f:.4f}")
    readme = readme.replace("__TAU_UNPITCHED__", f"{TSTAR_FIT_UNPITCHED:.0f}")
    readme = readme.replace("__TAU_START__", f"{TSTAR_START:.0f}")
    readme = readme.replace("__TAU_END__", f"{TSTAR_END:.0f}")
    readme = readme.replace("__TAU_CFD_END__", f"{TSTAR_CFD_END:.0f}")
    readme = readme.replace("__TAU_SETTLE__", f"{tau_settle}")
    readme = readme.replace("__TAU_FORCED__", f"{TSTAR_FIT_FORCED:.0f}")
    readme = readme.replace("__CALIB_CASE__", CALIB_CASE)
    readme = readme.replace("__RES_CASE__", RES_CASE)
    readme = readme.replace("__LAMBDA__", f"{lam:.4e}")
    readme = readme.replace("__LC_AMPLITUDE__", f"{lc_amplitude:.4f}")
    readme = readme.replace("__OMEGA__", f"{omega:.4f}")
    readme = readme.replace("__F_LC__", f"{f_lc:.4f}")
    readme = readme.replace("__F_ONE__", f"{f1:.4e}")
    readme = readme.replace("__F_ZERO__", f"{f0:.4e}")
    readme = readme.replace("__RELAX__", f"{relax:.4e}")
    readme = readme.replace("__RELAX_TIME__", f"{1.0 / (2.0 * relax * lam):.4f}")
    readme = readme.replace("__FIT_RMSE__", f"{fit_rmse:.3e}")

    counts_table = ["| $A_p/\\alpha_0$ | model, extended window | model, CFD-length window | CFD (deployed) |",
                    "|---|---|---|---|"]
    for a_str, c_ext, c_cfd, c_ref in zip(AMPLITUDES, counts_model_ext, counts_model_cfd, counts_cfd):
        counts_table.append(f"| {float(a_str) / ALPHA0:.2f} | {c_ext}/{n_frequencies} | "
                            f"{c_cfd}/{n_frequencies} | {c_ref}/27 |")
    readme = readme.replace("__COUNTS_TABLE__", "\n".join(counts_table))

    with open(join(SAVE_DIR, "readme.md"), "w") as f_out:
        f_out.write(readme)


def sweep_amplitude(amplitude: float, f_p_values: np.ndarray, t_eval: np.ndarray,
                    idx_window: np.ndarray, idx_cfd_window: np.ndarray, lam: float, omega: float,
                    beta: float, f1: float, f0: float, f2: float, relax: float,
                    e_ref_density: float, tau_settle: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                                   np.ndarray, np.ndarray]:
    r"""
    Run the pitching-frequency sweep for one pitching amplitude (with resume): integrate the
    modified Stuart-Landau oscillator for every frequency, compute the energy-scaled spectra of
    the extended and the CFD-length window and the peak-to-peak amplitude (:math:`\Delta c_L`) of
    the CFD-length window. The spectra are persisted to
    ``run/data/spectra_model_single_harmonic_A{amplitude:.3f}_scaled.npz`` and reused on a
    re-run with identical parameters.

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
    :param f1: magnitude of the direct drive :math:`F_1` in [1/(s deg)]
    :type f1: float
    :param f0: magnitude of the sum-sideband coupling :math:`F_0` in [1/(s deg)]
    :type f0: float
    :param f2: magnitude of the difference-sideband coupling :math:`F_2` in [1/(s deg)]
    :type f2: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param e_ref_density: reference energy density for the spectral scaling
    :type e_ref_density: float
    :return: pitching frequencies, frequencies and amplitudes of the extended and the CFD-length
             spectra, the peak-to-peak amplitudes of the CFD-length window and the frequency-
             locking classifications (Herrmann criterion) of the extended and the CFD-length
             windows (lists of ``utils.classify_locking`` dictionaries, one per case)
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                  list, list]
    """
    npz_path = join(LOCAL_DATA, f"spectra_model_single_harmonic_A{amplitude:.3f}_scaled.npz")
    f_cl, a_cl, f_cl_cfd_len, a_cl_cfd_len, delta_cl = None, None, None, None, None
    cls_ext, cls_cfd = None, None
    if exists(npz_path):
        try:
            cached = np.load(npz_path)
            params_match = (np.isclose(cached["lam"], lam, rtol=1e-6)
                            and np.isclose(cached["omega"], omega, rtol=1e-6)
                            and np.isclose(cached["beta"], beta, rtol=1e-6)
                            and np.isclose(cached["f1"], f1, rtol=1e-6)
                            and np.isclose(cached["f0"], f0, rtol=1e-6)
                            and np.isclose(cached["f2"], f2, rtol=1e-6)
                            and np.isclose(cached["e_ref_density"], e_ref_density, rtol=1e-6)
                            and np.isclose(cached["relax"], relax, rtol=1e-6)
                            and np.isclose(cached["amplitude"], amplitude, rtol=1e-6)
                            and "tau_settle" in cached
                            and int(cached["tau_settle"]) == int(tau_settle)
                            and "locked_ext" in cached and "locked_cfd" in cached)
            if params_match:
                f_p_values = cached["f_p"]
                f_cl = cached["f_cl"]
                f_cl_cfd_len = cached["f_cl_cfd"]
                a_cl = cached["a_cl_extended"]
                a_cl_cfd_len = cached["a_cl_cfd_length"]
                delta_cl = cached["delta_cl"]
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
        a_cl_list, a_cl_cfd_list, delta_cl_list = [], [], []
        cls_ext, cls_cfd = [], []
        for i, f_p in enumerate(f_p_values):
            cl = solve_case(f_p, t_eval, lam, omega, beta, f1, f0, f2, relax, amplitude)
            cl_window = cl[idx_window]
            _f, _a = compute_spectrum(cl_window, energy=e_ref_density * len(cl_window))
            if f_cl is None:
                f_cl = _f
            a_cl_list.append(_a)
            cl_cfd = cl[idx_cfd_window]
            _f, _a = compute_spectrum(cl_cfd, energy=e_ref_density * len(cl_cfd))
            if f_cl_cfd_len is None:
                f_cl_cfd_len = _f
            a_cl_cfd_list.append(_a)
            delta_cl_list.append(float(cl_cfd.max() - cl_cfd.min()))
            # frequency-locking classification (Herrmann criterion) of both windows
            cls_ext.append(classify_model_case(cl_window, float(f_p)))
            cls_cfd.append(classify_model_case(cl_cfd, float(f_p)))
            if (i + 1) % 40 == 0:
                print(f"  A{amplitude:.3f}: computed {i + 1}/{len(f_p_values)} spectra")
        a_cl = np.stack(a_cl_list)
        a_cl_cfd_len = np.stack(a_cl_cfd_list)
        delta_cl = np.asarray(delta_cl_list)

        # persist the model spectra (with the fitted parameters) before plotting, so a failure in
        # the plotting or a re-run does not lose the sweep
        np.savez(npz_path, f_p=f_p_values, f_cl=f_cl, f_cl_cfd=f_cl_cfd_len, a_cl_extended=a_cl,
                 tau_settle=tau_settle,
                 a_cl_cfd_length=a_cl_cfd_len, delta_cl=delta_cl, lam=lam, omega=omega, beta=beta,
                 f1=f1, f0=f0, f2=f2, e_ref_density=e_ref_density, relax=relax, amplitude=amplitude,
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

    return f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd


def plot_response_surface(delta_cl: np.ndarray, f_p_values: np.ndarray, amplitudes: list[float],
                          save_path: str, title: str = "", slidev: bool = False) -> None:
    r"""
    Plot the three-dimensional response surface: the peak-to-peak amplitude of the :math:`c_L`
    fluctuation (:math:`\Delta c_L`) as function of the pitching frequency and the pitching
    amplitude (same style and view as ``plot_cl_response_surface.py``). The paper variant is
    exported as PNG and vector PDF with a light styling, the slidev variant as PNG with a dark
    styling and a transparent background; the 3D panes are cleared explicitly (they do not follow
    the dark style), so the presentation theme shows through.

    :param delta_cl: peak-to-peak amplitudes, shape (N_amplitudes, N_frequencies)
    :type delta_cl: np.ndarray
    :param f_p_values: pitching frequencies of the sweep in [Hz]
    :type f_p_values: np.ndarray
    :param amplitudes: pitching amplitudes of the sweep in [deg]
    :type amplitudes: list[float]
    :param save_path: path to save the figure to
    :type save_path: str
    :param title: optional axes title
    :type title: str
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    y_amp = np.asarray(amplitudes, dtype=float) / ALPHA0
    y_grid, x_grid = np.meshgrid(y_amp, np.asarray(f_p_values, dtype=float) / F_B, indexing="ij")

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x_grid, y_grid, delta_cl, cmap="viridis", rstride=1, cstride=1,
                    linewidth=0.3, edgecolor="black")
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    ax.set_zlabel(r"$\Delta c_L \quad [-]$")
    if title:
        ax.set_title(title, loc="left")
    if slidev:
        # the 3D panes do not follow the dark_background style (light gray by default); transparent
        # panes let the presentation theme show through
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    ax.view_init(elev=30, azim=-100)
    fig.tight_layout()
    export_figure(save_path, slidev)
    plt.close(fig)


def plot_response_surface_comparison(cfd_delta_cl: np.ndarray, cfd_f_p: np.ndarray,
                                     model_delta_cl: np.ndarray, model_f_p: np.ndarray,
                                     cfd_amplitudes: list[float], model_amplitudes: list[float],
                                     save_path: str, slidev: bool = False) -> None:
    r"""
    Plot the CFD and the Stuart-Landau response surfaces (:math:`\Delta c_L` over the
    amplitude-frequency plane) side by side, without panel titles (left = URANS, right = model;
    identified in the readme). The paper variant is exported as PNG and vector PDF with a light
    styling, the slidev variant as PNG with a dark styling and a transparent background; the 3D
    panes are cleared explicitly (they do not follow the dark style), so the presentation theme
    shows through.

    :param cfd_delta_cl: CFD peak-to-peak amplitudes, shape (N_amplitudes, N_frequencies_cfd)
    :type cfd_delta_cl: np.ndarray
    :param cfd_f_p: pitching frequencies of the CFD cases in [Hz]
    :type cfd_f_p: np.ndarray
    :param model_delta_cl: model peak-to-peak amplitudes, shape (N_amplitudes, N_frequencies_model)
    :type model_delta_cl: np.ndarray
    :param model_f_p: pitching frequencies of the model sweep in [Hz]
    :type model_f_p: np.ndarray
    :param cfd_amplitudes: pitching amplitudes of the CFD cases in [deg]
    :type cfd_amplitudes: list[float]
    :param model_amplitudes: pitching amplitudes of the model sweep in [deg] (may differ from
                             the CFD amplitudes when the sweep extrapolates the amplitude)
    :type model_amplitudes: list[float]
    :param save_path: path to save the figure to
    :type save_path: str
    :param slidev: whether to export the slidev variant with a transparent background
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    # per-panel amplitude axes: the model sweep may extrapolate beyond the CFD amplitudes
    panels = [(cfd_delta_cl, np.asarray(cfd_f_p, dtype=float) / F_B,
               np.asarray(cfd_amplitudes, dtype=float) / ALPHA0),
              (model_delta_cl, np.asarray(model_f_p, dtype=float) / F_B,
               np.asarray(model_amplitudes, dtype=float) / ALPHA0)]

    fig = plt.figure(figsize=(12, 5))
    for j, (delta_cl, f_p_values, y_amp) in enumerate(panels):
        y_grid, x_grid = np.meshgrid(y_amp, f_p_values, indexing="ij")
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        ax.plot_surface(x_grid, y_grid, delta_cl, cmap="viridis", rstride=1, cstride=1,
                        linewidth=0.3, edgecolor="black")
        ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
        ax.set_ylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
        ax.set_zlabel(r"$\Delta c_L \quad [-]$")
        # no panel titles: the panels are identified in the readme (left = URANS, right = model)
        if slidev:
            # the 3D panes do not follow the dark_background style (light gray by default);
            # transparent panes let the presentation theme show through
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((0.0, 0.0, 0.0, 0.0))
        ax.view_init(elev=30, azim=-100)
    fig.tight_layout()
    export_figure(save_path, slidev)
    plt.close(fig)


def main() -> None:
    """
    Fit the Stuart-Landau parameters on the real CFD data, sweep the pitching frequencies,
    compute the energy-scaled spectra, plot the waterfall and the CFD comparison and write the
    readme with the model documentation and the measured runtime.

    :return: None
    :rtype: None
    """
    t0 = time.perf_counter()
    makedirs(SAVE_DIR, exist_ok=True)
    makedirs(SLIDEV_DIR, exist_ok=True)

    # fit the unforced parameters on the real unpitched buffet simulation (quasi-steady window)
    t_unpitched, cl_unpitched = load_cl(UNPITCHED_DIR, TSTAR_FIT_UNPITCHED)
    lam, omega, beta, fit_rmse = fit_unforced(t_unpitched, cl_unpitched)
    assert lam > 0.0, f"the fitted squared limit-cycle radius must be positive, got {lam:.3e}"
    print(f"unforced fit: lambda = {lam:.4e} [-], f_LC = {omega / (2.0 * np.pi):.4f} Hz, "
          f"beta = {beta:.4f}, sqrt(lambda) = {np.sqrt(lam):.4f}, reconstruction RMSE = {fit_rmse:.3e}")

    # identify the forcing magnitudes (direct drive + quadratic interactions) from the CFD spectra
    # of the calibration case (feature-based, in the spirit of Herrmann et al. 2020).
    # Two passes, mirroring the extended analysis: pass 1 on the base windows only estimates
    # the relaxation scale for the settling discard, pass 2 re-identifies on the settled windows.
    f1, f0, f2 = fit_forcing(F_P_CALIB, lam, omega, beta)
    print(f"forcing calibration pass 1 ({CALIB_CASE}): F1 = {f1:.4e}, F0 = {f0:.4e}, F2 = {f2:.4e} 1/(s deg)")
    relax0 = fit_relaxation_scale(F_P_RES, lam, omega, beta, f1, f0, f2)
    tau_settle = int(round(SETTLE_RELAXATION_TIMES * (U_INF / CHORD) / (2.0 * relax0 * lam)))
    print(f"settling discard: {SETTLE_RELAXATION_TIMES:.0f} relaxation times "
          f"(1/(2 s0 lambda) = {1.0 / (2.0 * relax0 * lam):.3f} s) = {tau_settle} tau "
          f"= {tau_settle * CHORD / U_INF:.3f} s -> the analysis windows shift")

    # the settled windows (the base constants shifted by the discard)
    global TSTAR_START, TSTAR_END, TSTAR_CFD_END
    TSTAR_START = TSTAR_START + tau_settle
    TSTAR_END = TSTAR_END + tau_settle
    TSTAR_CFD_END = TSTAR_CFD_END + tau_settle

    # pass 2 on the settled windows
    f1, f0, f2 = fit_forcing(F_P_CALIB, lam, omega, beta)
    print(f"forcing calibration pass 2 ({CALIB_CASE}): F1 = {f1:.4e}, F0 = {f0:.4e}, F2 = {f2:.4e} 1/(s deg)")
    relax = fit_relaxation_scale(F_P_RES, lam, omega, beta, f1, f0, f2)
    print(f"relaxation scale ({RES_CASE}): s = {relax:.4e} "
          f"(amplitude relaxation 1/(2 s lambda) = {1.0 / (2.0 * relax * lam):.4f} s)")

    # fixed reference energy for the model spectra: the mean square of the unpitched fluctuation.
    # near the resonance the model response is over-predicted (the nearly neutral limit cycle has a
    # very sharp resonance), so the own-energy normalization would hide the true relative
    # amplitudes; the fixed reference keeps the spectra of all cases comparable
    e_ref_density = float(np.mean(cl_unpitched**2))

    # pitching frequency grid and evaluation grid from t = 0 (initial condition on the limit cycle)
    f_p_values = np.arange(F_P_START, F_P_END + F_P_STEP / 2, F_P_STEP)
    t_eval = np.arange(0.0, TSTAR_END * CHORD / U_INF, DT)
    tau = t_eval * U_INF / CHORD
    idx_window = tau > TSTAR_START
    idx_cfd_window = (tau > TSTAR_START) & (tau <= TSTAR_CFD_END)

    # CFD data of all amplitudes for the comparisons and the response surface
    amplitudes_cfd = pt.load(CFD_PT, weights_only=False)

    # sweep all pitching amplitudes: the coefficients are identified at A0.35 per unit degree,
    # hence the remaining amplitudes are pure predictions of the model
    delta_cl_model = []
    arnold_f_p_model, arnold_sync_model, arnold_sync_model_cfd_length = [], [], []
    for a_str in AMPLITUDES:
        amplitude = float(a_str)
        f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd = sweep_amplitude(
            amplitude, f_p_values, t_eval, idx_window, idx_cfd_window,
            lam, omega, beta, f1, f0, f2, relax, e_ref_density, tau_settle)

        # CFD spectra of the same amplitude from the precomputed .pt file for the comparison
        cfd = amplitudes_cfd[a_str]

        # waterfalls of this amplitude as paper and slidev (dark background) versions
        for slidev in (False, True):
            figure_dir = SLIDEV_DIR if slidev else SAVE_DIR
            plot_waterfall(f_p_values, f_cl, a_cl,
                           join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}.png"),
                           slidev=slidev)
            plot_waterfall(f_p_values, f_cl, a_cl,
                           join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_no_lines.png"),
                           overlay=False, slidev=slidev)
            plot_comparison(np.asarray(cfd["f_p"]), np.asarray(cfd["f_cl"]), np.asarray(cfd["a_cl"]),
                            f_p_values, f_cl_cfd_len, a_cl_cfd_len,
                            join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison.png"),
                            slidev=slidev)
            plot_comparison(np.asarray(cfd["f_p"]), np.asarray(cfd["f_cl"]), np.asarray(cfd["a_cl"]),
                            f_p_values, f_cl_cfd_len, a_cl_cfd_len,
                            join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison_no_lines.png"),
                            overlay=False, slidev=slidev)
        delta_cl_model.append(delta_cl)

        # Arnold tongue classification of the model cases with the frequency-locking criterion of
        # Herrmann et al. (2020) (the same criterion as the deployed CFD classification): the
        # extended window for the standalone diagram and the CFD-length window for the comparison
        # against the CFD cases (identical record lengths make the finite-record artifacts
        # comparable)
        arnold_f_p_model.append(np.array(f_p_values, dtype=float))
        arnold_sync_model.append(np.array([c["locked"] for c in cls_ext], dtype=bool))
        arnold_sync_model_cfd_length.append(np.array([c["locked"] for c in cls_cfd], dtype=bool))
        n_locked_ext = int(arnold_sync_model[-1].sum())
        n_locked_cfd_len = int(arnold_sync_model_cfd_length[-1].sum())
        print(f"  A{amplitude:.3f}: locked (Herrmann criterion) {n_locked_ext}/{len(f_p_values)} "
              f"on the extended window, {n_locked_cfd_len}/{len(f_p_values)} on the CFD-length window")
    delta_cl_model = np.stack(delta_cl_model)

    # CFD response surface (peak-to-peak of every case) and the model response surface
    delta_cl_cfd = np.stack([np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).max(axis=1)
                             - np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).min(axis=1)
                             for key in AMPLITUDES])
    plot_response_surface(delta_cl_model, f_p_values, [float(a) for a in AMPLITUDES],
                          join(SAVE_DIR, "response_surface_model.png"), "Stuart-Landau (fitted)")
    plot_response_surface_comparison(delta_cl_cfd,
                                     np.asarray(amplitudes_cfd[AMPLITUDES[0]]["f_p"], dtype=float),
                                     delta_cl_model, f_p_values, [float(a) for a in AMPLITUDES],
                                     [float(a) for a in AMPLITUDES],
                                     join(SAVE_DIR, "response_surface_comparison.png"))

    # Arnold tongue diagrams: the model sweep on the extended window, and the CFD cases (same
    # criterion as analyze_synchronization.ipynb) against the model sweep on the CFD-length record
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    # CFD locking flags from the deployed frequency-locking classification (one and the same
    # criterion for both panels of the comparison)
    locking_cfd = load_locking_table()
    cfd_f_p_cases, cfd_sync_cases = [], []
    for a_str in AMPLITUDES:
        cfd = amplitudes_cfd[a_str]
        f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
        cfd_f_p_cases.append(f_p_cfd)
        cfd_sync_cases.append(np.array([locking_cfd[(a_str, float(f_p))]["locked"]
                                        for f_p in f_p_cfd], dtype=bool))
        print(f"  CFD A{a_str}: locked {int(cfd_sync_cases[-1].sum())}/{len(f_p_cfd)} "
              f"(deployed Herrmann classification)")

    # response surfaces and Arnold tongue diagrams as paper and slidev (dark background) versions
    for slidev in (False, True):
        figure_dir = SLIDEV_DIR if slidev else SAVE_DIR
        plot_response_surface(delta_cl_model, f_p_values, amplitudes_deg,
                              join(figure_dir, "response_surface_model.png"), "Stuart-Landau (fitted)",
                              slidev=slidev)
        plot_response_surface_comparison(delta_cl_cfd,
                                         np.asarray(amplitudes_cfd[AMPLITUDES[0]]["f_p"], dtype=float),
                                         delta_cl_model, f_p_values, amplitudes_deg, amplitudes_deg,
                                         join(figure_dir, "response_surface_comparison.png"),
                                         slidev=slidev)
        plot_arnold_tongue(arnold_f_p_model, arnold_sync_model, amplitudes_deg,
                           join(figure_dir, "Arnold_tongue_model.png"), slidev=slidev)
        plot_arnold_tongue_comparison(cfd_f_p_cases, cfd_sync_cases, arnold_f_p_model,
                                      arnold_sync_model_cfd_length, amplitudes_deg,
                                      join(figure_dir, "Arnold_tongue_CFD_comparison.png"),
                                      slidev=slidev)
    runtime = time.perf_counter() - t0
    counts_model_ext = [int(sync.sum()) for sync in arnold_sync_model]
    counts_model_cfd = [int(sync.sum()) for sync in arnold_sync_model_cfd_length]
    counts_cfd = [int(sync.sum()) for sync in cfd_sync_cases]
    coefficients = [
        {"symbol": "lambda", "value": f"{lam:.6e}", "unit": "-", "meaning": "squared limit-cycle radius",
         "identification": "unforced quasi-steady window (Hilbert envelope)"},
        {"symbol": "omega", "value": f"{omega:.6e}", "unit": "rad/s", "meaning": "unforced limit-cycle circular frequency",
         "identification": "unforced quasi-steady window (phase accumulation)"},
        {"symbol": "beta", "value": f"{beta:.6g}", "unit": "-", "meaning": "dimensionless non-isochronicity ratio (-li/lr)",
         "identification": "chirp diagnostic (isochronous)"},
        {"symbol": "F1", "value": f"{f1:.6e}", "unit": "1/(s deg)",
         "meaning": "direct drive magnitude (response at f_p)",
         "identification": f"peak amplitudes of {CALIB_CASE} (Nelder-Mead, phases zero)"},
        {"symbol": "F0", "value": f"{f0:.6e}", "unit": "1/(s deg)",
         "meaning": "quadratic coupling magnitude (sidebands f_b +/- f_p)",
         "identification": f"peak amplitudes of {CALIB_CASE} (Nelder-Mead, phases zero)"},
        {"symbol": "F2", "value": f"{f2:.1f}", "unit": "1/(s deg)",
         "meaning": "conjugate coupling (fixed to zero)",
         "identification": "redundant with F0 under the real driving; spurious subharmonic lock-on"},
        {"symbol": "s", "value": f"{relax:.6e}", "unit": "1/s",
         "meaning": "radial relaxation scale",
         "identification": f"bounded near-resonant response of {RES_CASE} (sigma_r analog)"},
    ]
    coefficients_path = write_coefficients_csv(coefficients)
    write_readme(runtime, len(AMPLITUDES) * len(f_p_values), lam, omega, beta, f1, f0, f2, relax,
                 fit_rmse, counts_model_ext, counts_model_cfd, counts_cfd, len(f_p_values),
                 tau_settle)
    print(f"coefficients table: {coefficients_path}")
    print(f"Done in {runtime:.1f} s -> {SAVE_DIR}")


if __name__ == "__main__":
    main()
