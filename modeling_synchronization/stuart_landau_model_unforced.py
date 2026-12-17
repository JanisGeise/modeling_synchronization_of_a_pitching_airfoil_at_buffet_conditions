r"""
    The unforced Stuart-Landau model of the buffet lift response: the identification of the
    model coefficients from the unpitched URANS record.

    The unforced oscillator
    :math:`\dot z = [s(\lambda-|z|^2)+i(\omega+s\beta(|z|^2-\lambda))]z`
    has four coefficients, and all of them are identified from the unpitched record alone:

    - the squared limit-cycle radius :math:`\lambda = r_*^2` from the mean Hilbert envelope
      over the quasi-steady window (:math:`\tau > 300`, the adopted unforced fit window,
      ``constants.TAU_FIT_UNPITCHED``; the model limit cycle matches the measured amplitude by
      construction);
    - the limit-cycle circular frequency :math:`\omega` from the total phase accumulation over
      the same window;
    - the non-isochronicity ratio: the isochrony assumption :math:`\beta = 0` is
      machine-checked (``check_beta``): the smoothed instantaneous frequency is binned against
      :math:`r^2/\lambda` within the reliable envelope range (:math:`r^2 \ge 0.45\lambda`), and
      a significant linear trend would adopt the fitted :math:`\beta` instead — for this record
      the check finds no significant coupling and :math:`\beta = 0` is adopted (the visual
      counterpart is ``plot_beta_diagnostic.py``);
    - the radial relaxation scale :math:`s` from the start-up growth transient: the
      :math:`c_L'` envelope of the first ~0.6 s grows logistically, and the closed-form
      logistic fit :math:`r(t) = \sqrt{\lambda / (1 + \exp(-2 s \lambda (t - t_0)))}` — the
      Herrmann-style regression of :math:`\dot r = s(\lambda - r^2) r` — identifies :math:`s`
      (an RMS-envelope and a peak-envelope variant bound the uncertainty). This growth route
      is the default (the configuration ``s_from_unforced``); the complementary forced-route
      calibration from the bounded near-resonant response lives in its own script.

    The identification is the machine-readable source of the fitted parameters: the products
    are written under ``<output-root>/model_derived/stuart_landau_unforced/`` —
    ``unforced_identification.json`` with every coefficient, the window metadata and the
    provenance, plus ``unforced_growth_fit.npz`` with the envelope samples of the growth
    regression — and the downstream scripts read these products instead of refitting. The
    product directory reflects the producing model, so the intermediates of the model family
    stay clearly separated and distinguishable.

    Interface: ``--data-root`` (the read-only inputs; default the deployed ``run/data``),
    ``--output-root`` (the product root; default the data root) and ``--dry-run``
    (``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
    deployed ``run/data/`` or ``run/plots/`` trees. The shared constants come from
    ``constants.py``; the record loader comes from the model-side ``utils.py``.
"""
import logging
import sys

import numpy as np
import pandas as pd

from argparse import ArgumentParser, Namespace
from datetime import datetime
from functools import partial
from glob import glob
from json import dump
from os import makedirs, environ
from os.path import abspath, dirname, exists, join
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from scipy.signal import hilbert

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
POST_DIR = join(ROOT, "post_processing")
# priority: the model-side utils (data loaders) must resolve before the plotting-side
# loaders-only utils, so the model directory comes first; the shared interface helpers live
# in the plotting directory and resolve by their unique name
for path in (MODEL_DIR, POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from constants import CHORD, F_B, TAU_FIT_UNPITCHED, U_INF, UNPITCHED_SUBPATH
from utils import load_cl
from script_interface import DEFAULT_DATA_ROOT, check_output_guard, resolve_root

logger = logging.getLogger(__name__)

CONFIGURATION = "s_from_unforced"
MODEL_NAME = "stuart_landau_unforced"
PRODUCT_SUBDIR = join("model_derived", MODEL_NAME)


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """
    Moving average of the samples with a fixed window, the edges held at the first/last valid
    value (the filter of the growth regression).

    :param x: the samples to average
    :type x: np.ndarray
    :param window: the odd window length in samples
    :type window: int
    :return: the averaged samples, same length as the input
    :rtype: np.ndarray
    """
    cumulative = np.cumsum(np.insert(x, 0, 0.0))
    rolled = (cumulative[window:] - cumulative[:-window]) / window
    out = np.full(len(x), rolled[0])
    out[:len(rolled)] = rolled
    out[len(rolled):] = rolled[-1]
    return out


def logistic_growth(lam: float, tt: np.ndarray, s: float, t0: float) -> np.ndarray:
    """
    The closed-form envelope of the unforced radial equation
    :math:`\\dot r = s(\\lambda - r^2) r`:
    :math:`r(t) = \\sqrt{\\lambda / (1 + \\exp(-2 s \\lambda (t - t_0)))}`. The relaxation scale
    is the leading parameter so the growth regression can bind it with ``functools.partial`` and
    hand the callable to ``curve_fit`` (which fits the remaining parameters :math:`s` and
    :math:`t_0`).

    :param lam: the identified squared limit-cycle radius :math:`\\lambda` in [-] (held fixed)
    :type lam: float
    :param tt: the envelope instants in [s]
    :type tt: np.ndarray
    :param s: the radial relaxation scale in [1/s]
    :type s: float
    :param t0: the logistic offset time in [s]
    :type t0: float
    :return: the logistic envelope at the instants
    :rtype: np.ndarray
    """
    return np.sqrt(lam / (1.0 + np.exp(-2.0 * s * lam * (tt - t0))))

RELIABLE_R2 = 0.45     # r^2/lambda, the documented reliability threshold of the binned diagnostic
SMOOTH_SAMPLES = 2001  # moving-average window of the instantaneous frequency (~2 ms at DT = 1e-6 s)
N_BETA_BINS = 30       # bins in r^2/lambda for the isochrony check (the documented [0, 8] grid)
BETA_X_MAX = 8.0       # r^2/lambda, the upper binning edge of the documented diagnostic
MIN_BIN_SAMPLES = 100  # minimum samples per populated bin of the isochrony check
BETA_DETECT_LIMIT = 1.0  # the smallest resolvable coupling in beta units (the documented
                         # statement: beta = 1 is the smallest coupling this record could resolve)


def rhs_unforced(t: float, state: np.ndarray, lam: float, omega: float, beta: float,
                 relax: float) -> list[float]:
    r"""
    Right-hand side of the unforced Stuart-Landau oscillator
    :math:`\dot z = [s(\lambda-|z|^2)+i(\omega+s\beta(|z|^2-\lambda))]z`: the exact reduction
    of the single-harmonic forced right-hand side for zero forcing (:math:`F_1 = F_0 = F_2 = 0`),
    whose drive bracket vanishes identically, so the reduced form is bitwise-equivalent for the
    unforced integration.

    :param t: time instant :math:`t` in [s] (unused; kept for the solver interface)
    :type t: float
    :param state: state vector :math:`[\operatorname{Re} z, \operatorname{Im} z]`
    :type state: np.ndarray
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: time derivative of the state vector
    :rtype: list[float]
    """
    x, y = state
    r2 = x**2 + y**2
    angular = omega + relax * beta * (r2 - lam)
    return [(relax * (lam - r2)) * x - angular * y,
            (relax * (lam - r2)) * y + angular * x]


def fit_unforced(t: np.ndarray, cl: np.ndarray,
                 tau_start: float = TAU_FIT_UNPITCHED) -> tuple[float, float, float, float]:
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

    # notebook-style validation: unforced simulation from the measured state over the quasi-steady
    # window. This is unforced: the drive terms are zero, so the reduced right-hand side is used.
    # relax scales radial recovery toward the limit cycle, so use 1 as the unscaled default here;
    # it is not an empirically identified recovery rate (the scale comes from the growth route).
    z_stat = z[stat]
    sol = solve_ivp(rhs_unforced, (t[stat][0], t[stat][-1]),
                    [float(np.real(z_stat[0])), float(np.imag(z_stat[0]))],
                    t_eval=t[stat], args=(lam, omega, beta, 1.0), method="DOP853",
                    rtol=1e-8, atol=1e-10)
    rmse = float(np.sqrt(np.mean((cl[stat] - sol.y[0])**2)))
    return lam, omega, beta, rmse


def growth_regression(lam: float, forces_dir: str) -> tuple[float, dict, dict]:
    """
    Herrmann-style regression of the radial equation on the unforced start-up envelope: the
    closed-form logistic fit of :math:`r(t) = \\sqrt{\\lambda / (1 + \\exp(-2 s \\lambda (t - t_0)))}`
    with :math:`\\lambda` held at the identified value. The forces segments of the unpitched
    case are concatenated, the mean-establishment trend is removed by a rolling mean, and an
    RMS-envelope and a peak-envelope variant bound the uncertainty. The adopted value is the
    RMS-envelope fit.

    :param lam: the identified squared limit-cycle radius :math:`\\lambda` in [-]
    :type lam: float
    :param forces_dir: the ``postProcessing/forces`` directory of the unpitched simulation
    :type forces_dir: str
    :return: the identified relaxation scale :math:`s` in [1/s] (the RMS-envelope variant),
             the variant dictionary with the fit parameters of both envelopes and the fit-data
             dictionary with the envelope samples for the persisted product
    :rtype: tuple[float, dict, dict]
    """
    segments = sorted(glob(join(forces_dir, "*", "coefficient.dat")),
                      key=lambda path: float(path.split("/")[-2]))
    ts, cls = [], []
    for segment in segments:
        table = np.loadtxt(segment, comments="#")
        ts.append(table[:, 0])
        cls.append(table[:, 4])          # Time, Cl
    t = np.concatenate(ts)
    cl = np.concatenate(cls)
    order = np.argsort(t)
    t, cl = t[order], cl[order]
    _, unique = np.unique(t, return_index=True)
    t, cl = t[unique], cl[unique]
    dt = float(np.median(np.diff(t)))

    t_b = 1.0 / F_B
    fluc = cl - rolling_mean(cl, max(int(2.0 * t_b / dt) | 1, 3))   # remove the mean establishment
    window = max(int(t_b / dt) | 1, 3)                      # one shedding-period window
    n = len(t)
    idx = np.arange(window // 2, n - window // 2, window // 4)
    env_t = t[idx]
    env_rms = np.sqrt(rolling_mean(fluc**2, window)[idx] * 2.0)   # sinusoidal peak estimate
    env_pk = np.array([np.abs(fluc[i - window // 2:i + window // 2 + 1]).max() for i in idx])

    variants = {}
    for name, env in (("rms", env_rms), ("peak", env_pk)):
        mask = (env_t > 0.06) & (env_t < 0.60) & (env > 0.2 * np.sqrt(lam)) \
            & (env < 1.6 * np.sqrt(lam))
        parameters, _ = curve_fit(partial(logistic_growth, lam), env_t[mask], env[mask],
                                  p0=[600.0, 0.25], maxfev=20000)
        residual = env[mask] - logistic_growth(lam, env_t[mask], *parameters)
        variants[name] = {"s": float(parameters[0]), "t0": float(parameters[1]),
                          "rms_residual": float(np.sqrt((residual**2).mean())),
                          "n_points": int(mask.sum())}
        logger.info("growth regression (%s envelope): s = %.4g 1/s, t0 = %.3g s, "
                    "rms residual = %.3g", name, parameters[0], parameters[1],
                    variants[name]["rms_residual"])
    fit_data = {"env_t_s": env_t, "env_rms": env_rms, "env_peak": env_pk,
                "mask_rms": (env_t > 0.06) & (env_t < 0.60) & (env_rms > 0.2 * np.sqrt(lam))
                & (env_rms < 1.6 * np.sqrt(lam))}
    return variants["rms"]["s"], variants, fit_data


def check_beta(t: np.ndarray, cl: np.ndarray, lam: float, s: float) -> dict:
    """
    Machine check of the isochrony assumption (beta = 0), reproducing the documented diagnostic
    exactly: the full unpitched record (re-centered on the settled mean), the instantaneous
    frequency of the analytic signal smoothed with the documented moving average, binned against
    the squared envelope on the fixed [0, 8] grid with 30 bins, and a linear regression of the
    binned means over the reliable-range bins (:math:`r^2 \\ge 0.45\\lambda`). The phase equation
    predicts a slope of :math:`s \\beta \\lambda / 2\\pi` in Hz per unit :math:`r^2/\\lambda`, so
    the estimate :math:`\\beta = 2\\pi \\cdot \\mathrm{slope} / (s \\lambda)` requires the
    relaxation scale from the growth route (the check runs after ``growth_regression``).

    Verdict: a coupling is resolvable only if :math:`|\\beta| \\ge` ``BETA_DETECT_LIMIT`` (the
    documented statement that beta = 1 is the smallest coupling this record could resolve);
    otherwise the isochronous case beta = 0 is adopted. Note the high-:math:`r^2/\\lambda` bins
    of the full-record diagnostic are contaminated by the startup mean-establishment drift and
    the burst spikes (their bin means are persisted for inspection); the verdict is robust to
    them because the documented detection limit absorbs the artifact level.

    :param t: equidistant time instants of the full unpitched record in [s]
    :type t: np.ndarray
    :param cl: mean-subtracted :math:`c_L` fluctuation of the full record (re-centered on the
               settled mean)
    :type cl: np.ndarray
    :param lam: the identified squared limit-cycle radius :math:`\\lambda` in [-]
    :type lam: float
    :param s: the identified radial relaxation scale :math:`s` in [1/s]
    :type s: float
    :return: the check result with the slope, its standard error, the verdict, the beta estimate
             and the binning metadata including all populated bin means
    :rtype: dict
    """
    z = hilbert(cl)
    r2 = np.abs(z)**2
    phi = np.unwrap(np.angle(z))
    f_inst = np.gradient(phi, t) / (2.0 * np.pi)
    f_inst = pd.Series(f_inst).rolling(SMOOTH_SAMPLES, center=True, min_periods=1).mean().to_numpy()
    x = r2 / lam
    mask = x <= BETA_X_MAX
    result = {"reliable_r2_threshold": RELIABLE_R2, "smoothing_samples": SMOOTH_SAMPLES,
              "n_bins_requested": N_BETA_BINS, "x_binning": [0.0, BETA_X_MAX],
              "detect_limit_beta": BETA_DETECT_LIMIT}
    edges = np.linspace(0.0, BETA_X_MAX, N_BETA_BINS + 1)
    centers, means, counts = [], [], []
    for i_bin in range(N_BETA_BINS):
        in_bin = mask & (x >= edges[i_bin]) & (x < edges[i_bin + 1])
        if int(in_bin.sum()) >= MIN_BIN_SAMPLES:
            centers.append(0.5 * (edges[i_bin] + edges[i_bin + 1]))
            means.append(float(f_inst[in_bin].mean()))
            counts.append(int(in_bin.sum()))
    centers = np.asarray(centers)
    means = np.asarray(means)
    reliable = centers >= RELIABLE_R2
    if reliable.sum() < 3:
        result.update({"significant": False, "note": "fewer than three populated bins in the "
                       "reliable range; the check is inconclusive", "beta_estimate": None})
        return result
    (slope, _), covariance = np.polyfit(centers[reliable], means[reliable], 1, cov=True)
    slope_se = float(np.sqrt(covariance[0, 0]))
    beta_estimate = float(slope * 2.0 * np.pi / (s * lam))
    significant = bool(abs(beta_estimate) >= BETA_DETECT_LIMIT)
    result.update({"significant": significant,
                   "slope_hz_per_r2_lambda": float(slope),
                   "slope_se_hz_per_r2_lambda": slope_se,
                   "beta_estimate": beta_estimate,
                   "n_bins": int(centers.size), "n_bins_reliable": int(reliable.sum()),
                   "bin_counts": counts, "bin_centers": centers.tolist(),
                   "bin_means": means.tolist()})
    return result


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Identify the unforced Stuart-Landau model coefficients "
                                        "from the unpitched URANS record.")
    parser.add_argument("--data-root", default=None,
                        help="data root with the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--output-root", default=None,
                        help="product root for the model-derived intermediates (default: the "
                             "data root; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned products without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def identify_and_persist(data_root: str, output_root: str, record=None) -> dict:
    """
    Identify the unforced coefficients and the growth-route relaxation scale from the unpitched
    record (with the machine isochrony check) and persist the self-describing products under
    ``<output-root>/model_derived/stuart_landau_unforced/``.

    :param data_root: the data root holding the unpitched forces
    :type data_root: str
    :param output_root: the root the products are persisted under (the data tree)
    :type output_root: str
    :param record: optional pre-loaded (t, cl) fit-window record; the extended producer passes
                   the record it loads for the reference amplitude
    :type record: tuple | None
    :return: the identification dictionary (the persisted product's content)
    :rtype: dict
    """
    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    forces_dir = join(unpitched_dir, "postProcessing", "forces")
    product_dir = join(output_root, PRODUCT_SUBDIR)

    # the deployed call chain: load the record from the fit-window start and fit over the
    # loaded window (TSTAR_FIT_UNPITCHED / TSTAR_UNPITCHED_FIT = TAU_FIT_UNPITCHED = 300 tau)
    t, cl = record if record is not None else load_cl(unpitched_dir, TAU_FIT_UNPITCHED)
    lam, omega, beta, rmse = fit_unforced(t, cl, tau_start=TAU_FIT_UNPITCHED)
    r_star = float(np.sqrt(lam))
    logger.info("unforced fit: lambda = %.7e 1/-, omega = %.7e rad/s, beta = %.1f, "
                "r_star = %.7e, reconstruction RMSE = %.3e", lam, omega, beta, r_star, rmse)

    s_growth, variants, fit_data = growth_regression(lam, forces_dir)
    logger.info("adopted growth-route s = %.7g 1/s (RMS-envelope variant)", s_growth)

    # the isochrony check reproduces the documented diagnostic on the full record (loaded from
    # tau = 0 and re-centered on the settled mean); beta = 0 is adopted unless the binned
    # diagnostic finds a resolvable coupling (|beta| >= the documented detection limit)
    t_full, cl_full = load_cl(unpitched_dir, 0.0)
    cl_full = cl_full - cl_full[t_full * U_INF / CHORD > TAU_FIT_UNPITCHED].mean()
    beta_check = check_beta(t_full, cl_full, lam, s_growth)
    if beta_check["significant"]:
        beta = beta_check["beta_estimate"]
        logger.warning("the isochrony check found a resolvable amplitude-frequency coupling "
                       "(slope %.3g Hz per r^2/lambda, beta estimate %.3g >= the detection "
                       "limit %.1f); the fitted beta is adopted -- revisit omega and the "
                       "extended identification", beta_check["slope_hz_per_r2_lambda"],
                       beta_check["beta_estimate"], BETA_DETECT_LIMIT)
    else:
        beta = 0.0
        logger.info("the isochrony check found no resolvable amplitude-frequency coupling "
                    "(slope %.3g Hz per r^2/lambda, beta estimate %.3g, detection limit %.1f); "
                    "beta = 0 adopted", beta_check["slope_hz_per_r2_lambda"],
                    beta_check["beta_estimate"], BETA_DETECT_LIMIT)

    makedirs(product_dir, exist_ok=True)
    identification = {
        "configuration": CONFIGURATION,
        "record": {"path": unpitched_dir, "tau_start": TAU_FIT_UNPITCHED,
                   "tau_unit": "CTU", "t_unit": "s"},
        "unforced": {"lambda": lam, "omega": omega, "beta": beta, "r_star": r_star,
                     "reconstruction_rmse": rmse,
                     "units": {"lambda": "-", "omega": "rad/s", "beta": "-", "r_star": "-",
                               "reconstruction_rmse": "-"}},
        "beta_check": beta_check,
        "growth_route": {"s": s_growth, "s_unit": "1/s", "lambda_used": lam,
                         "lambda_source": "fitted (full precision, this identification)",
                         "variants": variants,
                         "note": "the closed-form logistic fit of the start-up envelope; the "
                                 "RMS-envelope variant is the adopted value"},
        "provenance": {"script": "stuart_landau_model_unforced.py", "model": MODEL_NAME,
                       "created": datetime.now().isoformat(),
                       "fit_window_tau_start": TAU_FIT_UNPITCHED},
    }
    with open(join(product_dir, "unforced_identification.json"), "w") as f_stream:
        dump(identification, f_stream, indent=2)
    np.savez_compressed(join(product_dir, "unforced_growth_fit.npz"), **fit_data,
                        beta_bin_centers=np.asarray(beta_check.get("bin_centers", [])),
                        beta_bin_means=np.asarray(beta_check.get("bin_means", [])))
    logger.info("saved unforced_identification.json and unforced_growth_fit.npz to %s",
                product_dir)
    return identification


def main() -> None:
    """
    Resolve the roots, identify the unforced coefficients and the growth-route relaxation scale
    from the unpitched record, persist the products under the model-derived home and log the
    summary — or log the plan in the dry run.

    :return: None
    :rtype: None
    """
    args = parse_args()
    data_root, data_redirected = resolve_root(args.data_root, "PITCHING_DATA_ROOT",
                                              DEFAULT_DATA_ROOT)
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  data_root)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(output_root, output_redirected)
    logger.info("data root:   %s", data_root)
    logger.info("output root: %s", output_root)

    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    forces_dir = join(unpitched_dir, "postProcessing", "forces")
    product_dir = join(output_root, PRODUCT_SUBDIR)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(forces_dir):
            logger.error("the unpitched forces directory %s does not exist", forces_dir)
            raise SystemExit(1)
        logger.info("would read the unpitched forces under %s", forces_dir)
        logger.info("would write %s", join(product_dir, "unforced_identification.json"))
        logger.info("would write %s", join(product_dir, "unforced_growth_fit.npz"))
        return

    identify_and_persist(data_root, output_root)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
