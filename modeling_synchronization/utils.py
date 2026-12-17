"""
    Shared helper functions of the model scripts: the data loaders, the FFT and spectrum
    computation, the frequency-locking classification and the locking-table loader.
"""
import numpy as np
import pandas as pd
import torch as pt

from csv import DictReader
from glob import glob
from os.path import abspath, dirname, join
from scipy.signal import welch, find_peaks, butter, filtfilt, hilbert, detrend
from typing import Union, Tuple
from scipy.interpolate import interp1d
from flowtorch.data import FOAMDataloader, CSVDataloader

# the shared constants live at the repository root; make it importable for every consumer
# that imports this module directly
import sys

_ROOT = dirname(dirname(abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from constants import (CHORD, DECIMATION, DEFAULT_DATA_ROOT, DT, F_B, LOCKING_TABLE_SUBPATH,
                       N_FREQ, U_INF, ZERO_PADDING)


def load_force_coeffs(load_path, usecols=[0, 1, 4], names=["t", "cx", "cy"]) -> pd.DataFrame:
    dirs = sorted(glob(join(load_path, "postProcessing", "forces", "*")), key=lambda x: float(x.split("/")[-1]))
    coeffs = [pd.read_csv(join(p, "coefficient.dat"), sep=r"\s+", comment="#", header=None, usecols=usecols, names=names)
              for p in dirs]
    if len(coeffs) == 1:
        coeffs = coeffs[0]
    else:
        coeffs = pd.concat(coeffs)

    # remove duplicates (resulting from dt < write precision) and reset the idx
    coeffs.drop_duplicates(["t"], inplace=True)
    coeffs.reset_index(inplace=True, drop=True)
    return coeffs


def compute_fft(data: np.ndarray, dt: Union[float, int], nfft: Union[int, None] = None, zero_padding: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    # add some zero-padding
    _f, _a = welch(data, 1/dt, nperseg=len(data), nfft=nfft if nfft is not None else zero_padding * len(data), window="boxcar")
    return _f, _a


def interpolate_uniform(t: np.ndarray, data: np.ndarray, dt: Union[float, int]=1e-6):
    # get start and end time
    t_start, t_end = t[0], t[-1]

    # use standard interpolation to get values at const. dt
    _interpolator = interp1d(t, data, fill_value="extrapolate")
    # dt = float("{:.1e}".format(t[-1] - t[-2]))

    t_new = np.arange(start=t_start + dt, stop=t_end, step=dt)
    return t_new, _interpolator(t_new)


def band_spectrum(x: np.ndarray, fs: float, t_window: float, zero_padding: int = 4) -> Tuple[np.ndarray, np.ndarray, float]:
    r"""
    Hann-windowed, zero-padded single-sided amplitude spectrum used by the frequency-locking
    criterion of Herrmann et al. (2020, Commun. Phys. 3:195). The Hann window is chosen (instead
    of the catalogue boxcar) because a strong out-of-band line, e.g. the forced line at :math:`f_p`,
    leaks into the oscillator band with a boxcar and could fake in-band peaks.

    :param x: (detrended) signal samples at equidistant instants
    :type x: np.ndarray
    :param fs: sampling rate in [Hz]
    :type fs: float
    :param t_window: record length :math:`T` in [s] (defines the spectral resolution :math:`1/T`)
    :type t_window: float
    :param zero_padding: FFT zero-padding factor (interpolation only, catalogue convention)
    :type zero_padding: int
    :return: frequencies in [Hz], amplitudes and the spectral resolution :math:`1/T` in [Hz]
    :rtype: tuple[np.ndarray, np.ndarray, float]
    """
    n = len(x)
    win = np.hanning(n)
    nfft = int(zero_padding * n)
    spec = np.abs(np.fft.rfft(x * win, n=nfft)) * 2.0 / np.sum(win)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, spec, 1.0 / t_window


def band_peaks(freqs: np.ndarray, spec: np.ndarray, f_lo: float, f_hi: float, res: float,
               peak_frac: float = 0.05, prom_frac: float = 0.02) -> list:
    r"""
    Significant peaks inside the band :math:`[f_\mathrm{lo}, f_\mathrm{hi}]` of the locking
    criterion: height above ``peak_frac`` and prominence above ``prom_frac`` of the band maximum.

    :param freqs: frequencies of the spectrum in [Hz]
    :type freqs: np.ndarray
    :param spec: amplitudes of the spectrum
    :type spec: np.ndarray
    :param f_lo: lower band edge in [Hz]
    :type f_lo: float
    :param f_hi: upper band edge in [Hz]
    :type f_hi: float
    :param res: spectral resolution :math:`1/T` in [Hz]
    :type res: float
    :param peak_frac: peak height threshold, fraction of the band maximum
    :type peak_frac: float
    :param prom_frac: peak prominence threshold, fraction of the band maximum
    :type prom_frac: float
    :return: significant peaks as (frequency, amplitude, global bin index) tuples
    :rtype: list
    """
    idx_band = np.where((freqs >= f_lo) & (freqs <= f_hi))[0]
    sub = spec[idx_band]
    # Include the adjacent out-of-band bins in the local-maximum search (and filter the
    # resulting peaks back to the band): find_peaks ignores array endpoints, which would
    # otherwise drop a genuine spectral maximum that happens to fall on a band edge.  The
    # neighbours also prevent a tail of a peak centred outside the band from being counted.
    idx_lo, idx_hi = int(idx_band[0]), int(idx_band[-1])
    lo_ext = max(0, idx_lo - 1)
    hi_ext = min(len(spec) - 1, idx_hi + 1)
    sub_ext = spec[lo_ext:hi_ext + 1]
    peaks, _ = find_peaks(sub_ext, height=peak_frac * sub.max(),
                          prominence=prom_frac * sub.max(),
                          distance=max(1, int(round(res / (freqs[1] - freqs[0])))))
    return [(float(freqs[lo_ext + p]), float(sub_ext[p]), int(lo_ext + p))
            for p in peaks if idx_lo <= lo_ext + p <= idx_hi]


def interpolate_peak(freqs: np.ndarray, spec: np.ndarray, bin_idx: int) -> Tuple[float, float]:
    r"""
    Parabolic (log-magnitude) interpolation of a spectral peak for sub-bin precision of the line
    frequency (~0.02-0.05 Hz); falls back to the bin values at array edges.

    :param freqs: frequencies of the spectrum in [Hz]
    :type freqs: np.ndarray
    :param spec: amplitudes of the spectrum
    :type spec: np.ndarray
    :param bin_idx: index of the peak bin
    :type bin_idx: int
    :return: refined frequency in [Hz] and the peak-bin amplitude
    :rtype: tuple[float, float]
    """
    if bin_idx <= 0 or bin_idx >= len(spec) - 1:
        return float(freqs[bin_idx]), float(spec[bin_idx])
    y0, y1, y2 = np.log(spec[bin_idx - 1:bin_idx + 2] + 1e-300)
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    df = freqs[1] - freqs[0]
    return float(freqs[bin_idx] + delta * df), float(spec[bin_idx])


def classify_locking_hilbert(x: np.ndarray, fs: float, t_window: float, f_pitch: float, f_b: float,
                              band: Tuple[float, float] = (0.5, 1.8), cutoff_factor: float = 1.3,
                              filt_order: int = 5, drift_limit: float = 0.5,
                              delta_hz: float = None) -> dict:
    r"""
    Frequency-locking criterion following the processing of Herrmann et al. (2020, "Modeling
    synchronization in forced turbulent oscillator flows", Commun. Phys. 3:195, Methods): the
    signal is low-pass filtered (Butterworth, cutoff ``cutoff_factor`` * :math:`f_b`), the
    analytic signal is built via Hilbert transform, and the mean response frequency is computed
    as the mean of the instantaneous phase derivative. A case is classified as locked when the
    mean frequency is within ``delta_hz`` of a synchronization target :math:`k f_p` (1:1, 2:1,
    1:2), with ``delta_hz`` defaulting to ``drift_limit / t_window`` (analogous to the
    phase-drift tolerance used by the spectral criterion).

    This is an alternative to :func:`classify_locking` (spectral-peak / forced-family
    criterion). It does not replace :func:`classify_locking`.

    :param x: (detrended) signal samples at equidistant instants
    :type x: np.ndarray
    :param fs: sampling rate in [Hz]
    :type fs: float
    :param t_window: record length :math:`T` in [s]
    :type t_window: float
    :param f_pitch: pitching (forcing) frequency :math:`f_p` in [Hz]
    :type f_pitch: float
    :param f_b: natural buffet frequency :math:`f_b` in [Hz]
    :type f_b: float
    :param band: accepted oscillator band as fractions of :math:`f_b` (used as sanity bound)
    :type band: tuple[float, float]
    :param cutoff_factor: Butterworth low-pass cutoff as multiple of :math:`f_b`
    :type cutoff_factor: float
    :param filt_order: Butterworth filter order
    :type filt_order: int
    :param drift_limit: allowed phase drift over the window, in cycles (sets default delta)
    :type drift_limit: float
    :param delta_hz: frequency tolerance in [Hz]; defaults to ``drift_limit / t_window``
    :type delta_hz: float
    :return: dictionary with keys ``branch``, ``locked``, ``omega_osc``, ``r_line``,
             ``drift_cycles``, ``near_degenerate`` (same schema as :func:`classify_locking`)
    :rtype: dict
    """
    if delta_hz is None:
        delta_hz = drift_limit / t_window

    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    cutoff = cutoff_factor * f_b
    nyq = 0.5 * fs
    if cutoff >= nyq:
        xf = x
    else:
        b, a = butter(filt_order, cutoff / nyq, btype="low")
        xf = filtfilt(b, a, x)

    analytic = hilbert(xf)
    amp = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic))
    inst_freq = np.gradient(phase, 1.0 / fs) / (2.0 * np.pi)
    # discard edges to reduce Hilbert/filter transients
    n_edge = max(int(0.05 * len(inst_freq)), 1)
    omega_osc = float(np.mean(inst_freq[n_edge:-n_edge]))
    r_line = float(np.mean(amp[n_edge:-n_edge]))

    # sanity bound: keep classification but mark outside-band as quasi
    in_band = (band[0] * f_b) <= omega_osc <= (band[1] * f_b)

    branch, locked, drift = "quasi", False, np.nan
    if in_band:
        for name, k_target in (("1:1", 1.0), ("2:1", 2.0), ("1:2", 0.5)):
            target = k_target * f_pitch
            d = omega_osc - target
            if abs(d) <= delta_hz:
                branch = name
                locked = True
                drift = d * t_window
                break

    degenerate = bool(locked and branch in ("1:1", "2:1", "1:2")
                      and abs({"1:1": 1.0, "2:1": 2.0, "1:2": 0.5}[branch] * f_pitch - f_b) < 1.0 / t_window)
    return {"branch": branch, "locked": locked, "omega_osc": omega_osc, "r_line": r_line,
            "drift_cycles": drift, "near_degenerate": degenerate}


def classify_locking(x: np.ndarray, fs: float, t_window: float, f_pitch: float, f_b: float,
                     band: Tuple[float, float] = (0.5, 1.8), zero_padding: int = 4,
                     peak_frac: float = 0.05, prom_frac: float = 0.02,
                     fam_tol_cycles: float = 2.0, drift_limit: float = 0.5) -> dict:
    r"""
    Frequency-locking synchronization criterion of Herrmann et al. (2020, "Modeling
    synchronization in forced turbulent oscillator flows", Commun. Phys. 3:195), adapted to the
    lift-coefficient time series of the pitching sweep (deployed implementation:
    ``modeling_synchronization/criterion_spectral.py``,
    deployed at the URANS campaign level). Per case:

    1. locate the significant spectral lines in the oscillator band
       :math:`B =` ``band`` :math:`\cdot f_b` (Hann window, zero-padded);
    2. oscillator isolation: peaks within ``fam_tol_cycles`` :math:`/T` of :math:`n f_p / 2`
       (:math:`n = 1 \ldots 8`) belong to the forced family (direct forced response, its
       harmonics and subharmonics) and carry no synchronization information; any significant
       peak outside the family is an independent oscillator line (:math:`f_b` or a sideband)
       :math:`\rightarrow` quasiperiodic, not synchronized;
    3. if the band content is exclusively the forced family, the response is periodic at a
       multiple of :math:`f_p` and the dominant peak sets the branch: :math:`\approx f_p`
       :math:`\rightarrow` 1:1, :math:`\approx 2 f_p` :math:`\rightarrow` 2:1 (superharmonic),
       :math:`\approx f_p / 2` :math:`\rightarrow` 1:2 (subharmonic), otherwise "other";
    4. quantitative verification: the dominant-line frequency is refined by parabolic
       interpolation and the phase-drift test
       :math:`|(\omega - k f_p) T| <` ``drift_limit`` (half a cycle over the window) must pass;
    5. degeneracy flag: a locked case whose :math:`k f_p` coincides with :math:`f_b` within the
       spectral resolution :math:`1/T` cannot be distinguished from a quasiperiodic oscillator
       that happens to run at :math:`k f_p`.

    The signal should be detrended and, for turbulent (broadband) data, low-pass decimated by
    the caller; model signals are band-limited by construction, so plain slicing decimation is
    alias-free there.

    :param x: (detrended) signal samples at equidistant instants
    :type x: np.ndarray
    :param fs: sampling rate in [Hz]
    :type fs: float
    :param t_window: record length :math:`T` in [s]
    :type t_window: float
    :param f_pitch: pitching (forcing) frequency :math:`f_p` in [Hz]
    :type f_pitch: float
    :param f_b: natural buffet frequency :math:`f_b` in [Hz]
    :type f_b: float
    :param band: oscillator band of interest, fractions of :math:`f_b`
    :type band: tuple[float, float]
    :param zero_padding: FFT zero-padding factor
    :type zero_padding: int
    :param peak_frac: peak height threshold, fraction of the band maximum
    :type peak_frac: float
    :param prom_frac: peak prominence threshold, fraction of the band maximum
    :type prom_frac: float
    :param fam_tol_cycles: family attribution tolerance, multiples of :math:`1/T`
    :type fam_tol_cycles: float
    :param drift_limit: allowed phase drift over the window, in cycles
    :type drift_limit: float
    :return: dictionary with the keys ``branch`` ("quasi" / "1:1" / "2:1" / "1:2" / "other" /
             "drift-fail"), ``locked`` (bool), ``omega_osc`` (refined dominant-line frequency in
             [Hz], NaN if no peak), ``r_line`` (dominant-line amplitude, NaN if no peak),
             ``drift_cycles`` (phase drift of the locked branch, NaN otherwise) and
             ``near_degenerate`` (bool)
    :rtype: dict
    """
    freqs, spec, res = band_spectrum(x, fs, t_window, zero_padding=zero_padding)
    peaks = band_peaks(freqs, spec, band[0] * f_b, band[1] * f_b, res, peak_frac=peak_frac,
                       prom_frac=prom_frac)
    fam_tol = fam_tol_cycles * res
    family_freqs = [n * f_pitch / 2.0 for n in range(1, 9)]
    residual = [p for p in peaks if min(abs(p[0] - ff) for ff in family_freqs) > fam_tol]
    if residual:
        branch, dominant = "quasi", max(peaks, key=lambda p: p[1])
    elif not peaks:
        branch, dominant = "other", None
    else:
        dominant = max(peaks, key=lambda p: p[1])
        branch = "other"
        for name, target in (("1:1", f_pitch), ("2:1", 2.0 * f_pitch), ("1:2", 0.5 * f_pitch)):
            if abs(dominant[0] - target) <= fam_tol:
                branch, dominant = name, dominant
                break

    if dominant is not None:
        omega_osc, r_line = interpolate_peak(freqs, spec, dominant[2])
    else:
        omega_osc, r_line = np.nan, np.nan

    k_target = {"1:1": 1.0, "2:1": 2.0, "1:2": 0.5}.get(branch)
    if k_target is not None:
        drift = (omega_osc - k_target * f_pitch) * t_window
        locked = abs(drift) < drift_limit
        if not locked:
            branch = "drift-fail"
    else:
        drift, locked = np.nan, False

    degenerate = bool(locked and k_target is not None and abs(k_target * f_pitch - f_b) < 1.0 / t_window)
    return {"branch": branch, "locked": locked, "omega_osc": omega_osc, "r_line": r_line,
            "drift_cycles": drift, "near_degenerate": degenerate}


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


def compute_spectrum(cl: np.ndarray, energy: float | None = None,
                     zero_padding: int = ZERO_PADDING) -> tuple[np.ndarray, np.ndarray]:
    r"""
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
    r"""
    Apply the frequency-locking synchronization criterion of Herrmann et al. (2020) to one model
    :math:`c_L` window (identical processing as the deployed CFD classification in
    ``urans_locking_classification/criterion_spectral.py``: linear detrend, decimation to
    5 kHz, Hann-windowed zero-padded band spectrum, forced-family isolation, dominant-peak
    branch and phase-drift test). The model signals are band-limited by construction (limit
    cycle, forcing and their nonlinear mixing products only, no turbulent background), so plain
    slicing decimation is aliasing-free and much cheaper than the FIR decimation required for the
    turbulent CFD signals.

    :param cl_window: :math:`c_L` values of the (quasi-steady) window at equidistant instants
    :type cl_window: np.ndarray
    :param f_p: pitching frequency of the case in [Hz]
    :type f_p: float
    :return: classification dictionary of ``classify_locking``
    :rtype: dict
    """
    x = detrend(cl_window, type="linear")
    x_dec = x[::DECIMATION]
    t_window = len(cl_window) * DT
    return classify_locking(x_dec, 1.0 / (DT * DECIMATION), t_window, f_p, F_B)


def load_locking_table(data_root: str = "") -> dict:
    r"""
    Load the CFD classification of the pitching sweep (Herrmann frequency-locking criterion,
    computed by ``criterion_spectral.py``) from its CSV table. The CFD panel of the Arnold
    tongue comparison is taken from this table, so both panels of the comparison use one and
    the same criterion.

    :param data_root: data root holding ``model_derived/locking_table/spectral.csv``
                     (default: the deployed ``run/data``)
    :type data_root: str
    :return: classification rows keyed by ``(amplitude string, pitching frequency in [Hz])``
    :rtype: dict
    """
    base = data_root if data_root else DEFAULT_DATA_ROOT
    csv_path = join(base, LOCKING_TABLE_SUBPATH)
    locking = {}
    with open(csv_path) as f_in:
        for row in DictReader(f_in):
            key = (f"{float(row['amp_deg']):g}", float(row["f_p_Hz"]))
            locking[key] = {"branch": row["branch"], "locked": row["locked"] == "True",
                            "omega_osc": float(row["omega_osc_Hz"]), "r_line": float(row["r_line"]),
                            "near_degenerate": row["near_degenerate"] == "True"}
    return locking


if __name__ == "__main__":
    pass
