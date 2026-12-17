r"""
    The model integration of the extended Stuart-Landau model: the pitching-frequency sweep
    for one amplitude (with resume) - the model cases over the f_p grid, the energy-scaled
    spectra of the extended and the CFD-length windows, the no-zero-padding variants, the
    peak-to-peak amplitudes, the frequency-locking classification of both windows and the
    decimated extended-window series (the re-plotting intermediate) - and the CFD no-padding
    spectra helper. The module consumes the fitted coefficients as data (the parameters); the
    producer orchestrates the sweep over the amplitudes and persists the results.

    The module keeps the documented campaign value ``F_B = 14.67493`` Hz locally (the
    waterfall range convention requires it; the constants.py discrepancy is an open owner
    decision).
"""
import numpy as np
from os import makedirs
from os.path import exists, join

from stuart_landau_model_core import solve_case
from utils import classify_model_case, compute_spectrum
from utils import compute_fft
from constants import DECIMATION, DT, F_B


def model_cache_dir(data_root: str) -> str:
    r"""
    Return the model-derived home of the per-amplitude sweep caches: the caches come from the
    model, so they are written under ``<data-root>/model_derived/spectra_model/`` (owner
    directive 2026-12-17). The deployed old-tag caches stay flat under the data root and are
    resolved with the flat fallback in the readers.

    :param data_root: the data root
    :type data_root: str
    :return: the model-derived cache directory
    :rtype: str
    """
    return join(data_root, "model_derived", "spectra_model")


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


def _store_params_match(cached, lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0, e_ref_density,
                        relax, amplitude, tau_settle, f_p_values) -> bool:
    r"""
    Whether a persisted per-variant sweep store carries the fitted parameters of this run (the
    resume validation; all fitted parameters and the settling discard must match).

    :param cached: the loaded store
    :param lam: squared limit-cycle radius
    :param omega: circular frequency
    :param beta: non-isochronicity ratio
    :param f1_1: direct drive, first harmonic
    :param f1_2: direct drive, second harmonic
    :param f0_1: quadratic sideband coupling
    :param f2_1: conjugate coupling
    :param f0_0: nonresonant correction
    :param e_ref_density: reference energy density for the spectral scaling
    :param relax: radial relaxation scale
    :param amplitude: pitching amplitude
    :param tau_settle: settling discard in tau
    :param f_p_values: the pitching-frequency grid
    :return: True when the store matches this run's parameters
    :rtype: bool
    """
    return (np.isclose(cached["lam"], lam, rtol=1e-6)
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
            and int(cached["tau_settle"]) == int(tau_settle)
            and np.array_equal(np.asarray(cached["f_p"]), np.asarray(f_p_values)))


def _cls_from_store(cached, window: str) -> list:
    r"""
    Rebuild the per-case classification dictionaries of one window from a persisted sweep
    store (the classification arrays are persisted alongside the spectra).

    :param cached: the loaded store
    :param window: the window tag (``ext`` or ``cfd``)
    :type window: str
    :return: one classification dictionary per case
    :rtype: list
    """
    return [{"branch": b, "locked": bool(l), "omega_osc": float(o), "r_line": float(r),
             "drift_cycles": np.nan, "near_degenerate": bool(d)}
            for b, l, o, r, d in zip(cached[f"branch_{window}"], cached[f"locked_{window}"],
                                     cached[f"omega_{window}"], cached[f"r_line_{window}"],
                                     cached[f"degenerate_{window}"])]


def sweep_amplitude(amplitude: float, f_p_values: np.ndarray, t_eval: np.ndarray,
                    idx_window: np.ndarray, idx_cfd_window: np.ndarray, lam: float, omega: float,
                    beta: float, f1_1: float, f1_2: float, f0_1: float, f2_1: float, f0_0: float,
                    relax: float, e_ref_density: float, tau_settle: int = 0,
                    data_root: str = ".", model_tag: str = "s_growth",
                    variants: tuple = ("zero_padding",)) -> tuple:
    r"""
    Run the pitching-frequency sweep for one pitching amplitude (with resume): integrate the
    extended Stuart-Landau oscillator for every frequency, compute the energy-scaled spectra of
    the extended and the CFD-length window, the peak-to-peak amplitude (:math:`\Delta c_L`) of the
    CFD-length window and the frequency-locking classification (Herrmann criterion) of both
    windows. The spectra and classifications are persisted to
    ``<data-root>/spectra_model_{model_tag}_A{amplitude:.3f}_scaled.npz`` and reused on a re-run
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
    home = model_cache_dir(data_root)
    pad_path = join(home, f"spectra_model_{model_tag}_A{amplitude:.3f}_scaled_zero_padding.npz")
    nopad_path = join(home, f"spectra_model_{model_tag}_A{amplitude:.3f}_scaled_no_zero_padding.npz")
    f_cl, a_cl, f_cl_cfd_len, a_cl_cfd_len, delta_cl = None, None, None, None, None
    f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd = None, None, None, None
    cls_ext, cls_cfd = None, None
    params = (lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0, e_ref_density, relax, amplitude,
              tau_settle, f_p_values)
    cached_pad = np.load(pad_path) if "zero_padding" in variants and exists(pad_path) else None
    cached_nopad = (np.load(nopad_path) if "no_zero_padding" in variants and exists(nopad_path)
                    else None)
    try:
        if cached_pad is not None and not _store_params_match(cached_pad, *params):
            cached_pad = None
        if cached_nopad is not None and not _store_params_match(cached_nopad, *params):
            cached_nopad = None
    except KeyError:
        cached_pad, cached_nopad = None, None
    if (("zero_padding" not in variants or cached_pad is not None)
            and ("no_zero_padding" not in variants or cached_nopad is not None)):
        if cached_pad is not None:
            f_p_values = cached_pad["f_p"]
            f_cl = cached_pad["f_cl"]
            f_cl_cfd_len = cached_pad["f_cl_cfd"]
            a_cl = cached_pad["a_cl_extended"]
            a_cl_cfd_len = cached_pad["a_cl_cfd_length"]
            delta_cl = cached_pad["delta_cl"]
            cls_ext = _cls_from_store(cached_pad, "ext")
            cls_cfd = _cls_from_store(cached_pad, "cfd")
            print(f"reused the persisted zero-padding store of {pad_path} "
                  "(identical fitted parameters)")
        if cached_nopad is not None:
            f_cl_nopad = cached_nopad["f_cl"]
            a_cl_nopad = cached_nopad["a_cl_extended"]
            f_cl_nopad_cfd = cached_nopad["f_cl_cfd"]
            a_cl_nopad_cfd = cached_nopad["a_cl_cfd_length"]
            print(f"reused the persisted no-zero-padding store of {nopad_path} "
                  "(identical fitted parameters)")
        return (f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
                f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd)
    f_cl, f_cl_nopad = None, None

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

        makedirs(home, exist_ok=True)

    # per-variant intermediate data for re-plotting, saved in the corresponding directories
    # (the root npz remains the resume cache with the full parameter set)
    store_path = join(model_cache_dir(data_root), f"spectra_model_{model_tag}_A{amplitude:.3f}_scaled_zero_padding.npz")
    if "zero_padding" in variants:
        np.savez(store_path,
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
             f0_0=f0_0, e_ref_density=e_ref_density, relax=relax, amplitude=amplitude,
             tau_settle=tau_settle, cl_decimated=np.stack(cl_dec_list),
             dt_decimated=DT * DECIMATION)
    store_path = join(model_cache_dir(data_root), f"spectra_model_{model_tag}_A{amplitude:.3f}_scaled_no_zero_padding.npz")
    if "no_zero_padding" in variants:
        np.savez(store_path,
             f_p=f_p_values, f_cl=f_cl_nopad, f_cl_cfd=f_cl_nopad_cfd,
             a_cl_extended=a_cl_nopad, a_cl_cfd_length=a_cl_nopad_cfd,
             lam=lam, omega=omega, beta=beta, f1_1=f1_1, f1_2=f1_2, f0_1=f0_1, f2_1=f2_1,
             f0_0=f0_0, e_ref_density=e_ref_density, relax=relax, amplitude=amplitude,
             tau_settle=tau_settle, cl_decimated=np.stack(cl_dec_list),
             dt_decimated=DT * DECIMATION)

    return (f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
            f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd)


if __name__ == "__main__":
    pass
