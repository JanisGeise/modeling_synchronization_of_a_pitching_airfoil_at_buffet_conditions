r"""
    The producer of the extended Stuart-Landau model: the identification pipeline (the
    unforced fit, the nonresonant diagnostic, the tongue widths, the classification matches,
    the sideband calibration, the relaxation-scale calibration), the model integration over
    the pitching-frequency sweep, the persistence of the tables and the model-derived
    intermediates. The rendering is the plotters' job (plot_locking_response.py,
    plot_mean_response.py, plot_arnold_tongue.py, plot_frequency_sweep.py,
    plot_fft_spectrum.py, the response surfaces).

    The module orchestrates the fitting (stuart_landau_identification.py) and the model
    integration (stuart_landau_integration.py), writes the tables and the reports, and
    persists the model-derived intermediates. The configuration selects the fitted-parameter
    set and the catalogue (s_from_unforced: the growth-regime s from the unforced start-up
    envelope; s_from_resonant_balance: the resonant-balance calibration); the model-cache
    tags and the catalogue directories carry the configuration name. The catalogue readme is
    written by the separate write_extended_readme.py from the persisted identification report.
"""
import logging
import sys
import time

import numpy as np
import torch as pt

from argparse import ArgumentParser, Namespace
from csv import DictWriter
from json import dump
from os import makedirs, environ
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
POST_DIR = join(ROOT, "post_processing")
# priority: the model-side utils (data loaders) must resolve before the plotting-side
# loaders-only utils, so the model directory comes first; the shared interface helpers live
# in the plotting directory and resolve by their unique name
for path in (MODEL_DIR, POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from stuart_landau_identification import (AMPLITUDES, CALIB_CASE, RES_CASE, TSTAR_CFD_END,
                                          TSTAR_END, TSTAR_START, measure_nonresonant,
                                          fit_f1_1, fit_f1_2, fit_f2_1, fit_f0_1, fit_relax)
from stuart_landau_integration import sweep_amplitude
from stuart_landau_model_core import solve_case, unforced_reference_amplitude
import criterion_spectral
import stuart_landau_model_unforced
from utils import load_cl, load_locking_table
from script_interface import DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard, resolve_root
from constants import (ALPHA0_DEG, AMPLITUDES_SWEEP, CASE_AMPLITUDE_DEG, CASE_F_P,
                       CASE_F_P_HIGH, CHORD, CFD_CACHE_NAME, DT, F_B, F_P_CALIB, F_P_RES,
                       F_P_SWEEP_END, F_P_SWEEP_START, SETTLE_RELAXATION_TIMES,
                       S_FROM_RESONANT_BALANCE, S_FROM_UNFORCED, TAU_FIT_UNPITCHED, U_INF,
                       UNPITCHED_SUBPATH)

logger = logging.getLogger(__name__)

# the configuration mapping: the fitted-parameter home (the model-derived intermediates) per
# configuration; the model-cache tag and the catalogue directory carry the configuration name
CONFIGURATIONS = {
    S_FROM_UNFORCED: {"coefficients_csv": join("model_derived", "identified_coefficients",
                                               "s_from_unforced.csv")},
    S_FROM_RESONANT_BALANCE: {"coefficients_csv": join("model_derived", "identified_coefficients",
                                                       "resonant_balance.csv")},
}


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the configuration, the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Run the extended-model pipeline: the identification "
                                        "and the model integration.")
    parser.add_argument("--configuration", choices=("s_from_unforced", "s_from_resonant_balance"),
                        default="s_from_unforced",
                        help="the fitted-parameter configuration to identify and integrate "
                             "(default: s_from_unforced)")
    parser.add_argument("--output-root", default=None,
                        help="plots root for the extended catalogue (default: the deployed "
                             "run/plots; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root with the read-only inputs and the model-derived "
                             "products (default: the deployed run/data; environment fallback "
                             "PITCHING_DATA_ROOT)")
    parser.add_argument("--fits-only", action="store_true",
                        help="run only the identifications (with the settled windows) and "
                             "write the coefficient outputs, skipping the 313-case sweep "
                             "per amplitude")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned products without "
                             "reading, computing or writing anything")
    parser.add_argument("--variants", default="zero_padding",
                        help="the persisted per-variant sweep stores: zero_padding (default), "
                             "no_zero_padding, or both; the resume cache always carries both "
                             "variants, so a later run materializes a missing store without "
                             "re-integrating")
    parser.add_argument("--amplitudes", default=None,
                        help="comma-separated subset of the sweep amplitudes in [deg], "
                             "e.g. --amplitudes 0.700 (default: all; with a subset the "
                             "aggregate tables, the intermediates and the report are "
                             "skipped and only the per-amplitude caches are written)")
    return parser.parse_args()


def clean_json_value(value):
    """
    Recursively convert numpy scalars, arrays and booleans to plain Python types so the
    identification report can be exported to JSON.

    :param value: the value to clean
    :type value: object
    :return: the plain-Python representation
    :rtype: object
    """
    if isinstance(value, dict):
        return {key: clean_json_value(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json_value(val) for val in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_tongue_widths_csv(widths11: list[dict], out_dir: str) -> str:
    """
    Write the measured 1:1 tongue half-widths of the deployed CFD classification (the
    identification data of :math:`F^1_1`) to ``tongue_widths_cfd.csv``.

    :param widths11: per-amplitude width table of ``fit_f1_1``
    :type widths11: list[dict]
    :param out_dir: the model-derived products directory
    :type out_dir: str
    :return: path of the written CSV
    :rtype: str
    """
    path = join(out_dir, "tongue_widths_cfd.csv")
    fields = ["amp_deg", "A_p_over_alpha0", "half_width_span_Hz", "half_width_upper_Hz",
              "upper_slope_Hz_per_deg"]
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=fields)
        writer.writeheader()
        for row in widths11:
            writer.writerow({"amp_deg": f"{row['amplitude']:.3f}",
                             "A_p_over_alpha0": f"{row['amplitude'] / ALPHA0_DEG:.4f}",
                             "half_width_span_Hz": f"{row['half_width_span']:.4f}",
                             "half_width_upper_Hz": f"{row['half_width_upper']:.4f}",
                             "upper_slope_Hz_per_deg": f"{row['upper_slope']:.4f}"})
    return path


def write_match_csv(name: str, report: dict, out_dir: str) -> str:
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
    :param out_dir: the model-derived products directory
    :type out_dir: str
    :return: path of the written CSV
    :rtype: str
    """
    path = join(out_dir, f"classification_match_{name}.csv")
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


def write_nonresonant_csv(rows: list[dict], per_case: list[dict], out_dir: str) -> str:
    """
    Write the nonresonant diagnostic for :math:`F^0_0` (per-case physical buffet-line amplitudes,
    radius ratios and line positions of the far-detuned cases, plus the per-amplitude summary) to
    ``nonresonant_diagnostic.csv``.

    :param rows: per-amplitude summary rows of ``measure_nonresonant``
    :type rows: list[dict]
    :param per_case: per-case diagnostic rows of ``measure_nonresonant``
    :type per_case: list[dict]
    :param out_dir: the model-derived products directory
    :type out_dir: str
    :return: path of the written CSV
    :rtype: str
    """
    path = join(out_dir, "nonresonant_diagnostic.csv")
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


def write_identification_json(report: dict, out_dir: str) -> str:
    """
    Write the complete identification report (unforced parameters, all identified coefficients
    with their procedures, constraint intervals, candidate losses, match comparisons, tongue
    widths, nonresonant diagnostic and timing) to ``identification_report.json`` - the
    machine-readable log of the whole identification.

    :param report: identification report dictionary
    :type report: dict
    :param out_dir: the model-derived products directory
    :type out_dir: str
    :return: path of the written JSON
    :rtype: str
    """
    path = join(out_dir, "identification_report.json")
    with open(path, "w") as f_out:
        dump(clean_json_value(report), f_out, indent=2)
    return path


def write_locking_csv(f_p_values: np.ndarray, cls_by_amplitude: list, amplitudes: list[float],
                      out_dir: str) -> str:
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
    :param out_dir: the model-derived products directory
    :type out_dir: str
    :return: path of the written CSV
    :rtype: str
    """
    path = join(out_dir, "locking_table_model.csv")
    fields = ["amp_deg", "A_p_over_alpha0", "f_p_Hz", "f_p_over_f_b", "branch", "locked",
              "omega_osc_Hz", "omega_osc_over_f_b", "r_line", "near_degenerate"]
    with open(path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=fields)
        writer.writeheader()
        for amplitude, cls in zip(amplitudes, cls_by_amplitude):
            for f_p, res in zip(f_p_values, cls):
                writer.writerow({"amp_deg": f"{amplitude:.3f}",
                                 "A_p_over_alpha0": f"{amplitude / ALPHA0_DEG:.4f}",
                                 "f_p_Hz": f"{f_p:.3f}", "f_p_over_f_b": f"{f_p / F_B:.4f}",
                                 "branch": res["branch"], "locked": res["locked"],
                                 "omega_osc_Hz": f"{res['omega_osc']:.6f}",
                                 "omega_osc_over_f_b": f"{res['omega_osc'] / F_B:.6f}",
                                 "r_line": f"{res['r_line']:.6f}",
                                 "near_degenerate": res["near_degenerate"]})
    return path


def write_coefficients_csv(coefficients: list[dict], csv_path: str) -> str:
    """
    Write the identified coefficients of the extended model to the fitted-parameters CSV in
    the model-derived home (symbol, value, unit, meaning, identification).

    :param coefficients: one row per coefficient
    :type coefficients: list[dict]
    :param csv_path: the path of the fitted-parameters CSV
    :type csv_path: str
    :return: path of the written CSV
    :rtype: str
    """
    fields = ["symbol", "value", "unit", "meaning", "identification"]
    with open(csv_path, "w", newline="") as f_out:
        writer = DictWriter(f_out, fieldnames=fields)
        writer.writeheader()
        for row in coefficients:
            writer.writerow(row)
    return csv_path


def main() -> None:
    """
    Run the extended-model pipeline: the identification (the unforced fit, the nonresonant
    diagnostic, the tongue widths, the relaxation-scale calibration - the growth regression
    for the default configuration, the two-pass resonant-balance calibration for the
    complementary one - the classification matches and the sideband calibration), the model
    integration over the pitching-frequency sweep for all amplitudes, and the persistence of
    the tables, the reports and the model-derived intermediates. The figures are rendered by
    the plotters from the persisted products; the catalogue readme is written by the separate
    write_extended_readme.py.

    :return: None
    :rtype: None
    """
    args = parse_args()
    configuration = CONFIGURATIONS[args.configuration]
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, data_redirected = resolve_root(args.data_root, "PITCHING_DATA_ROOT",
                                              DEFAULT_DATA_ROOT)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    variants = {"zero_padding": ("zero_padding",),
                "no_zero_padding": ("no_zero_padding",),
                "both": ("zero_padding", "no_zero_padding")}[args.variants]
    if args.amplitudes is None:
        amplitudes_sweep = AMPLITUDES_SWEEP
        restricted_sweep = False
    else:
        amplitudes_sweep = [f"{float(a):g}" for a in args.amplitudes.split(",") if a.strip()]
        unknown = [a for a in amplitudes_sweep if a not in AMPLITUDES_SWEEP]
        if unknown:
            logger.error("unknown sweep amplitudes %s (available %s)", unknown,
                         AMPLITUDES_SWEEP)
            raise SystemExit(1)
        restricted_sweep = True
        logger.info("restricted sweep to the amplitudes %s (per-amplitude caches only; the "
                    "aggregate tables, the intermediates and the report are skipped)",
                    amplitudes_sweep)
    check_output_guard(output_root, output_redirected)
    logger.info("output root: %s", output_root)
    logger.info("data root:   %s", data_root)
    logger.info("configuration: %s", args.configuration)

    # the extended catalogue's output directories (the plots tree) and the model-derived
    # products home (the data tree)
    ext_plots_dir = join(output_root, "synchronization_analysis_4_stuart_landau_extended",
                         args.configuration)
    products_dir = join(data_root, "model_derived", "stuart_landau_extended",
                        args.configuration)
    identification_dir = join(products_dir, "identification")
    coefficients_dir = join(data_root, "model_derived", "identified_coefficients")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        logger.info("would compute the spectral locking table if missing (%s)",
                    join(data_root, "model_derived", "locking_table", "spectral.csv"))
        logger.info("would run the unforced identification from the unpitched record %s",
                    join(data_root, UNPITCHED_SUBPATH))
        logger.info("would identify the coefficients and write %s",
                    join(data_root, configuration["coefficients_csv"]))
        logger.info("would persist the identification data to %s",
                    join(identification_dir, "identification_data.json"))
        if args.fits_only:
            logger.info("would write %s and stop (fits only)",
                        join(products_dir, "identification_report.json"))
        else:
            logger.info("would sweep %d amplitudes x %d pitching frequencies with the model "
                        "caches %s", len(amplitudes_sweep),
                        len(np.arange(F_P_SWEEP_START, F_P_SWEEP_END + 0.0625, 0.125)),
                        join(data_root, "model_derived", "spectra_model",
                             f"spectra_model_{args.configuration}_*"))
            logger.info("would write the tables and the identification report to %s",
                        products_dir)
        return

    makedirs(products_dir, exist_ok=True)
    makedirs(identification_dir, exist_ok=True)
    makedirs(coefficients_dir, exist_ok=True)

    t0 = time.perf_counter()
    timing = {}
    cfd_pt = join(data_root, CFD_CACHE_NAME)

    # the deployed spectral criterion table: computed automatically as part of the pipeline
    # (owner directive 2026-12-17: the extended script creates all the data except hilbert);
    # the classification is deterministic, so an existing table is reused
    t_phase = time.perf_counter()
    locking_table_path = join(data_root, "model_derived", "locking_table", "spectral.csv")
    if exists(locking_table_path):
        logger.info("the spectral locking table exists: %s", locking_table_path)
    else:
        logger.info("the spectral locking table is missing - running the spectral criterion")
        criterion_spectral.compute_locking_table(data_root)
    timing["criterion"] = time.perf_counter() - t_phase

    # the unforced identification: the fit, the isochrony check and the growth-route s, with
    # the self-describing products (owner directive 2026-12-17: created by the pipeline)
    t_phase = time.perf_counter()
    t_unpitched, cl_unpitched = load_cl(join(data_root, UNPITCHED_SUBPATH), TAU_FIT_UNPITCHED)
    identification_unforced = stuart_landau_model_unforced.identify_and_persist(
        data_root, data_root, record=(t_unpitched, cl_unpitched))
    timing["unforced"] = time.perf_counter() - t_phase
    unforced = identification_unforced["unforced"]
    lam, omega, beta = unforced["lambda"], unforced["omega"], unforced["beta"]
    fit_rmse = unforced["reconstruction_rmse"]
    assert lam > 0.0, f"the fitted squared limit-cycle radius must be positive, got {lam:.3e}"
    r_star = np.sqrt(lam)
    logger.info("unforced fit: lambda = %.4e [-], f_LC = %.4f Hz, beta = %.4f, "
                "sqrt(lambda) = %.4f, reconstruction RMSE = %.3e",
                lam, omega / (2.0 * np.pi), beta, r_star, fit_rmse)

    # unpitched reference line amplitude for the nonresonant diagnostic
    a_b0 = unforced_reference_amplitude(t_unpitched, cl_unpitched, tau_start=TAU_FIT_UNPITCHED)
    logger.info("unforced buffet line amplitude (physical): %.4f (limit-cycle radius %.4f)",
                a_b0, r_star)

    # deployed CFD classification (Herrmann frequency locking) - the identification data source
    locking = load_locking_table(data_root)

    # Diagnostic q=(R^2-1)/Ap trends from about 0 to -0.76 1/deg as Ap rises.
    # That amplitude dependence does not identify one constant F0_0; this model fixes it to zero.
    t_phase = time.perf_counter()
    nonres, nonres_per_case = measure_nonresonant(a_b0, cfd_pt)
    timing["nonresonant"] = time.perf_counter() - t_phase
    f0_0 = 0.0
    logger.info("nonresonant diagnostic (r0'/r0 over the far-detuned cases): %s",
                ", ".join(f"A{row['amplitude']:.3f}: {row['radius_ratio_mean']:.3f}"
                          for row in nonres))

    # F1_1 from the 1:1 tongue widths of the deployed classification
    t_phase = time.perf_counter()
    f1_1, widths11 = fit_f1_1(locking, lam, beta)
    timing["widths"] = time.perf_counter() - t_phase
    logger.info("F1_1 (1:1 tongue widths, upper-edge regression): %.4e 1/(s deg)", f1_1)

    # radial relaxation scale: the growth route (the default configuration) identifies it from
    # the unforced start-up growth envelope (stuart_landau_model_unforced.growth_regression);
    # the resonant-balance route from the bounded near-resonant response (needs F1_1 only; the
    # second-harmonic and parametric drives are off-resonant at the near-resonant case) with
    # the two-pass calibration: pass 1 on the current window gives the s estimate that defines
    # the settling discard (SETTLE_RELAXATION_TIMES amplitude-relaxation times, converted to
    # tau); pass 2 re-fits s on the settled window
    t_phase = time.perf_counter()
    if args.configuration == S_FROM_UNFORCED:
        relax = identification_unforced["growth_route"]["s"]
        relax_report = {"route": "unforced start-up growth-envelope fit (closed-form logistic, "
                                  "nonlinear least squares)",
                        "rms_envelope": identification_unforced["growth_route"]["variants"]["rms"],
                        "peak_envelope": identification_unforced["growth_route"]["variants"]["peak"]}
        logger.info("growth-regime relaxation scale: s = %.4e 1/s (peak-envelope variant "
                    "s = %.4e 1/s)", relax,
                    identification_unforced["growth_route"]["variants"]["peak"]["s"])
        tau_settle = int(np.ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax * lam) * U_INF / CHORD))
    else:
        relax0, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, cfd_pt=cfd_pt)
        tau_settle = int(np.ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax0 * lam) * U_INF / CHORD))
        logger.info("pass-1 relaxation estimate: s0 = %.4e 1/s (1/(2 s0 lambda) = %.3f s)",
                    relax0, 1.0 / (2.0 * relax0 * lam))
        relax, relax_report = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0,
                                        tau_settle, cfd_pt=cfd_pt)
    logger.info("settling discard: %d tau = %.3f s -> windows shift to tau (%.0f, %.0f] "
                "(CFD length) and (%.0f, %.0f] (extended)", tau_settle,
                tau_settle * CHORD / U_INF, TSTAR_START + tau_settle,
                TSTAR_CFD_END + tau_settle, TSTAR_START + tau_settle, TSTAR_END + tau_settle)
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
                                tau_settle, cfd_pt=cfd_pt)
    timing["sidebands"] = time.perf_counter() - t_phase

    # the identified coefficients (constructed here so the args.fits_only smoke test persists them)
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
                           + ("+ geometric midpoint (Eq. 17, n=2)"
                              if match12.get("method") == "geometric_midpoint"
                              else "+ classification match (Eq. 17, n=2)")},
        {"symbol": "F2_1", "value": f"{f2_1:.6e}", "unit": "1/(s deg)",
         "meaning": "conjugate/parametric coupling (1:2 tongue)",
         "identification": f"constraint interval [{match21['lower']:.2f}, {match21['upper']:.2f}] "
                           + ("+ geometric midpoint (Eq. 21, n=1)"
                              if match21.get("method") == "geometric_midpoint"
                              else "+ classification match (Eq. 21, n=1)")},
        {"symbol": "F0_1", "value": f"{f0_1:.6e}", "unit": "1/(s deg)",
         "meaning": "quadratic sideband coupling",
         "identification": f"sideband amplitudes of {CALIB_CASE} (Nelder-Mead)"},
        {"symbol": "F0_0", "value": f"{f0_0:.1f}", "unit": "1/(s deg)",
         "meaning": "nonresonant correction", "identification": "diagnostic only; fixed to zero, not estimated"},
        {"symbol": "s", "value": f"{relax:.6e}", "unit": "1/s",
         "meaning": "radial relaxation scale",
         "identification": ("unforced start-up growth-envelope fit (closed-form logistic, "
                            "nonlinear least squares)" if args.configuration == S_FROM_UNFORCED
                            else f"bounded near-resonant response of {RES_CASE} (sigma_r analog)")},
        {"symbol": "tau_settle", "value": f"{tau_settle:d}", "unit": "tau",
         "meaning": "settling discard before the analysis windows",
         "identification": f"{SETTLE_RELAXATION_TIMES:.0f} amplitude-relaxation times at the "
                           + ("growth-regime s" if args.configuration == S_FROM_UNFORCED
                              else "pass-1 s estimate")},
    ]
    coefficients_path = write_coefficients_csv(
        coefficients, join(data_root, configuration["coefficients_csv"]))

    # the analytic tongue slopes (the wedge overlays of the Arnold figures; also used in the
    # args.fits_only report and the analytic Arnold figure)
    slopes = {"1:1": f1_1 * np.sqrt(1.0 + beta**2) / (4.0 * np.pi * r_star),
              "2:1": f1_2 * np.sqrt(1.0 + beta**2) / (8.0 * np.pi * r_star),
              "1:2": f2_1 * np.sqrt(1.0 + beta**2) / (2.0 * np.pi)}

    # the identification data: which URANS cases enter the identification and which validate.
    # The case sets and the early CFD cases are persisted to the model-derived products so the
    # identification-map renderer reads them without re-running the fits.
    locking_cfd_early = load_locking_table(data_root)
    locked_by_amp = {}
    for (a_key, f_key), row in locking_cfd_early.items():
        locked_by_amp.setdefault(a_key, []).append((float(f_key), row["locked"],
                                                    row["branch"]))
    extremes11 = set()
    for a_key, cases_k in locked_by_amp.items():
        one_one = sorted(f_k for f_k, l_k, b_k in cases_k if l_k and b_k == "1:1")
        if one_one:
            # UPPER extreme only (the approved map convention; the lower edge merges with the
            # 2:1 tongue and is not a clean tongue-boundary case)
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
    # the relaxation-calibration ring exists only for the resonant-balance route (the growth
    # route identifies s from the unforced start-up, no calibration case)
    calib_s = (set() if args.configuration == S_FROM_UNFORCED
               else {(float(AMPLITUDES[1]), F_P_RES)})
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

    # persist the identification data (the case sets, the match reports and the early CFD
    # cases) to the model-derived products: the identification-map renderer reads them
    # without re-running the fits
    identification_data = {
        "configuration": args.configuration,
        "ident_sets": {key: sorted(value) for key, value in ident_sets.items()},
        "cfd_f_p_cases_early": [values.tolist() for values in cfd_f_p_cases_early],
        "cfd_sync_cases_early": [values.tolist() for values in cfd_sync_cases_early],
        "match_12": match12,
        "match_21": match21,
        "slopes_Hz_per_deg": slopes,
    }
    with open(join(identification_dir, "identification_data.json"), "w") as f_out:
        dump(clean_json_value(identification_data), f_out, indent=2)
    logger.info("identification data persisted to %s",
                join(identification_dir, "identification_data.json"))

    # the driven single-case trajectories of the catalogue comparison cases: the master
    # intermediate for the reconstruction and the single-case FFT comparisons (the renderers
    # slice their display windows from the extended 1 MHz series; single cases, no sweep)
    integration_dir = join(products_dir, "integration")
    makedirs(integration_dir, exist_ok=True)
    t_eval = np.arange(0.0, (TSTAR_END + tau_settle) * CHORD / U_INF, DT)
    for f_p_case in (CASE_F_P, CASE_F_P_HIGH):
        cl_case = solve_case(f_p_case, t_eval, lam, omega, beta, f1_1, f1_2, f0_1, f2_1,
                             f0_0, relax, CASE_AMPLITUDE_DEG)
        trajectory_path = join(integration_dir,
                               f"driven_trajectory_A{CASE_AMPLITUDE_DEG:.3f}_f{f_p_case:g}.npz")
        np.savez(trajectory_path, cl=cl_case.astype(np.float32),
                 amplitude=CASE_AMPLITUDE_DEG, f_p=f_p_case, tau_settle=tau_settle, dt=DT,
                 lam=lam, omega=omega, beta=beta, f1_1=f1_1, f1_2=f1_2, f0_1=f0_1,
                 f2_1=f2_1, f0_0=f0_0, relax=relax)
        logger.info("driven trajectory A%.3f f_p = %g Hz persisted to %s",
                    CASE_AMPLITUDE_DEG, f_p_case, trajectory_path)

    if args.fits_only:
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
        report_path = write_identification_json(identification_report, products_dir)
        runtime = time.perf_counter() - t0
        logger.info("args.fits_only smoke test done in %.1f s -> %s, %s", runtime,
                    coefficients_path, report_path)
        return

    # the catalogue's output directories (the fits-only run writes nothing into the plots tree)
    for directory in (ext_plots_dir, join(ext_plots_dir, "zero_padding"),
                      join(ext_plots_dir, "zero_padding", "slidev"),
                      join(ext_plots_dir, "no_zero_padding"),
                      join(ext_plots_dir, "no_zero_padding", "slidev"),
                      join(ext_plots_dir, "zero_padding", "extrapolation"),
                      join(ext_plots_dir, "no_zero_padding", "extrapolation")):
        makedirs(directory, exist_ok=True)

    # fixed reference energy for the model spectra (as in the single-harmonic analysis)
    e_ref_density = float(np.mean(cl_unpitched**2))

    # pitching frequency grid (the evaluation grid was built for the trajectories above)
    f_p_values = np.arange(F_P_SWEEP_START, F_P_SWEEP_END + 0.0625, 0.125)
    tau = t_eval * U_INF / CHORD
    idx_window = tau > TSTAR_START + tau_settle
    idx_cfd_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_CFD_END + tau_settle)

    # CFD data of all amplitudes for the comparisons and the response surface
    amplitudes_cfd = pt.load(join(data_root, CFD_CACHE_NAME), weights_only=False)

    # sweep all pitching amplitudes (the coefficients are per unit degree, hence the sweep is a
    # pure prediction of the model at every amplitude)
    delta_cl_model = []
    arnold_f_p_model, arnold_sync_model, arnold_sync_model_cfd_length = [], [], []
    model_omega_cfd_length, model_r_line_cfd_length = [], []
    cls_by_amplitude = []
    t_phase = time.perf_counter()
    for a_str in amplitudes_sweep:
        amplitude = float(a_str)
        (f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
         f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd) = sweep_amplitude(
            amplitude, f_p_values, t_eval, idx_window, idx_cfd_window, lam, omega, beta,
            f1_1, f1_2, f0_1, f2_1, f0_0, relax, e_ref_density, tau_settle,
            data_root, args.configuration, variants)
        logger.info("  A%.3f: locked (Herrmann criterion) %d/%d on the extended window, "
                    "%d/%d on the CFD-length window", amplitude,
                    int(np.array([c["locked"] for c in cls_ext], dtype=bool).sum()),
                    len(f_p_values),
                    int(np.array([c["locked"] for c in cls_cfd], dtype=bool).sum()),
                    len(f_p_values))
        delta_cl_model.append(delta_cl)
        arnold_f_p_model.append(np.array(f_p_values, dtype=float))
        arnold_sync_model.append(np.array([c["locked"] for c in cls_ext], dtype=bool))
        arnold_sync_model_cfd_length.append(np.array([c["locked"] for c in cls_cfd], dtype=bool))
        model_omega_cfd_length.append(np.array([c["omega_osc"] / F_B for c in cls_cfd],
                                               dtype=float))
        model_r_line_cfd_length.append(np.array([c["r_line"] for c in cls_cfd], dtype=float))
        cls_by_amplitude.append(cls_cfd)
    delta_cl_model = np.stack(delta_cl_model)
    timing["sweep"] = time.perf_counter() - t_phase
    t_phase = time.perf_counter()

    # CFD locking flags and mean responses from the deployed classification table
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    cfd_f_p_cases, cfd_sync_cases, cfd_omega_cases, cfd_r_line_cases = [], [], [], []
    for a_str in AMPLITUDES:
        cfd = amplitudes_cfd[a_str]
        f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
        rows = [locking_cfd_early[(a_str, float(f_p))] for f_p in f_p_cfd]
        cfd_f_p_cases.append(f_p_cfd)
        cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
        cfd_omega_cases.append(np.array([row["omega_osc"] / F_B for row in rows], dtype=float))
        cfd_r_line_cases.append(np.array([row["r_line"] for row in rows], dtype=float))
        logger.info("  CFD A%s: locked %d/%d (deployed Herrmann classification)", a_str,
                    int(cfd_sync_cases[-1].sum()), len(f_p_cfd))

    # CFD response surface (peak-to-peak of every case) and the model response surface
    delta_cl_cfd = np.stack([np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).max(axis=1)
                             - np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).min(axis=1)
                             for key in AMPLITUDES])

    if restricted_sweep:
        runtime = time.perf_counter() - t0
        logger.info("restricted-amplitude sweep done in %.1f s -> per-amplitude caches only; "
                    "the aggregate tables, the intermediates and the identification report "
                    "are not written (run without --amplitudes for the full catalogue "
                    "products)", runtime)
        return

    # persist the sweep intermediates the comparison renderers consume: the model response
    # curves per amplitude (the classified model cases at the CFD-length windows) and the
    # peak-to-peak amplitudes
    amplitudes_sweep_deg = [float(a) for a in AMPLITUDES_SWEEP]
    np.savez(join(products_dir, "sweep_response_intermediates.npz"),
             f_p_values=f_p_values, amplitudes_deg=np.array(amplitudes_sweep_deg),
             model_omega_cfd_length=np.stack(model_omega_cfd_length),
             model_r_line_cfd_length=np.stack(model_r_line_cfd_length),
             arnold_sync_model=np.stack(arnold_sync_model),
             arnold_sync_model_cfd_length=np.stack(arnold_sync_model_cfd_length),
             delta_cl_model=delta_cl_model, delta_cl_cfd=delta_cl_cfd,
             amplitudes_deg_cfd=np.array(amplitudes_deg))
    logger.info("sweep intermediates persisted to %s",
                join(products_dir, "sweep_response_intermediates.npz"))

    # tables and identification report (the coefficients CSV was written after the fits; the
    # catalogue readme is written by the separate write_extended_readme.py)
    locking_path = write_locking_csv(f_p_values, cls_by_amplitude, amplitudes_deg, products_dir)
    widths_path = write_tongue_widths_csv(widths11, products_dir)
    match12_path = write_match_csv("12", match12, products_dir)
    match21_path = write_match_csv("21", match21, products_dir)
    nonres_path = write_nonresonant_csv(nonres, nonres_per_case, products_dir)
    counts = [{"amplitude": amplitude, "model_ext": int(arnold_sync_model[j].sum()),
               "model_cfd": int(arnold_sync_model_cfd_length[j].sum()),
               "cfd": int(cfd_sync_cases[j].sum())} for j, amplitude in enumerate(amplitudes_deg)]
    runtime = time.perf_counter() - t0
    timing["plots"] = runtime - timing["sweep"] - sum(v for k, v in timing.items() if k != "sweep")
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
    report_path = write_identification_json(identification_report, products_dir)
    logger.info("tables: %s, %s, %s, %s, %s, %s, %s", locking_path, coefficients_path,
                widths_path, match12_path, match21_path, nonres_path, report_path)
    logger.info("Done in %.1f s -> %s (the catalogue readme: write_extended_readme.py)",
                runtime, products_dir)


if __name__ == "__main__":
    main()
