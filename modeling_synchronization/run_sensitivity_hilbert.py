"""
Sensitivity check: recompute F11/F12/F21 identification using the Hilbert/phase-averaging
CFD locking table instead of the deployed spectral-peak CFD locking table.

Only the classification/constraint steps are rerun. The unforced model parameters and the
nonresonant diagnostic are reused from the identified coefficients (they do not depend on the
CFD locking classification). Relaxation is recomputed consistently because it depends on F11.

This does NOT replace the deployed identification.
"""
import json
import logging
import sys

from argparse import ArgumentParser, Namespace
from csv import DictReader
from os import environ, makedirs
from os.path import abspath, dirname, join

import numpy as np

ROOT = abspath(join(dirname(abspath(__file__)), ".."))
MODEL_DIR = dirname(abspath(__file__))
POST_DIR = join(ROOT, "post_processing")
for path in (MODEL_DIR, POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from stuart_landau_identification import fit_f1_1, fit_f1_2, fit_f2_1, fit_relax
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              resolve_root)
from constants import CFD_CACHE_NAME, F_P_RES, SETTLE_RELAXATION_TIMES, U_INF, CHORD

logger = logging.getLogger(__name__)

# the identified-coefficient home and the catalogue directory of the sensitivity study
CONFIGURATION = "s_from_resonant_balance"
CATALOGUE_SUBDIR = join("synchronization_analysis_4_stuart_landau_extended", CONFIGURATION,
                        "hilbert_criterion_sensitivity")


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Hilbert CFD-table sensitivity of the identification.")
    parser.add_argument("--output-root", default=None,
                        help="plots root for the catalogue (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs and model-derived products "
                             "(default: the deployed run/data; environment fallback "
                             "PITCHING_DATA_ROOT)")
    return parser.parse_args()


def load_table(path):
    """Load one criterion table into the locking dictionaries the fits consume."""
    locking = {}
    with open(path) as f_in:
        for row in DictReader(f_in):
            key = (f"{float(row['amp_deg']):g}", float(row["f_p_Hz"]))
            locking[key] = {"branch": row["branch"], "locked": row["locked"] == "True",
                            "omega_osc": float(row["omega_osc_Hz"]),
                            "r_line": float(row["r_line"]),
                            "drift_cycles": float(row["drift_cycles"]) if row["drift_cycles"] != "nan" else float("nan"),
                            "near_degenerate": row["near_degenerate"] == "True"}
    return locking


def run_one(name, locking, lam, omega, beta, cfd_pt):
    """Re-run the identification against one CFD locking table (relaxation included)."""
    logger.info("=== %s ===", name)
    f0_0 = 0.0
    f1_1, widths11 = fit_f1_1(locking, lam, beta)
    logger.info("F1_1: %.6e", f1_1)

    relax0, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, cfd_pt=cfd_pt)
    tau_settle = int(np.ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax0 * lam) * U_INF / CHORD))
    logger.info("settling discard: %d tau", tau_settle)
    relax, relax_report = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, tau_settle,
                                    cfd_pt=cfd_pt)
    logger.info("relax (s): %.6e", relax)

    f1_2, match12 = fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, relax, tau_settle)
    logger.info("F1_2: %.6e  interval [%.3f, %.3f]  losses %s", f1_2, match12["lower"],
                match12["upper"], match12["losses"])

    f2_1, match21 = fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, relax, tau_settle)
    logger.info("F2_1: %.6e  interval [%.3f, %.3f]  losses %s", f2_1, match21["lower"],
                match21["upper"], match21["losses"])

    return {
        "name": name,
        "F1_1": f1_1,
        "F1_2": f1_2,
        "F2_1": f2_1,
        "relax": relax,
        "tau_settle": tau_settle,
        "widths11": widths11,
        "match12": {"lower": match12["lower"], "upper": match12["upper"], "candidates": match12["candidates"], "losses": match12["losses"]},
        "match21": {"lower": match21["lower"], "upper": match21["upper"], "candidates": match21["candidates"], "losses": match21["losses"]},
        "n_locked_cfd": sum(1 for r in locking.values() if r["locked"]),
    }


def main() -> None:
    args = parse_args()
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, data_redirected = resolve_root(args.data_root, "PITCHING_DATA_ROOT",
                                              DEFAULT_DATA_ROOT)
    check_output_guard(output_root, output_redirected)
    check_output_guard(data_root, data_redirected)
    out_dir = join(output_root, CATALOGUE_SUBDIR)
    cfd_pt = join(data_root, CFD_CACHE_NAME)
    report_json = join(data_root, "model_derived", "stuart_landau_extended", CONFIGURATION,
                       "identification_report.json")
    locking_dir = join(data_root, "model_derived", "locking_table")
    spectral_csv = join(locking_dir, "spectral.csv")
    hilbert_csv = join(locking_dir, "hilbert.csv")

    deployed = json.load(open(report_json))
    lam = deployed["unforced"]["lam"]
    omega = deployed["unforced"]["omega"]
    beta = deployed["unforced"]["beta"]
    symbols = {row["symbol"]: float(row["value"]) for row in deployed["coefficients"]}

    spectral = load_table(spectral_csv)
    hilbert = load_table(hilbert_csv)

    res_spectral = run_one("spectral_peak (deployed table)", spectral, lam, omega, beta, cfd_pt)
    res_hilbert = run_one("hilbert_phase_averaging (alternative table)", hilbert, lam, omega,
                          beta, cfd_pt)

    out = {
        "note": "Sensitivity check only. Recomputes F11/F12/F21 (and relaxation) against an alternative CFD locking table. F0_1 and nonresonant diagnostic are not recomputed. Model-side classification uses the deployed spectral criterion.",
        "deployed_report_values": {
            "F1_1": symbols["F1_1"],
            "F1_2": symbols["F1_2"],
            "F2_1": symbols["F2_1"],
            "relax": symbols["s"],
            "tau_settle": int(symbols["tau_settle"]),
        },
        "spectral_recomputed": res_spectral,
        "hilbert": res_hilbert,
    }
    makedirs(out_dir, exist_ok=True)
    out_path = join(out_dir, "sensitivity_hilbert_cfd_table.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("written: %s", out_path)

    # compact markdown summary
    dep = out["deployed_report_values"]
    lines = []
    lines.append("# Hilbert CFD-table sensitivity (F11/F12/F21)")
    lines.append("")
    lines.append("Sensitivity check only. The deployed identification is unchanged.")
    lines.append("")
    lines.append("What changed: the CFD locking table used as identification target was replaced by the Hilbert/phase-averaging table (`model_derived/locking_table/hilbert.csv`).")
    lines.append("What was recomputed: F11 (1:1 widths), relaxation (depends on F11), F12 (2:1 constraint interval + fallback match), F21 (1:2 constraint interval, fallback match if the interval is inconsistent).")
    lines.append("What was not recomputed: unforced parameters, F0_0, F0_1 sideband calibration, nonresonant diagnostic, model-side classification (still spectral criterion).")
    lines.append("")
    lines.append("| quantity | deployed | spectral recomputed | Hilbert CFD table |")
    lines.append("|---|---:|---:|---:|")
    for k, label in [("F1_1", "F1_1 [1/(s deg)]"), ("F1_2", "F1_2 [1/(s deg)]"), ("F2_1", "F2_1 [1/(s deg)]"), ("relax", "s [1/s]"), ("tau_settle", "tau_settle [tau]")]:
        lines.append(f"| {label} | {dep[k]:.6g} | {res_spectral[k]:.6g} | {res_hilbert[k]:.6g} |")
    lines.append(f"| CFD locked cases | 64 | {res_spectral['n_locked_cfd']} | {res_hilbert['n_locked_cfd']} |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- The Hilbert criterion has no residual-peak test; it can mark mixed cases as locked when the mean frequency is near k*f_p. This is why some 2:1/1:1 boundary cases flip locked and why F12/F21/edges can move.")
    lines.append("- The three rejected low-amplitude 2:1 cases (A_p/alpha_0=0.05, f_p=7 Hz; 0.10,7 Hz; 0.10,8 Hz) remain not locked in the Hilbert CFD table.")
    lines.append("- See `../../../urans_locking_classification/readme.md` for the full criterion assessment.")
    with open(join(out_dir, "readme.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("written: %s", join(out_dir, "readme.md"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
