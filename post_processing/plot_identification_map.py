"""The identification map of the extended Stuart-Landau analysis: the URANS lock map with
the cases of every identification step circled, solid where the case determines the
coefficient and dashed where it only enters the classification loss (legend entry
"L computation only"). The map is rendered with ``by_step=True``; the plain
``identification_map`` is discontinued (owner decision 2026-12-16).

The figure is written as ``identificationMapByStep.{png,pdf}`` (the ``_v2`` suffix is
dropped, owner decision 2026-12-16) into the catalogue home
``<output-root>/urans_locking_classification/``, with the slidev variant (transparent PNG,
dark theme) in ``urans_locking_classification/slidev/``. The report copy is curated by the
owner and is no longer written.

The case sets follow the pipeline's construction (the classification matches re-run per
configuration, replacing the former ``update_fitting_plot.py`` and its source-text
``exec``): the classification matches are re-run with the configuration's
coefficients, the 1:1 width extremes are the upper tongue-boundary cases only, and the
growth route identifies ``s`` from the unforced start-up (no relaxation-calibration ring,
so the legend loses one column). The configuration selects the coefficient source: the
default growth route reads the fitted coefficients from the identified-coefficients CSV
that the model fitting generates; the resonant-balance route reads the deployed
``resonant_balance/identification_report.json`` (kept untouched with its fallback for old
JSONs without a ``"method"`` key). The match re-runs are hidden model calls that the model
pass replaces with the persisted match reports.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree.
"""
import json
import logging
import sys

import numpy as np

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import analyze_synchronization_stuart_landau_extended as ext
from analyze_synchronization_stuart_landau import AMPLITUDES, F_P_CALIB, load_locking_table

from constants import EXTENDED_COEFF_CSV_SUBPATH
from script_interface import (DEPLOYED_PLOTS_ROOT, check_output_guard, load_coefficients,
                              resolve_root)

from script_interface import DEPLOYED_PLOTS_ROOT, check_output_guard, resolve_root

logger = logging.getLogger(__name__)

# the rendered configuration, the catalogue home and the per-configuration identification
# setup (the coefficients are either the adopted constants or the deployed identification
# report; the matches are re-run with them)
CONFIG = "s_from_unforced"
OUTPUT_SUBDIR = "urans_locking_classification"
STEM = "identificationMapByStep"
NONRES_FP = 24.0  # representative off-resonant frequency of the F00 diagnostic

CONFIGS = {
    "s_from_unforced": {
        "coefficients": None,   # read from the fitted-parameters CSV of the model fitting
        "coeff_csv": Path(DEPLOYED_PLOTS_ROOT) / EXTENDED_COEFF_CSV_SUBPATH,
        "calib_s": set(),   # the growth route: s comes from the unforced start-up, no red ring
        "ncols": 4,         # the legend loses the red-ring entry: one column fewer
        "report_json": None,
    },
    "s_from_resonant_balance": {
        "coefficients": None,   # from the deployed resonant_balance identification report
        "calib_s": {(0.35, 14.0)},
        "ncols": 5,             # the relaxation-calibration ring is present
        "report_json": Path(DEPLOYED_PLOTS_ROOT) / "synchronization_analysis_4_stuart_landau_extended"
                       / "resonant_balance" / "identification_report.json",
    },
}


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the identification map by step.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the figure (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def resolve_coefficients(config: dict) -> dict:
    """
    Resolve the configuration's coefficients: the growth route reads them from the
    fitted-parameters CSV that the model fitting generates, the resonant-balance route from
    the deployed identification report (the machine-readable source of truth).

    :param config: the configuration entry of :data:`CONFIGS`
    :type config: dict
    :return: the coefficients with the keys lam, omega, beta, f1_1, f0_0, s and tau_settle
    :rtype: dict
    """
    if config.get("coeff_csv") is not None:
        coef = load_coefficients(str(config["coeff_csv"]))
        return {"lam": coef["lambda"], "omega": coef["omega"], "beta": coef["beta"],
                "f1_1": coef["F1_1"], "f0_0": coef["F0_0"], "s": coef["s"],
                "tau_settle": int(coef["tau_settle"])}
    report = json.loads(config["report_json"].read_text())
    symbols = {row["symbol"]: float(row["value"]) for row in report["coefficients"]}
    return {"lam": report["unforced"]["lam"], "omega": report["unforced"]["omega"],
            "beta": report["unforced"]["beta"], "f1_1": symbols["F1_1"],
            "f0_0": symbols["F0_0"], "s": symbols["s"],
            "tau_settle": int(report["tau_settle"])}


def identification_sets(locking: dict, match12: dict, match21: dict, config: dict) -> dict:
    """
    Assemble the case sets of the identification map (the pipeline's construction).

    :param locking: deployed CFD classification (``load_locking_table``) keyed by (amplitude
                    string, pitching frequency)
    :type locking: dict
    :param match12: the re-run 2:1 classification-match report
    :type match12: dict
    :param match21: the re-run 1:2 classification-match report
    :type match21: dict
    :param config: the configuration entry (carries the relaxation-calibration rings)
    :type config: dict
    :return: the case sets consumed by ``plot_arnold_identification_map``
    :rtype: dict
    """
    amplitudes = [float(a) for a in AMPLITUDES]
    locked_by_amp = {}
    for (a_key, f_key), row in locking.items():
        locked_by_amp.setdefault(a_key, []).append((float(f_key), row["locked"], row["branch"]))
    extremes11 = set()
    for a_key, cases_k in locked_by_amp.items():
        one_one = sorted(f_k for f_k, l_k, b_k in cases_k if l_k and b_k == "1:1")
        if one_one:
            extremes11.add((float(a_key), one_one[-1]))          # UPPER only (corrected)
    match12_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match12["details"]}
    if match21.get("method") == "geometric_midpoint":
        # consistent 1:2 interval: only the bound-setting cases determine F2_1, no loss-only scan
        match21_set = {(float(a), float(f)) for key in ("lower", "upper")
                       for a, f in match21["binding_cases"][key]}
    else:
        match21_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                       if not d["excluded"]}
    nonres_set = {(a, NONRES_FP) for a in amplitudes}
    calib_f01 = {(amplitudes[1], F_P_CALIB)}
    calib_s = config["calib_s"]
    inert12 = {(float(a), float(f)) for a, f in match12.get("inert", [])}
    inert21 = ({(float(a), float(f)) for a, f in match21.get("inert", [])}
               if match21.get("method") != "geometric_midpoint" else set())
    degenerate_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                      if d["excluded"]}
    ringed = extremes11 | match12_set | match21_set | nonres_set | calib_s | calib_f01
    decisive = extremes11 | (match12_set - inert12) | (match21_set - inert21)
    return {
        "extremes11": extremes11,
        "match12": match12_set,
        "match21": match21_set - degenerate_set,
        "nonres": nonres_set,
        "calib_s": calib_s,
        "calib_f01": calib_f01,
        "degenerate": degenerate_set,
        "loss_only_12": inert12,
        "loss_only_21": inert21,
        "inert": ringed - decisive,
        "validation": {(a, f) for a in amplitudes for f in np.arange(3, 30, 1.0)},
    }


def render(config_name: str, out_dir: str, slidev_dir: str) -> None:
    """
    Render the identification map (paper PNG+PDF and the slidev PNG): the classification
    matches are re-run with the configuration's coefficients and the case sets follow the
    pipeline's construction.

    :param config_name: the configuration name (:data:`CONFIGS`)
    :type config_name: str
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :param slidev_dir: the slidev output directory (transparent PNG, dark theme)
    :type slidev_dir: str
    :return: None
    :rtype: None
    """
    config = CONFIGS[config_name]
    coef = resolve_coefficients(config)
    locking = load_locking_table()
    f1_2, match12 = ext.fit_f1_2(locking, coef["lam"], coef["omega"], coef["beta"],
                                 coef["f1_1"], coef["f0_0"], coef["s"], coef["tau_settle"])
    f2_1, match21 = ext.fit_f2_1(locking, coef["lam"], coef["omega"], coef["beta"],
                                 coef["f1_1"], f1_2, coef["f0_0"], coef["s"],
                                 coef["tau_settle"])
    logger.info("the match minima of %s: F1_2 = %.4g, F2_1 = %.4g", config_name, f1_2, f2_1)
    sets = identification_sets(locking, match12, match21, config)

    # the base layer from the locking table (the pipeline's construction)
    cfd_f_p_cases = [np.array(sorted(f_k for (a_k, f_k) in locking if a_k == a_str), dtype=float)
                     for a_str in AMPLITUDES]
    cfd_sync_cases = [np.array([locking[(a_str, float(f_k))]["locked"] for f_k in f_list],
                               dtype=bool)
                      for a_str, f_list in zip(AMPLITUDES, cfd_f_p_cases)]
    amplitudes_deg = [float(a) for a in AMPLITUDES]

    with TemporaryDirectory() as tmp:
        png = Path(tmp) / f"{STEM}.png"
        plot_arnold = ext.plot_arnold_identification_map
        plot_arnold(sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg, str(png),
                    slidev=False, by_step=True, ncols=config["ncols"])
        copy(png.with_suffix(".pdf"), join(out_dir, f"{STEM}.pdf"))
        copy(png, join(out_dir, f"{STEM}.png"))
        png_slidev = Path(tmp) / f"{STEM}_slidev.png"
        plot_arnold(sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg, str(png_slidev),
                    slidev=True, by_step=True, ncols=config["ncols"])
        copy(png_slidev, join(slidev_dir, f"{STEM}.png"))


def main() -> None:
    """
    Resolve the roots, render the identification map and export it, or log the plan in
    the dry run.

    :return: None
    :rtype: None
    """
    args = parse_args()
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, _ = resolve_root(args.data_root, "PITCHING_DATA_ROOT", DEPLOYED_PLOTS_ROOT)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(output_root, output_redirected)
    logger.info("output root: %s", output_root)
    logger.info("data root:   %s", data_root)

    out_dir = join(output_root, OUTPUT_SUBDIR)
    slidev_dir = join(out_dir, "slidev")
    report_json = CONFIGS[CONFIG]["report_json"]
    coeff_csv = CONFIGS[CONFIG].get("coeff_csv")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if report_json is not None and not exists(report_json):
            logger.error("the identification report %s does not exist", report_json)
            raise SystemExit(1)
        if coeff_csv is not None and not exists(coeff_csv):
            logger.error("the fitted-parameters CSV %s does not exist", coeff_csv)
            raise SystemExit(1)
        logger.info("would re-run the classification matches of the %s configuration",
                    CONFIG)
        logger.info("would write %s", join(out_dir, f"{STEM}.pdf"))
        logger.info("would write %s", join(out_dir, f"{STEM}.png"))
        logger.info("would write %s", join(slidev_dir, f"{STEM}.png"))
        return

    makedirs(slidev_dir, exist_ok=True)
    render(CONFIG, out_dir, slidev_dir)
    logger.info("saved %s.pdf/png to %s and the slidev variant to %s", STEM, out_dir,
                slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
