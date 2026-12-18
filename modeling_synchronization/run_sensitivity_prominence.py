"""
Sensitivity of the spectral-peak locking classification (and the resulting
F11/F12/F21 identification) to the peak height / prominence thresholds.

The deployed criterion (utils.classify_locking / modeling_synchronization/criterion_spectral.py)
keeps a band peak only if its height >= peak_frac*max and its prominence >=
prom_frac*max (band B=[0.5,1.8]*f_b, max = band maximum). Deployed: 5 % / 2 %.
This script reclassifies the 135 cached URANS cases for a grid of thresholds,
reports which verdicts flip, and (for settings that change the identification-
relevant tongues) recomputes F11/F12/F21.

Does NOT replace the deployed classification.
"""
import json
import logging
import sys

from argparse import ArgumentParser, Namespace
from csv import DictReader, DictWriter
from os import environ, makedirs
from os.path import abspath, dirname, join

import numpy as np

ROOT = abspath(join(dirname(abspath(__file__)), ".."))
MODEL_DIR = dirname(abspath(__file__))
POST_DIR = join(ROOT, "post_processing")
for path in (MODEL_DIR, POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from scipy.signal import decimate, detrend
import torch as pt

from utils import classify_locking
from stuart_landau_identification import fit_f1_1, fit_f1_2, fit_f2_1, fit_relax
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              resolve_root)
from constants import (CFD_CACHE_NAME, F_B, F_P_RES, SETTLE_RELAXATION_TIMES, U_INF,
                       CHORD, URANS_AMPLITUDES as AMPLITUDES)

logger = logging.getLogger(__name__)

# the configuration whose identification report supplies the fitted parameters
CONFIGURATION = "s_from_resonant_balance"
# the sensitivity study belongs to the locking classification
OUTPUT_SUBDIR = join("urans_locking_classification", "prominence_sensitivity")


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Peak-height and prominence sensitivity of the "
                                        "spectral-peak locking classification.")
    parser.add_argument("--output-root", default=None,
                        help="plots root for the locking-classification sensitivity study "
                             "(default: the deployed run/plots; environment fallback "
                             "PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs and model-derived products "
                             "(default: the deployed run/data; environment fallback "
                             "PITCHING_DATA_ROOT)")
    return parser.parse_args()

DECIMATION = 200
BAND = (0.5, 1.8)
ZERO_PADDING = 4
FAM_TOL = 2.0
DRIFT_LIMIT = 0.5


def load_deployed(spectral_csv: str):
    dep = {}
    with open(spectral_csv) as f:
        for row in DictReader(f):
            dep[(f"{float(row['amp_deg']):g}", float(row["f_p_Hz"]))] = row
    return dep


def classify_all(data, peak_frac, prom_frac):
    out = {}
    for a_str in AMPLITUDES:
        d = data[a_str]
        for i, f_p in enumerate(d["f_p"].tolist()):
            cl = np.asarray(d["cl_inter"][i], dtype=float)
            cl = detrend(decimate(detrend(cl), DECIMATION, ftype="fir", zero_phase=True))
            fs = 1e6 / DECIMATION
            t_window = len(cl) / fs
            r = classify_locking(cl, fs, t_window, float(f_p), F_B,
                                 band=BAND, zero_padding=ZERO_PADDING,
                                 peak_frac=peak_frac, prom_frac=prom_frac,
                                 fam_tol_cycles=FAM_TOL, drift_limit=DRIFT_LIMIT)
            out[(a_str, float(f_p))] = r
    return out


def diff_rows(deployed, current, peak_frac, prom_frac):
    rows = []
    for key, r in current.items():
        a_str, f_p = key
        dep = deployed[key]
        changed = (r["branch"] != dep["branch"]) or (str(r["locked"]) != dep["locked"])
        rows.append({
            "amp_deg": a_str, "f_p_Hz": f_p,
            "peak_frac": peak_frac, "prom_frac": prom_frac,
            "branch": r["branch"], "locked": r["locked"],
            "omega_osc_Hz": r["omega_osc"], "r_line": r["r_line"],
            "drift_cycles": r["drift_cycles"], "near_degenerate": r["near_degenerate"],
            "dep_branch": dep["branch"], "dep_locked": dep["locked"],
            "changed": changed,
        })
    return rows


def summarize(rows, peak_frac, prom_frac):
    changed = [r for r in rows if r["changed"]]
    by_branch = {}
    for r in rows:
        if r["locked"]:
            by_branch[r["branch"]] = by_branch.get(r["branch"], 0) + 1
    # changes by kind
    gained = [r for r in changed if r["locked"] and r["dep_locked"] == "False"]
    lost = [r for r in changed if (not r["locked"]) and r["dep_locked"] == "True"]
    relabeled = [r for r in changed if r not in gained and r not in lost]
    return {
        "peak_frac": peak_frac, "prom_frac": prom_frac,
        "n_locked": sum(1 for r in rows if r["locked"]),
        "n_by_branch": by_branch,
        "n_changed": len(changed),
        "n_gained_lock": len(gained),
        "n_lost_lock": len(lost),
        "n_relabeled": len(relabeled),
        "changed_cases": [
            {"amp_deg": r["amp_deg"], "f_p_Hz": r["f_p_Hz"],
             "dep": f"{r['dep_branch']}/locked={r['dep_locked']}",
             "now": f"{r['branch']}/locked={r['locked']}",
             "omega_osc_Hz": r["omega_osc_Hz"]}
            for r in changed
        ],
    }


def locking_for_fit(rows):
    locking = {}
    for r in rows:
        key = (f"{float(r['amp_deg']):g}", float(r["f_p_Hz"]))
        locking[key] = {"branch": r["branch"], "locked": bool(r["locked"]),
                        "omega_osc": float(r["omega_osc_Hz"]),
                        "r_line": float(r["r_line"]) if np.isfinite(float(r["r_line"])) else float("nan"),
                        "drift_cycles": float(r["drift_cycles"]) if r["drift_cycles"] not in (None, "nan") and np.isfinite(float(r["drift_cycles"])) else float("nan"),
                        "near_degenerate": bool(r["near_degenerate"])}
    return locking


def run_id(name, rows, lam, omega, beta, cfd_pt):
    locking = locking_for_fit(rows)
    f0_0 = 0.0
    f1_1, widths11 = fit_f1_1(locking, lam, beta)
    relax0, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, cfd_pt=cfd_pt)
    tau_settle = int(np.ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax0 * lam) * U_INF / CHORD))
    relax, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, tau_settle, cfd_pt=cfd_pt)
    f1_2, match12 = fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, relax, tau_settle)
    f2_1, match21 = fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, relax, tau_settle)
    return {
        "name": name, "F1_1": f1_1, "F1_2": f1_2, "F2_1": f2_1,
        "relax": relax, "tau_settle": tau_settle,
        "match12": {"lower": match12["lower"], "upper": match12["upper"], "losses": match12["losses"]},
        "match21": {"lower": match21["lower"], "upper": match21["upper"], "losses": match21["losses"]},
        "n_locked_cfd": sum(1 for r in locking.values() if r["locked"]),
    }


def main():
    args = parse_args()
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, data_redirected = resolve_root(args.data_root, "PITCHING_DATA_ROOT",
                                              DEFAULT_DATA_ROOT)
    check_output_guard(output_root, output_redirected)
    check_output_guard(data_root, data_redirected)
    out_dir = join(output_root, OUTPUT_SUBDIR)
    cfd_pt = join(data_root, CFD_CACHE_NAME)
    report_json = join(data_root, "model_derived", "stuart_landau_extended", CONFIGURATION,
                       "identification_report.json")
    spectral_csv = join(data_root, "model_derived", "locking_table", "spectral.csv")

    data = pt.load(cfd_pt, weights_only=False)
    deployed = load_deployed(spectral_csv)
    dep_report = json.load(open(report_json))
    lam, omega, beta = dep_report["unforced"]["lam"], dep_report["unforced"]["omega"], dep_report["unforced"]["beta"]
    symbols = {row["symbol"]: float(row["value"]) for row in dep_report["coefficients"]}

    # grid: prominence sweep at deployed peak_frac, plus a few joint settings
    settings = [
        (0.05, 0.005),
        (0.05, 0.01),
        (0.05, 0.02),   # deployed
        (0.05, 0.05),
        (0.05, 0.10),
        (0.05, 0.20),
        (0.02, 0.02),
        (0.10, 0.02),
        (0.10, 0.10),
    ]
    # unique, keep order
    seen = set()
    grid = []
    for s in settings:
        if s not in seen:
            seen.add(s)
            grid.append(s)

    makedirs(out_dir, exist_ok=True)
    summaries = []
    for peak_frac, prom_frac in grid:
        tag = f"peak{peak_frac:g}_prom{prom_frac:g}"
        logger.info("=== %s ===", tag)
        current = classify_all(data, peak_frac, prom_frac)
        rows = diff_rows(deployed, current, peak_frac, prom_frac)
        summ = summarize(rows, peak_frac, prom_frac)
        summaries.append(summ)
        logger.info("  locked=%d  changed=%d (gained %d, lost %d, relabeled %d)",
                    summ["n_locked"], summ["n_changed"], summ["n_gained_lock"],
                    summ["n_lost_lock"], summ["n_relabeled"])
        for c in summ["changed_cases"]:
            logger.info("    A=%s f_p=%g Hz: %s -> %s (omega_osc=%.3f)", c["amp_deg"],
                        c["f_p_Hz"], c["dep"], c["now"], c["omega_osc_Hz"])

        # write the per-setting case table
        full_path = join(out_dir, f"cases_{tag}.csv")
        with open(full_path, "w", newline="") as f:
            w = DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        # recompute identification when identification-relevant cases change
        # (any change at all can move F11 width / F12 / F21 interval; cheap enough to run when changed)
        if summ["n_changed"] > 0 and (peak_frac, prom_frac) != (0.05, 0.02):
            ident = run_id(tag, rows, lam, omega, beta, cfd_pt)
            summ["identification"] = ident
            logger.info("  -> F11=%.4g F12=%.4g F21=%.4g s=%.4g", ident["F1_1"],
                        ident["F1_2"], ident["F2_1"], ident["relax"])
        elif (peak_frac, prom_frac) == (0.05, 0.02):
            summ["identification"] = "deployed (reference)"

    out = {
        "note": "Sensitivity of spectral-peak locking classification to peak height/prominence thresholds. Deployed = peak_frac 0.05, prom_frac 0.02. Band [0.5,1.8]*f_b, zero_padding 4, fam_tol 2/T, drift_limit 0.5 cycles. Identification recomputed only for settings with changed verdicts (model-side criterion unchanged).",
        "deployed": {"peak_frac": 0.05, "prom_frac": 0.02, "n_locked": 64,
                     "F1_1": symbols["F1_1"],
                     "F1_2": symbols["F1_2"],
                     "F2_1": symbols["F2_1"]},
        "settings": summaries,
    }
    with open(join(out_dir, "prominence_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)

    # compact summary csv
    cols = ["peak_frac", "prom_frac", "n_locked", "n_changed", "n_gained_lock",
            "n_lost_lock", "n_relabeled", "F1_1", "F1_2", "F2_1"]
    with open(join(out_dir, "prominence_sensitivity_summary.csv"), "w", newline="") as f:
        w = DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summaries:
            ident = s.get("identification")
            row = {k: s.get(k) for k in cols}
            if isinstance(ident, dict):
                row.update({k: ident[k] for k in ("F1_1", "F1_2", "F2_1")})
            elif ident == "deployed (reference)":
                row.update({"F1_1": out["deployed"]["F1_1"], "F1_2": out["deployed"]["F1_2"], "F2_1": out["deployed"]["F2_1"]})
            w.writerow(row)

    logger.info("written %s", out_dir)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
