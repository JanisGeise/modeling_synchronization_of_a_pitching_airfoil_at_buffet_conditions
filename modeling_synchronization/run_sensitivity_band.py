r"""
Band sensitivity of the frequency-locking classification (and the resulting Arnold tongue
maps): the deployed oscillator search band $B = [0.5, 1.8]\,f_b$ against the extended band
$B = [0.2, 2.0]\,f_b$, which covers the full forcing/simulation range.

Both bands are applied to the same signals with the same criterion
(``utils.classify_locking``, deployed thresholds): the 135 cached URANS cases (the cache
analysis window $\tau \in [150, 678]$ CTU, decimated to 5 kHz) and the model sweep of all
eight amplitudes (the persisted decimated extended-window series of the identification,
reused from the
``model_derived/spectra_model/spectra_model_s_from_resonant_balance_A*_scaled_zero_padding.npz``
caches). The CFD baseline is the deployed locking table
(``model_derived/locking_table/spectral.csv``); the deployed-band reclassification is
checked against it. Does NOT replace the deployed classification.

Outputs: per-case CSVs for both data sources, the wide-band Arnold tongue maps (paper PNG +
PDF and slidev PNG) and the summary JSON.
"""
import csv
import json
import logging
import sys

from argparse import ArgumentParser, Namespace
from os import makedirs
from os.path import abspath, dirname, exists, join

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
from figure_style import plot_arnold_tongue, plot_arnold_tongue_comparison
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              resolve_root)
from constants import (CFD_CACHE_NAME, F_B, URANS_AMPLITUDES as AMPLITUDES,
                       AMPLITUDES_SWEEP)

logger = logging.getLogger(__name__)

# the catalogue directory of the sensitivity study within the extended analysis
CONFIGURATION = "s_from_resonant_balance"
CATALOGUE_SUBDIR = join("synchronization_analysis_4_stuart_landau_extended", CONFIGURATION,
                        "band_sensitivity_0p2_2p0")
BAND_WIDE = (0.2, 2.0)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Band sensitivity of the frequency-locking "
                                        "classification.")
    parser.add_argument("--output-root", default=None,
                        help="plots root for the catalogue (default: the deployed run/plots; "
                             "environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs and model-derived products "
                             "(default: the deployed run/data; environment fallback "
                             "PITCHING_DATA_ROOT)")
    return parser.parse_args()


def classify_both(x: np.ndarray, fs: float, t_window: float, f_p: float) -> tuple[dict, dict]:
    """Classify one signal with the deployed and the extended band (identical otherwise)."""
    r_def = classify_locking(x, fs, t_window, float(f_p), F_B)
    r_wide = classify_locking(x, fs, t_window, float(f_p), F_B, band=BAND_WIDE)
    return r_def, r_wide


def load_deployed(spectral_csv: str) -> dict:
    """
    Load the deployed CFD locking table keyed by (amplitude, pitching frequency).

    :param spectral_csv: path of ``model_derived/locking_table/spectral.csv``
    :type spectral_csv: str
    :return: deployed rows keyed by (amp_deg, f_p_Hz)
    :rtype: dict
    """
    deployed = {}
    with open(spectral_csv) as f_in:
        for row in csv.DictReader(f_in):
            key = (round(float(row["amp_deg"]), 3), round(float(row["f_p_Hz"]), 1))
            deployed[key] = row
    return deployed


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
    spectral_csv = join(data_root, "model_derived", "locking_table", "spectral.csv")
    if not exists(spectral_csv):
        logger.error("the deployed locking table %s does not exist", spectral_csv)
        raise SystemExit(1)
    deployed = load_deployed(spectral_csv)

    # --- the 135 URANS cases (the deployed preprocessing: linear detrend, FIR decimation to
    # 5 kHz, detrend; the cache series already spans the analysis window) ---
    catalogue = pt.load(cfd_pt, weights_only=False)
    cfd_rows = []
    cfd_f_p_cases, cfd_sync_def, cfd_sync_wide = [], [], []
    cfd_amps = [str(a) for a in AMPLITUDES]
    for a_str in cfd_amps:
        a = round(float(a_str), 3)
        data = catalogue[a_str]
        f_p_arr = np.asarray(data["f_p"], dtype=float)
        cl_arr = np.asarray(data["cl_inter"], dtype=float)
        f_ps, s_def, s_wide = [], [], []
        for i, f_p in enumerate(f_p_arr):
            cl = detrend(decimate(detrend(cl_arr[i], type="linear"), 200, ftype="fir",
                                  zero_phase=True))
            fs = 1e6 / 200
            t_window = len(cl) / fs
            r_def, r_wide = classify_both(cl, fs, t_window, f_p)
            key = (a, round(float(f_p), 1))
            dep = deployed.get(key)
            if dep is None:
                logger.error("the deployed locking table has no entry for A%.3f f_p=%.1f Hz",
                             a, float(f_p))
                raise SystemExit(1)
            dep_branch = dep["branch"]
            dep_locked = dep["locked"] == "True"
            if (r_def["branch"], bool(r_def["locked"])) != (dep_branch, dep_locked):
                logger.error("deployed-band reclassification differs from the deployed table "
                             "at A%.3f f_p=%.1f Hz: reclassified %s/%s, table %s/%s",
                             a, float(f_p), r_def["branch"], r_def["locked"], dep_branch,
                             dep["locked"])
                raise SystemExit(1)
            if bool(r_wide["locked"]) != dep_locked:
                logger.error("the extended band changes the locked verdict at A%.3f "
                             "f_p=%.1f Hz: default %s, wide %s", a, float(f_p), dep_locked,
                             r_wide["locked"])
                raise SystemExit(1)
            cfd_rows.append({"amp_deg": f"{a:.3f}", "f_p_Hz": f"{f_p:.1f}",
                             "branch_default": dep_branch, "locked_default": dep_locked,
                             "branch_wide": r_wide["branch"], "locked_wide": r_wide["locked"]})
            f_ps.append(float(f_p))
            s_def.append(dep_locked)
            s_wide.append(bool(r_wide["locked"]))
        cfd_f_p_cases.append(np.array(f_ps))
        cfd_sync_def.append(np.array(s_def))
        cfd_sync_wide.append(np.array(s_wide))
        logger.info("CFD A%.3f: locked %d/%d (deployed baseline), %d/%d (wide)", a,
                    sum(s_def), len(s_def), sum(s_wide), len(s_wide))

    # --- the model sweep of all eight amplitudes (persisted decimated series) ---
    model_rows = []
    model_f_p_cases, model_sync_def, model_sync_wide = [], [], []
    model_amps = [round(float(a), 3) for a in AMPLITUDES_SWEEP]
    for a in model_amps:
        cache = join(data_root, "model_derived", "spectra_model",
                     f"spectra_model_{CONFIGURATION}_A{a:.3f}_scaled_zero_padding.npz")
        if not exists(cache):
            logger.warning("missing model cache for A%.3f: %s - skipping the amplitude", a,
                           cache)
            continue
        d = np.load(cache)
        cl_dec = np.asarray(d["cl_decimated"], dtype=float)
        dt_dec = float(d["dt_decimated"])
        f_p_arr = np.asarray(d["f_p"], dtype=float)
        t_window = cl_dec.shape[1] * dt_dec
        fs = 1.0 / dt_dec
        f_ps, s_def, s_wide = [], [], []
        for i, f_p in enumerate(f_p_arr):
            x = detrend(cl_dec[i], type="linear")
            r_def, r_wide = classify_both(x, fs, t_window, f_p)
            model_rows.append({"amp_deg": f"{a:.3f}", "f_p_Hz": f"{f_p:.3f}",
                               "branch_default": r_def["branch"], "locked_default": r_def["locked"],
                               "branch_wide": r_wide["branch"], "locked_wide": r_wide["locked"]})
            f_ps.append(float(f_p))
            s_def.append(bool(r_def["locked"]))
            s_wide.append(bool(r_wide["locked"]))
        model_f_p_cases.append(np.array(f_ps))
        model_sync_def.append(np.array(s_def))
        model_sync_wide.append(np.array(s_wide))
        logger.info("model A%.3f: locked %d/%d (default), %d/%d (wide)", a, sum(s_def),
                    len(s_def), sum(s_wide), len(s_wide))

    # --- summary ---
    def summary(rows, tag):
        n = len(rows)
        ld = sum(1 for r in rows if r["locked_default"])
        lw = sum(1 for r in rows if r["locked_wide"])
        flips = sum(1 for r in rows if r["locked_default"] != r["locked_wide"])
        branch = sum(1 for r in rows if r["locked_default"] and r["locked_wide"]
                     and r["branch_default"] != r["branch_wide"])
        logger.info("%s: n=%d, locked default=%d, wide=%d, locked-flips=%d, branch-changes=%d",
                    tag, n, ld, lw, flips, branch)
        return {"n": n, "locked_default": ld, "locked_wide": lw, "locked_flips": flips,
                "branch_changes": branch}

    cfd_floats = {float(a) for a in AMPLITUDES}
    summ = {"cfd": summary(cfd_rows, "CFD"),
            "model_matched": summary([r for r in model_rows
                                      if float(r["amp_deg"]) in cfd_floats], "model matched"),
            "model_all": summary(model_rows, "model all")}

    # --- outputs ---
    makedirs(out_dir, exist_ok=True)
    with open(join(out_dir, "classification_band_0p2_2p0.csv"), "w", newline="") as f_out:
        w = csv.DictWriter(f_out, fieldnames=list(cfd_rows[0].keys()))
        w.writeheader()
        w.writerows(cfd_rows)
    with open(join(out_dir, "model_all_amplitudes_band_0p2_2p0.csv"), "w", newline="") as f_out:
        w = csv.DictWriter(f_out, fieldnames=list(model_rows[0].keys()))
        w.writeheader()
        w.writerows(model_rows)

    # the wide-band Arnold maps (paper PNG + PDF, slidev PNG)
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    sweep_deg = [float(a) for a in AMPLITUDES_SWEEP]
    plot_arnold_tongue(cfd_f_p_cases, cfd_sync_wide, amplitudes_deg,
                       join(out_dir, "Arnold_tongue_CFD_band_0p2_2p0.png"),
                       markersize=25, slidev=False)
    plot_arnold_tongue(cfd_f_p_cases, cfd_sync_wide, amplitudes_deg,
                       join(out_dir, "Arnold_tongue_CFD_band_0p2_2p0_slidev.png"),
                       markersize=25, slidev=True)
    plot_arnold_tongue(model_f_p_cases[:5], model_sync_wide[:5], amplitudes_deg,
                       join(out_dir, "Arnold_tongue_model_band_0p2_2p0.png"), slidev=False)
    plot_arnold_tongue(model_f_p_cases[:5], model_sync_wide[:5], amplitudes_deg,
                       join(out_dir, "Arnold_tongue_model_band_0p2_2p0_slidev.png"), slidev=True)
    plot_arnold_tongue(model_f_p_cases, model_sync_wide, sweep_deg,
                       join(out_dir, "Arnold_tongue_model_all_amplitudes_band_0p2_2p0.png"),
                       slidev=False, ylim=0.45)
    plot_arnold_tongue(model_f_p_cases, model_sync_wide, sweep_deg,
                       join(out_dir, "Arnold_tongue_model_all_amplitudes_band_0p2_2p0_slidev.png"),
                       slidev=True, ylim=0.45)
    plot_arnold_tongue_comparison(cfd_f_p_cases, cfd_sync_wide, model_f_p_cases[:5],
                                  model_sync_wide[:5], amplitudes_deg,
                                  join(out_dir, "Arnold_tongue_CFD_model_band_0p2_2p0.png"),
                                  slidev=False)
    plot_arnold_tongue_comparison(cfd_f_p_cases, cfd_sync_wide, model_f_p_cases[:5],
                                  model_sync_wide[:5], amplitudes_deg,
                                  join(out_dir,
                                       "Arnold_tongue_CFD_model_band_0p2_2p0_slidev.png"),
                                  slidev=True)

    with open(join(out_dir, "sensitivity_band_summary.json"), "w") as f_out:
        json.dump(summ, f_out, indent=2)
    logger.info("written %s", out_dir)
    logger.info("%s", json.dumps(summ, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
