"""
Herrmann-style frequency-locking synchronization analysis for the pitching
OAT15A sweep (2D URANS, SALSA, pitching via mesh motion), using the
Hilbert-transform / mean-instantaneous-frequency criterion.

This is the alternative to the spectral-peak / forced-family criterion in
``criterion_spectral.py`` (the deployed criterion).

Criterion difference (note for later comparison):
- spectral_peak_criterion (current/deployed): compute FFT, locate significant
  peaks in the oscillator band, group peaks into the forced family
  (n*f_p/2) vs independent oscillator lines, classify by dominant residual/
  family peak, verify by parabolic-peak frequency drift.
- this script (Herrmann method): apply a Butterworth low-pass filter, compute
  the Hilbert transform to obtain the analytic signal, compute the mean
  response frequency from the instantaneous phase derivative (phase
  averaging), then check if the mean frequency is near k*f_p. The delta
  criterion is analogous to the drift check (|omega - k*f_p| < delta, with
  delta = drift_limit / T by default).

Reference:
    Herrmann, Oswald, Semaan & Brunton (2020), "Modeling synchronization in
    forced turbulent oscillator flows", Communications Physics 3:195,
    doi 10.1038/s42005-020-00466-3

Outputs: the locking-table CSV of all 135 cases (the same 19-column schema as the
spectral-peak criterion so the Stuart-Landau fitting pipeline can consume it) to
``<data-root>/model_derived/locking_table/hilbert.csv`` — the model-derived intermediate
home. The three criterion figures are rendered from the persisted table by
``post_processing/plot_locking_response.py``.

The criterion keeps the documented campaign value ``F_B = 14.67493`` Hz: the
classification baselines were computed with it, while ``constants.py``
carries the baseline-rendered ``14.675`` (the discrepancy is an open owner
decision; unifying the two values would change this criterion's results).

Interface: ``--data-root`` (the read-only inputs and the parent of the model-derived
products; default the deployed ``run/data``) and ``--dry-run`` (``DRY_RUN=1``
compatibility). A redirected run refuses to write anywhere under the deployed
``run/data/`` or ``run/plots/`` trees.
"""
import logging
import sys

import numpy as np
import torch
from csv import DictWriter
from scipy.signal import decimate, detrend

from argparse import ArgumentParser, Namespace
from os import makedirs, environ
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
POST_DIR = join(ROOT, "post_processing")
# priority: the model-side utils (data loaders, criteria) must resolve before the
# plotting-side loaders-only utils; the shared interface helpers live in the plotting
# directory and resolve by their unique name
for path in (MODEL_DIR, POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from constants import ALPHA0_DEG, CFD_CACHE_NAME, DECIMATION
from script_interface import DEFAULT_DATA_ROOT, check_output_guard, resolve_root
from utils import classify_locking_hilbert

logger = logging.getLogger(__name__)

PRODUCT_SUBDIR = join("model_derived", "locking_table")
PRODUCT_NAME = "hilbert.csv"

# natural buffet frequency of the static base case: the documented campaign value. The
# classification baselines were computed with it; constants.py carries the baseline-rendered
# 14.675 (the discrepancy is an open owner decision - see run/NEW_REPO_PLAN.md 13.8)
F_B = 14.67493           # Hz

# analysis window: already applied in the cache (tau = 150 -> 678 CTU)
BAND = (0.5, 1.8)        # oscillator band of interest, fractions of f_b (sanity bound)
CUTOFF_FACTOR = 1.3      # Herrmann: low-pass cutoff at 1.3 * omega0
FILT_ORDER = 5           # Herrmann: 5th-order Butterworth
DRIFT_LIMIT = 0.5        # cycles of allowed phase drift over the window -> delta = DRIFT_LIMIT/T

CSV_FIELDS = ["amp_deg", "A_p_over_alpha0", "f_p_Hz", "f_p_over_f_b", "branch",
              "locked", "omega_osc_Hz", "omega_osc_over_f_b", "drift_cycles",
              "r_line", "t_window", "n_peaks_band", "n_residual", "f_dom_Hz",
              "f_dom_over_f_b", "near_degenerate", "omega_v1_Hz", "best_k_v1",
              "locked_v1"]


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Run the complementary Hilbert mean-instantaneous-"
                                        "frequency locking criterion over the pitching sweep.")
    parser.add_argument("--data-root", default=None,
                        help="data root with the read-only inputs and the parent of the "
                             "model-derived products (default: the deployed run/data; "
                             "environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned products without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def write_csv(rows, csv_path: str) -> None:
    """
    Write the locking table of all cases with the deployed 19-column schema (the
    spectral-only columns carry NaN for this criterion).

    :param rows: the classification rows, one per sweep case
    :type rows: list[dict]
    :param csv_path: the path of the locking-table CSV to write
    :type csv_path: str
    :return: None
    :rtype: None
    """
    with open(csv_path, "w", newline="") as f_stream:
        writer = DictWriter(f_stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{row[key]:.6f}" if isinstance(row[key], float) else row[key])
                             for key in CSV_FIELDS})
    logger.info("csv written: %s", path)


def main() -> None:
    """
    Resolve the roots, classify all 135 sweep cases with the Hilbert mean-instantaneous-frequency
    criterion and persist the locking table — or log the plan in the dry run. The criterion
    figures are rendered from the persisted table by ``post_processing/plot_locking_response.py``.

    :return: None
    :rtype: None
    """
    args = parse_args()
    data_root, data_redirected = resolve_root(args.data_root, "PITCHING_DATA_ROOT",
                                              DEFAULT_DATA_ROOT)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(data_root, data_redirected)
    logger.info("data root: %s", data_root)

    cache = join(data_root, CFD_CACHE_NAME)
    product_dir = join(data_root, PRODUCT_SUBDIR)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(cache):
            logger.error("the CFD cache %s does not exist", cache)
            raise SystemExit(1)
        logger.info("would read the CFD cache %s", cache)
        logger.info("would write %s", join(product_dir, PRODUCT_NAME))
        return

    logger.info("loading cache: %s", cache)
    amplitudes = torch.load(cache, map_location="cpu", weights_only=False)
    rows = []

    for amp in sorted(amplitudes.keys(), key=float):
        data = amplitudes[amp]
        f_pitch_all = data["f_p"].numpy()
        order = np.argsort(f_pitch_all)
        for key in ("cl_inter", "t_inter", "f_cl", "a_cl"):
            data[key] = data[key][order]
        f_pitch_all = f_pitch_all[order]

        logger.info("amplitude A%s deg (A_p/alpha_0 = %.2f)", amp, float(amp) / ALPHA0_DEG)
        logger.debug("f_p/f_b  branch   omega/f_b  drift     r_line   locked   flags")

        for sim, f_pitch in enumerate(f_pitch_all):
            t = data["t_inter"][sim].numpy().astype(np.float64)
            cl = data["cl_inter"][sim].numpy().astype(np.float64)
            t_window = t[-1] - t[0]

            x = detrend(cl, type="linear")
            x_dec = decimate(x, DECIMATION, ftype="fir", zero_phase=True)
            fs = 1.0 / np.mean(np.diff(t[::DECIMATION]))

            res = classify_locking_hilbert(x_dec, fs=fs, t_window=t_window, f_pitch=float(f_pitch),
                                           f_b=F_B, band=BAND, cutoff_factor=CUTOFF_FACTOR,
                                           filt_order=FILT_ORDER, drift_limit=DRIFT_LIMIT)

            branch = res["branch"]
            locked = bool(res["locked"])
            omega_osc = res["omega_osc"]
            r_line = res["r_line"]
            drift = res["drift_cycles"]
            degenerate = bool(res["near_degenerate"])

            # keep schema-compatible fields used by existing plotting/consumers
            rows.append(dict(
                amp_deg=float(amp), A_p_over_alpha0=float(amp) / ALPHA0_DEG,
                f_p_Hz=float(f_pitch), f_p_over_f_b=float(f_pitch) / F_B,
                branch=branch, locked=locked, omega_osc_Hz=omega_osc,
                omega_osc_over_f_b=omega_osc / F_B if np.isfinite(omega_osc) else np.nan,
                drift_cycles=drift, r_line=r_line, t_window=t_window,
                n_peaks_band=np.nan, n_residual=np.nan,
                f_dom_Hz=np.nan, f_dom_over_f_b=np.nan,
                near_degenerate=degenerate,
                omega_v1_Hz=np.nan, best_k_v1=np.nan, locked_v1=np.nan,
            ))
            flags = []
            if degenerate:
                flags.append("degenerate")
            logger.debug("%7.3f  %8s  %9.3f  %+7.2f  %8.4f  %6s   %s",
                         float(f_pitch) / F_B, branch, omega_osc / F_B,
                         drift if np.isfinite(drift) else np.nan, r_line,
                         "YES" if locked else "no", ", ".join(flags) if flags else "-")

    makedirs(product_dir, exist_ok=True)
    write_csv(rows, join(product_dir, PRODUCT_NAME))
    logger.info("done: %d cases, the locking table in %s", len(rows), product_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
