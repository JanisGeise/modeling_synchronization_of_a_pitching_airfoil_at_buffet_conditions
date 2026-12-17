r"""
    Single-case solver CLI of the extended Stuart-Landau model: integrate the forced oscillator
    for one pitching amplitude and one pitching frequency from the persisted coefficients and
    persist the predicted c_L trajectory (the driven-trajectory npz schema of the extended
    producer). The persisted trajectory is the plotting-side intermediate: the reconstruction
    and the single-case FFT comparisons slice their display windows from it without
    integrating.

    Defaults follow the owner directive of 2026-12-17: the scratch tree ``run_tmp`` is the
    only writable tree; the deployed ``run/`` roots are refused.
"""
import argparse
import csv
import hashlib
import logging
import sys
from os.path import abspath, dirname, exists, join

import numpy as np

logger = logging.getLogger(__name__)

COEFFICIENT_SYMBOLS = ("lambda", "omega", "beta", "F1_1", "F1_2", "F2_1", "F0_1", "F0_0",
                       "s", "tau_settle")
CONFIGURATIONS = ("s_from_unforced", "s_from_resonant_balance")


def bootstrap_import_paths() -> None:
    r"""
    Put the repository root (the shared ``constants`` module) onto ``sys.path``; the script's
    own directory (the model modules and the model-side ``utils``) is on ``sys.path``
    automatically.
    """
    root = dirname(dirname(abspath(__file__)))
    if root not in sys.path:
        sys.path.append(root)


def load_coefficients(coefficients_path: str) -> dict:
    r"""
    Read the persisted coefficients CSV (the ``symbol,value`` schema of
    ``model_derived/identified_coefficients/``) and return the ten model parameters keyed by
    the producer's npz names (``lam, omega, beta, f1_1, f1_2, f2_1, f0_1, f0_0, relax``).

    :param coefficients_path: path of the coefficients CSV
    :type coefficients_path: str
    :return: mapping of the npz parameter names to the fitted values
    :rtype: dict
    """
    raw = {}
    with open(coefficients_path, newline="") as stream:
        for row in csv.DictReader(stream):
            raw[row["symbol"]] = float(row["value"])
    missing = [symbol for symbol in COEFFICIENT_SYMBOLS if symbol not in raw]
    if missing:
        raise ValueError(f"coefficients CSV is missing {missing}: {coefficients_path}")
    return {"lam": raw["lambda"], "omega": raw["omega"], "beta": raw["beta"],
            "f1_1": raw["F1_1"], "f1_2": raw["F1_2"], "f2_1": raw["F2_1"],
            "f0_1": raw["F0_1"], "f0_0": raw["F0_0"], "relax": raw["s"],
            "tau_settle": int(round(raw["tau_settle"]))}


def sha256_of(path: str) -> str:
    r"""
    Return the SHA-256 hex digest of a file (streamed).

    :param path: path of the file
    :type path: str
    :return: hex digest
    :rtype: str
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def refused_root(root: str) -> bool:
    r"""
    Whether a root is (inside) the deployed ``run`` tree, which the owner directive of
    2026-12-17 forbids: the scratch tree ``run_tmp`` is the only writable tree.

    :param root: absolute root path
    :type root: str
    :return: True when the root must be refused
    :rtype: bool
    """
    normalized = root.rstrip("/")
    return (normalized.split("/")[-1] == "run" or "/run/data" in normalized
            or "/run/plots" in normalized)


def main() -> None:
    r"""CLI entry point: resolve the roots, load the persisted coefficients, integrate one
    case and persist the trajectory npz to the extended products' integration home."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--configuration", choices=CONFIGURATIONS, default="s_from_unforced",
                        help="the identified configuration whose coefficients are used")
    parser.add_argument("--amplitude", type=float, default=0.350,
                        help="pitching amplitude A_p in [deg] (default 0.350)")
    parser.add_argument("--f-p", type=float, required=True,
                        help="pitching frequency f_p in [Hz]")
    parser.add_argument("--t-tau-end", type=float, default=None,
                        help="end of the integrated window in tau (default the extended "
                             "window end TSTAR_END + tau_settle)")
    parser.add_argument("--data-root", default=None,
                        help="data root (default run_tmp/data; run/ is refused)")
    parser.add_argument("--output-root", default=None,
                        help="output root, logged for the record (default run_tmp/plots)")
    parser.add_argument("--overwrite", action="store_true",
                        help="overwrite an existing trajectory npz")
    args = parser.parse_args()

    bootstrap_import_paths()
    from constants import CHORD, DT, TSTAR_END, U_INF  # noqa: E402 (after the bootstrap)
    from stuart_landau_model_core import solve_case  # noqa: E402 (after the bootstrap)

    default_root = join(dirname(dirname(abspath(__file__))), "run_tmp")
    data_root = abspath(args.data_root or join(default_root, "data"))
    output_root = abspath(args.output_root or join(default_root, "plots"))
    for root in (data_root, output_root):
        if refused_root(root):
            logger.error("refusing the deployed tree %s (owner directive 2026-12-17: "
                         "run_tmp only)", root)
            raise SystemExit(1)

    coefficients_path = join(data_root, "model_derived", "identified_coefficients",
                             f"{args.configuration}.csv")
    coefficients = load_coefficients(coefficients_path)
    tau_settle = coefficients["tau_settle"]
    tau_end = args.t_tau_end if args.t_tau_end is not None else TSTAR_END + tau_settle
    t_eval = np.arange(0.0, (tau_end + tau_settle) * CHORD / U_INF, DT)

    logger.info("configuration: %s", args.configuration)
    logger.info("case: A_p = %g deg, f_p = %g Hz", args.amplitude, args.f_p)
    logger.info("window: tau (0, %g], %d samples at DT = %g s", tau_end + tau_settle,
                len(t_eval), DT)
    cl = solve_case(args.f_p, t_eval, coefficients["lam"], coefficients["omega"],
                    coefficients["beta"], coefficients["f1_1"], coefficients["f1_2"],
                    coefficients["f0_1"], coefficients["f2_1"], coefficients["f0_0"],
                    coefficients["relax"], args.amplitude)

    integration_dir = join(data_root, "model_derived", "stuart_landau_extended",
                           args.configuration, "integration")
    trajectory_path = join(integration_dir,
                           f"driven_trajectory_A{args.amplitude:.3f}_f{args.f_p:g}.npz")
    if exists(trajectory_path) and not args.overwrite:
        logger.error("trajectory exists: %s (pass --overwrite to replace it)",
                     trajectory_path)
        raise SystemExit(1)
    np.savez(trajectory_path, cl=cl.astype(np.float32), amplitude=args.amplitude,
             f_p=args.f_p, tau_settle=tau_settle, dt=DT, lam=coefficients["lam"],
             omega=coefficients["omega"], beta=coefficients["beta"],
             f1_1=coefficients["f1_1"], f1_2=coefficients["f1_2"],
             f0_1=coefficients["f0_1"], f2_1=coefficients["f2_1"],
             f0_0=coefficients["f0_0"], relax=coefficients["relax"])
    logger.info("trajectory persisted to %s (sha256 %s)", trajectory_path,
                sha256_of(trajectory_path))
    logger.info("output root (log record only): %s", output_root)


if __name__ == "__main__":
    logging.basicConfig(format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
