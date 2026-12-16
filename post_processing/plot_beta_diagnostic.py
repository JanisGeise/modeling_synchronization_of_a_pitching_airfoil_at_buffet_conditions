r"""
    Beta (non-isochronicity) diagnostic from the unpitched URANS record.

    The phase equation of the Stuart-Landau model predicts an instantaneous frequency
    $f_\mathrm{inst} = f_{LC} + (s \beta / 2\pi) (r^2 - \lambda)$: a nonzero beta appears
    as a linear trend of the instantaneous frequency with the squared envelope. The
    documented diagnostic (the docstring of ``fit_unforced``) bins the smoothed
    instantaneous frequency against the squared envelope over the full unpitched record
    including the growth transient -- the settled window alone provides a single amplitude
    and no trend -- and finds no significant dependence within the reliable envelope range
    ($r^2 \gtrsim 0.45 \lambda$); the apparent chirp at small envelopes is phase noise of
    the transient. This plot reproduces that diagnostic from the deployed pipeline.

    Content: the $(r^2/\lambda, f_\mathrm{inst})$ scatter of the full record, the binned
    mean frequency per $r^2/\lambda$ bin, and the reference lines -- the limit cycle at
    $r^2/\lambda = 1$ (where the predicted frequency equals $f_{LC}$ for any beta), the
    reliability threshold at $0.45$, and the limit-cycle frequency $f_{LC} = 14.711$ Hz.
    Within the reliable range the binned means stay flat at $f_{LC}$, which is the
    justification of $\beta = 0$. An illustrative line for $\beta = 1$ -- the smallest
    coupling this record could resolve (~1 Hz over the populated lever arm) -- shows what a
    detectable amplitude-frequency coupling would look like.

    Outputs: ``<output-root>/synchronization_analysis_4_stuart_landau_extended/
    beta_diagnostic.{png,pdf}`` plus the slidev variant (transparent PNG, dark theme) in
    ``slidev/``.

    The fitted parameters are read from the identified-coefficients CSV that the model
    fitting generates (the growth-route output; the machine-readable source of truth).

    Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
    ``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
    (``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
    deployed ``run/plots/`` tree. The shared constants come from ``constants.py``.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join
from scipy.signal import hilbert

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import analyze_synchronization_stuart_landau as sl

from constants import (ALPHA0_DEG, CHORD, EXTENDED_COEFF_CSV_SUBPATH, F_B, U_INF,
                       UNPITCHED_SUBPATH)
from script_interface import (DEFAULT_DATA_ROOT, DEFAULT_PLOTS_DIR, DEPLOYED_PLOTS_ROOT,
                              check_output_guard, load_coefficients, resolve_root)

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "synchronization_analysis_4_stuart_landau_extended"
STEM = "beta_diagnostic"

SETTLED_TAU = 300.0    # tau, the adopted unforced-fit window start (r_star, f_LC reference)
RELIABLE_R2 = 0.45     # r^2/lambda, documented reliability threshold of the binned diagnostic
SMOOTH_SAMPLES = 2001  # moving-average window of the instantaneous frequency (~2 ms at DT = 1e-6 s)
SCATTER_STEP = 10      # scatter decimation (the full record holds ~2.8e6 samples)
N_BINS = 30            # bins in r^2/lambda for the binned mean frequency
BETA_ILLUSTRATIVE = 1.0  # smallest coupling the record could resolve (~1 Hz over the populated lever arm)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the beta (non-isochronicity) diagnostic.")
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


def compute_diagnostic(data_root: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute the (r^2/lambda, f_inst) pairs of the full unpitched record with the deployed
    pipeline (``load_cl``, Hilbert transform) and the reference values from the settled
    window (the mean envelope and the phase-accumulation frequency).

    :param data_root: the data root holding the unpitched force records
    :type data_root: str
    :return: the normalized squared envelope r^2/lambda per sample, the smoothed
        instantaneous frequency in Hz per sample, the limit-cycle frequency in Hz and the
        limit-cycle amplitude in [-]
    :rtype: tuple[np.ndarray, np.ndarray, float, float]
    """
    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    t, cl_fluc = sl.load_cl(unpitched_dir, 0.0)
    tau = t * U_INF / CHORD
    # re-center on the settled window: the full-record mean carries the startup drift, which
    # would otherwise bias the envelope (+1.5 % in r_star) through the DC offset of z
    cl_fluc = cl_fluc - cl_fluc[tau > SETTLED_TAU].mean()
    z = hilbert(cl_fluc)
    r = np.abs(z)
    phi = np.unwrap(np.angle(z))
    f_inst = np.gradient(phi, t) / (2.0 * np.pi)
    f_inst = pd.Series(f_inst).rolling(SMOOTH_SAMPLES, center=True, min_periods=1).mean().to_numpy()
    # reference values from the deployed identification pipeline (the cut settled window),
    # so the normalization matches the identified lambda and f_LC of the paper exactly
    t_ref, cl_ref = sl.load_cl(unpitched_dir, SETTLED_TAU)
    z_ref = hilbert(cl_ref)
    phi_ref = np.unwrap(np.angle(z_ref))
    r_star = float(np.abs(z_ref).mean())
    f_lc = float((phi_ref[-1] - phi_ref[0]) / (t_ref[-1] - t_ref[0]) / (2.0 * np.pi))
    return r**2 / r_star**2, f_inst / F_B, f_lc / F_B, r_star


def plot_diagnostic(x: np.ndarray, f: np.ndarray, f_lc: float,
                    out_dir: str, slidev: bool) -> None:
    """
    Plot the (r^2/lambda, f_inst) scatter with the binned mean frequency and the reference
    lines, in the paper or slidev style. The slidev variant is a transparent PNG with the
    dark theme (the legend keeps a visible frame edge with a transparent face).

    :param x: the normalized squared envelope r^2/lambda per sample
    :type x: np.ndarray
    :param f: the smoothed instantaneous frequency in Hz per sample
    :type f: np.ndarray
    :param f_lc: the limit-cycle frequency in Hz
    :type f_lc: float
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :param slidev: whether to export the transparent slidev variant
    :type slidev: bool
    :return: None
    :rtype: None
    """
    sl.apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 3.5))

    ax.scatter(x[::SCATTER_STEP], f[::SCATTER_STEP], s=1, alpha=0.05, rasterized=True,
               color="tab:blue")
    x_max = 8.0  # r^2/lambda, the range of the diagnostic (the startup drift reaches ~500 lambda)
    edges = np.linspace(0.0, x_max, N_BINS + 1)
    centers, means = [], []
    for i_bin in range(N_BINS):
        mask = (x >= edges[i_bin]) & (x < edges[i_bin + 1])
        if mask.any():
            centers.append(0.5 * (edges[i_bin] + edges[i_bin + 1]))
            means.append(float(f[mask].mean()))
    ax.plot(centers, means, color="tab:red", marker="o", markersize=3, linewidth=1.2,
            label=r"mean $f_\mathrm{inst}$ per bin")
    ax.axhline(f_lc, color="tab:green", linestyle="--", linewidth=1.0,
               label=r"$f_{LC}/f_b$")
    ax.axvline(1.0, color="tab:orange", linestyle="--", linewidth=1.0,
               label=r"limit cycle $r^2 = \lambda$")
    ax.axvline(RELIABLE_R2, color="tab:gray", linestyle=":", linewidth=1.2,
               label=r"reliability threshold")
    # the fitted parameters from the model-fitting output (the growth-route CSV)
    coef = load_coefficients(join(DEFAULT_PLOTS_DIR, EXTENDED_COEFF_CSV_SUBPATH))
    slope = coef["s"] * BETA_ILLUSTRATIVE * coef["lambda"] / (2.0 * np.pi) / F_B
    x_line = np.array([0.0, 8.0])
    ax.plot(x_line, f_lc + slope * (x_line - 1.0), color="tab:purple", linestyle="-.",
            linewidth=1.2, label=r"$\beta = 1$ (illustrative)")

    ax.set_xlabel(r"$r^2/\lambda$ $[\mathrm{-}]$")
    ax.set_ylabel(r"$f_\mathrm{inst}/f_b$ $[\mathrm{-}]$")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(f_lc - 25.0 / F_B, f_lc + 25.0 / F_B)
    handles, labels = ax.get_legend_handles_labels()
    # proxy for the scatter: the alpha = 0.05 handle itself is invisible in the legend
    proxy = Line2D([0], [0], marker="o", linestyle="none", markersize=4,
                   markerfacecolor="tab:blue", markeredgecolor="none", label=r"$A(t_i)$")
    legend = fig.legend(handles=[proxy] + handles, loc="upper center", framealpha=1.0,
                        ncol=3)
    if slidev and legend is not None:
        # the slidev legend keeps a visible frame edge while its face stays transparent
        legend.get_frame().set_facecolor("none")
        legend.get_frame().set_edgecolor("0.75")
    fig.subplots_adjust(left=0.11, right=0.99, top=0.80, bottom=0.13)
    stem = join(out_dir, STEM)
    if slidev:
        fig.savefig(stem + ".png", transparent=True)
    else:
        fig.savefig(stem + ".png", facecolor="white")
        fig.savefig(stem + ".pdf", facecolor="white", dpi=300)
    plt.close(fig)


def main() -> None:
    """
    Resolve the roots, compute the diagnostic from the unpitched record and export the
    paper and slidev variants, or log the plan in the dry run.

    :return: None
    :rtype: None
    """
    args = parse_args()
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, _ = resolve_root(args.data_root, "PITCHING_DATA_ROOT", DEFAULT_DATA_ROOT)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(output_root, output_redirected)
    logger.info("output root: %s", output_root)
    logger.info("data root:   %s", data_root)

    unpitched_dir = join(data_root, UNPITCHED_SUBPATH)
    coeff_csv = join(DEFAULT_PLOTS_DIR, EXTENDED_COEFF_CSV_SUBPATH)
    out_dir = join(output_root, OUTPUT_SUBDIR)
    slidev_dir = join(out_dir, "slidev")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(unpitched_dir):
            logger.error("the unpitched forces directory %s does not exist", unpitched_dir)
            raise SystemExit(1)
        if not exists(coeff_csv):
            logger.error("the fitted-parameters CSV %s does not exist", coeff_csv)
            raise SystemExit(1)
        logger.info("would read the unpitched forces under %s", unpitched_dir)
        logger.info("would read the fitted-parameters CSV %s", coeff_csv)
        logger.info("would write %s", join(out_dir, STEM + ".pdf"))
        logger.info("would write %s", join(out_dir, STEM + ".png"))
        logger.info("would write %s", join(slidev_dir, STEM + ".png"))
        return

    x, f, f_lc, r_star = compute_diagnostic(data_root)
    reliable = x >= RELIABLE_R2
    logger.info("n samples: %d, r_star = %.6f, f_LC/f_b = %.4f", x.size, r_star, f_lc)
    logger.info("f_inst percentiles (all): %s",
                np.percentile(f, [0.1, 1, 25, 50, 75, 99, 99.9]))
    logger.info("f_inst percentiles (reliable range): %s",
                np.percentile(f[reliable], [1, 25, 50, 75, 99]))
    logger.info("f_inst percentiles (small envelopes): %s",
                np.percentile(f[~reliable], [1, 25, 50, 75, 99]))
    logger.info("r^2/lambda range: %.3f to %.3f", x.min(), x.max())
    makedirs(slidev_dir, exist_ok=True)
    plot_diagnostic(x, f, f_lc, out_dir, slidev=False)
    logger.info("saved %s.pdf/png to %s", STEM, out_dir)
    plot_diagnostic(x, f, f_lc, slidev_dir, slidev=True)
    logger.info("saved the slidev variant to %s", slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
