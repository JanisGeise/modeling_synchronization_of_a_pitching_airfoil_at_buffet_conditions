"""The rung-2 time-domain figure ``linearOdeClVsT``: the raw URANS lift of the f_p/f_b =
0.27 case (A_p = 0.350 deg, f_p = 4 Hz) against the linear forced-oscillator prediction,
mirroring the rung-1 reconstruction layout (the raw lift level, the tau axis, the legend
above the axes, the amplitude lines with the white-backed label).

The model trajectory is persisted by ``analyze_synchronization_ode.py`` (the closed-form
solution around the 32-cycle URANS window with head and tail margins, plus the model's
free-amplitude constant ``a_b``); the renderer reads the persisted arrays and the read-only
CFD cache, aligns the model phase for display only (the least-squares projection of both
fluctuations onto the buffet frequency over the first ten buffet periods, the rung-1
phase-matching convention) and draws. It never integrates the ODE.

Outputs: ``<output-root>/synchronization_analysis_2_linear_ode/linearOdeClVsT.{pdf,png}``.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. The shared constants come from ``constants.py``; the style
helper (``apply_style``) still comes from the single-harmonic module until the model pass
extracts it.
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
import torch as pt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import analyze_synchronization_stuart_landau as sl

from constants import (CASE_F_P, CFD_CACHE_NAME, F_B, LINEAR_ODE_CACHE_NAME, U_INF, CHORD)
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              resolve_root)

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "synchronization_analysis_2_linear_ode"
CACHE_KEY = "0.35"      # the CFD-cache key of the 0.35 deg amplitude (the cache's own format)
LINE_WIDTH = 1.4        # the reconstruction-figure line width
N_ALIGN_PERIODS = 10    # the alignment segment: the first ten buffet periods


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the rung-2 c_L vs t comparison figure.")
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


def display_shift(tau_ur: np.ndarray, cl_ur: np.ndarray, tau_model: np.ndarray,
                  cl_model: np.ndarray, tau_b: float) -> float:
    """
    Find the display time shift (in tau) that aligns the model fluctuation's buffet-phase
    with the URANS fluctuation, over the first buffet periods. Both fluctuations are
    projected onto the buffet frequency (the least-squares single-frequency fit, the
    rung-1 phase-matching convention) and the model is shifted by the wrapped phase
    difference; the projection is alias-free where a correlation search would pick
    period-shifted peaks.

    :param tau_ur: the convective time of the URANS window
    :type tau_ur: np.ndarray
    :param cl_ur: the URANS lift fluctuation (mean-subtracted)
    :type cl_ur: np.ndarray
    :param tau_model: the convective time of the persisted model trajectory
    :type tau_model: np.ndarray
    :param cl_model: the model lift fluctuation (mean-subtracted)
    :type cl_model: np.ndarray
    :param tau_b: the buffet period in tau
    :type tau_b: float
    :return: the display shift in tau (the model waveform is advanced by this shift; the
             interpolation evaluates the persisted trajectory at tau plus the shift)
    :rtype: float
    """
    dt_tau = tau_ur[1] - tau_ur[0]
    n_seg = min(int(round(N_ALIGN_PERIODS * tau_b / dt_tau)), tau_ur.size)

    # the model segment covers the SAME tau span as the URANS segment
    i0 = int(np.searchsorted(tau_model, tau_ur[0]))
    md_seg = cl_model[i0:i0 + n_seg]
    n_seg = min(n_seg, md_seg.size)
    ur = cl_ur[:n_seg] - cl_ur[:n_seg].mean()
    md = md_seg - md_seg.mean()

    omega_tau = 2.0 * np.pi / tau_b
    t_ur_seg = tau_ur[:n_seg]
    t_md_seg = tau_model[i0:i0 + n_seg]
    p_ur = np.angle(np.mean(ur * np.exp(-1j * omega_tau * (t_ur_seg - t_ur_seg[0]))))
    p_md = np.angle(np.mean(md * np.exp(-1j * omega_tau * (t_md_seg - t_md_seg[0]))))
    shift = tau_b * (p_ur - p_md) / (2.0 * np.pi)
    return (shift + 0.5 * tau_b) % tau_b - 0.5 * tau_b


def plot_cl_vs_t(tau: np.ndarray, cl_ur: np.ndarray, cl_model: np.ndarray,
                 c_bar: float, a_b: float, slidev: bool = False) -> plt.Figure:
    """
    Draw the time-domain comparison from the loaded URANS window and the aligned model
    prediction at the raw lift level. The slidev variant inverts the black annotation
    elements to white (transparent background, dark theme).

    :param tau: the convective time of the URANS window
    :type tau: np.ndarray
    :param cl_ur: the raw URANS lift of the case
    :type cl_ur: np.ndarray
    :param cl_model: the linear-ODE prediction at the raw lift level (the mean added)
    :type cl_model: np.ndarray
    :param c_bar: the mean lift of the URANS window
    :type c_bar: float
    :param a_b: the free-oscillation amplitude of the linear model (persisted)
    :type a_b: float
    :param slidev: whether to render the transparent slidev variant
    :type slidev: bool
    :return: the finished figure
    :rtype: plt.Figure
    """
    sl.apply_style(slidev)
    fig, ax = plt.subplots(figsize=(6, 3))

    ax.plot(tau, cl_ur, color="0.6", lw=LINE_WIDTH, label="URANS", zorder=2)
    ax.plot(tau, cl_model, color="C0", lw=LINE_WIDTH, label="linear ODE", zorder=3)
    amplitude_color = "white" if slidev else "k"
    for sign in (+1.0, -1.0):
        ax.axhline(c_bar + sign * a_b, color=amplitude_color, lw=0.8, ls=":", zorder=1)
    # the <-> arrow and the A_B label right outside the axes mark the span where A_B is
    # defined (between the two amplitude lines)
    trans = ax.get_yaxis_transform()
    ax.annotate("", xy=(1.03, c_bar + a_b), xytext=(1.03, c_bar - a_b),
                xycoords=trans, annotation_clip=False,
                arrowprops=dict(arrowstyle="<->", color=amplitude_color, lw=0.8,
                                shrinkA=0.0, shrinkB=0.0))
    text_kwargs = {"ha": "left", "va": "center", "fontsize": 9}
    if slidev:
        ax.text(1.055, c_bar, r"$\pm A_B$", transform=ax.get_yaxis_transform(),
                color="white", **text_kwargs)
    else:
        ax.text(1.055, c_bar, r"$\pm A_B$", transform=ax.get_yaxis_transform(),
                **text_kwargs)

    pad = 0.02
    lo = min(cl_ur.min(), cl_model.min()) - pad
    hi = max(cl_ur.max(), cl_model.max()) + pad
    ax.set_xlim(tau[0], tau[-1])
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\tau \quad [-]$")
    ax.set_ylabel(r"$c_L \quad [-]$")
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", ncols=2, framealpha=0.8)
    if slidev:
        legend.get_frame().set_facecolor("none")
        legend.get_frame().set_edgecolor("0.75")
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    return fig


def main() -> None:
    """
    Resolve the roots, render the c_L vs t comparison and export it, or log the plan in
    the dry run.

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

    linear_ode_npz = join(data_root, LINEAR_ODE_CACHE_NAME)
    cfd_cache = join(data_root, CFD_CACHE_NAME)
    out_dir = join(output_root, OUTPUT_SUBDIR)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(linear_ode_npz):
            logger.error("the linear-ODE spectra cache %s does not exist", linear_ode_npz)
            raise SystemExit(1)
        if not exists(cfd_cache):
            logger.error("the CFD cache %s does not exist", cfd_cache)
            raise SystemExit(1)
        logger.info("would read the linear-ODE spectra cache %s", linear_ode_npz)
        logger.info("would read the CFD cache %s", cfd_cache)
        logger.info("would write %s", join(out_dir, "linearOdeClVsT.pdf"))
        logger.info("would write %s", join(out_dir, "linearOdeClVsT.png"))
        return

    # the persisted single-case trajectory of the linear-ODE model (validated against the
    # configured case)
    d = np.load(linear_ode_npz)
    if "t_case" not in d.files or abs(float(d["case_f_p"]) - CASE_F_P) > 1e-6:
        logger.error("the linear-ODE cache %s does not hold the f_p = %s Hz case trajectory; "
                     "re-run analyze_synchronization_ode.py to persist it",
                     linear_ode_npz, CASE_F_P)
        raise SystemExit(1)
    t_case = np.asarray(d["t_case"], dtype=float)
    cl_case = np.asarray(d["cl_case"], dtype=float)
    a_b = float(d["a_b"])

    # the URANS case from the read-only CFD cache
    amplitudes_cfd = pt.load(cfd_cache, weights_only=False)
    cfd = amplitudes_cfd[CACHE_KEY]
    j = int(np.argmin(np.abs(np.asarray(cfd["f_p"], dtype=float) - CASE_F_P)))
    t_ur = np.asarray(cfd["t_inter"][j], dtype=float)
    cl_ur = np.asarray(cfd["cl_inter"][j], dtype=float)
    tau_ur = t_ur * U_INF / CHORD
    tau_model = t_case * U_INF / CHORD

    # the display-only phase alignment and the raw-lift-level overlay
    tau_b = U_INF / (CHORD * F_B)
    shift = display_shift(tau_ur, cl_ur, tau_model, cl_case, tau_b)
    logger.info("the display shift is %.3f tau (%.2f deg of the buffet period)",
                shift, shift / tau_b * 360.0)
    cl_model_shifted = np.interp(tau_ur, tau_model - shift, cl_case)
    c_bar = float(cl_ur.mean())

    # verification of the alignment: the mean-square mismatch of the fluctuations must drop
    ur_fluc = cl_ur - c_bar
    md_window = cl_case[np.searchsorted(tau_model, tau_ur[0]):
                        np.searchsorted(tau_model, tau_ur[0]) + ur_fluc.size]
    mse_before = float(np.mean((ur_fluc - (md_window - md_window.mean()))**2))
    mse_after = float(np.mean((ur_fluc - (cl_model_shifted - cl_model_shifted.mean()))**2))
    logger.info("the alignment changes the fluctuation MSE from %.3e to %.3e",
                mse_before, mse_after)
    cl_model_raw = cl_model_shifted + c_bar

    fig = plot_cl_vs_t(tau_ur, cl_ur, cl_model_raw, c_bar, a_b)
    makedirs(out_dir, exist_ok=True)
    fig.savefig(join(out_dir, "linearOdeClVsT.pdf"), bbox_inches="tight")
    fig.savefig(join(out_dir, "linearOdeClVsT.png"), bbox_inches="tight",
                facecolor="white", dpi=300)
    plt.close(fig)
    logger.info("saved linearOdeClVsT.pdf/png to %s", out_dir)

    slidev_dir = join(out_dir, "slidev")
    makedirs(slidev_dir, exist_ok=True)
    fig = plot_cl_vs_t(tau_ur, cl_ur, cl_model_raw, c_bar, a_b, slidev=True)
    fig.savefig(join(slidev_dir, "linearOdeClVsT.png"), transparent=True)
    plt.close(fig)
    logger.info("saved the slidev variant to %s", slidev_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
