r"""Generate the driven companions of the ``slReconstruction`` figure: the raw URANS lift
record of the two single-case FFT comparisons (the catalogue cases
``FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A0.350_fbpm2fp`` and
``..._fp1.70_A0.350``) with the extended Stuart-Landau prediction overlaid in the time domain.

The figure is the time-domain counterpart of the single-case spectral comparisons: it shows
that the identified extended model reproduces the measured pitching lift oscillation - mean
level, amplitude and the coexistence of the buffet and forced components - while the
instantaneous phase of a quasiperiodic response is only meaningful at the alignment instant
(both cases are outside the lock-in tongues, so model and URANS dephase slowly over the
record; the global agreement measure remains the spectrum, cf. the FFT_comparison figures).

Recipe (the analog of ``plot_sl_reconstruction.py``, with the driven model instead of the
identified single-frequency sinusoid):

- the raw lift record of the stored analysis window (the catalogue cache, $\tau \in [150, 678]$,
  decimated to the 5 kHz classification rate), plotted as the gray line;
- the prediction :math:`c_L = \bar c_L + \operatorname{Re} z(t)`: the extended oscillator's
  persisted driven trajectory (the producer's single-case master series, integrated from the
  unforced limit cycle :math:`z(0) = \sqrt{\lambda}` with the drive switching on at
  :math:`t = 0` on the 1 MHz grid), decimated to the 5 kHz display rate.  The analysis window
  is mapped as :math:`\tau_\mathrm{model} = \tau_\mathrm{cfd} + \tau_\mathrm{settle}` - the
  model discards its own drive-on transient before the window opens, exactly as in the
  spectral pipeline; :math:`\bar c_L` is the mean of the URANS window (the model carries the
  fluctuation only);
- the phase alignment: the displayed model curve is shifted by
  :math:`\Delta t \in [-T_b/2, T_b/2)`, the value minimizing the mean-square difference to the
  URANS fluctuation over the first 10 buffet periods (the analog of the phase-matched overlay
  of ``slReconstruction``; the free phase of the model is arbitrary).  The small residual
  shifts (tens of degrees) and the slow dephasing over the record are reported;
- the two stacked panels sharing the abscissa (``sharex``): the URANS record in the top panel
  and the model prediction in the bottom panel, one signal each, with the colors of the
  FFT_comparison figures (the default color cycle: URANS = first color, model = second color),
  the common y-limits of both signals (rounded outward to 0.01), the legend above the axes
  (upper center, two entries), the line width 1.4 and the two-format export.

Outputs (next to the FFT_comparison figures):
``no_zero_padding/slReconstruction_pitching_fp0.27_A0.350_fbpm2fp.{png,pdf}`` and
``..._fp1.70_A0.350.{png,pdf}`` plus the slidev variants in ``no_zero_padding/slidev/``.
The model series and the coefficients come from the driven trajectory of the configuration
(the producer's self-describing product). The figures are catalogue outputs of the
``no_zero_padding`` variant directory; ``--variants zero_padding`` skips them.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, ``--variants``
(``zero_padding`` | ``no_zero_padding`` | ``both``; default ``both``) and ``--dry-run``
(``DRY_RUN=1`` compatibility).
"""
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
import torch as pt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
for path in (MODEL_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from figure_style import apply_style, export_figure
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, EXTENDED_CONFIGURATIONS,
                              check_output_guard, resolve_root)
from constants import CFD_CACHE_NAME, CFD_KEY, DECIMATION, F_B, S_FROM_UNFORCED, U_INF, CHORD

logger = logging.getLogger(__name__)

# the rendered configuration and the catalogue homes (the model-cache tag is the
# configuration name; the slidev variants live inside the variant directory)
CONFIGURATION = "s_from_unforced"
TRAJECTORY_NAME = "driven_trajectory_A{amplitude:.3f}_f{f_p:g}.npz"
CATALOGUE_SUBDIR = join("synchronization_analysis_4_stuart_landau_extended", CONFIGURATION,
                        "no_zero_padding")

AMPLITUDE = 0.35  # deg, A_p / alpha_0 = 0.1 (the amplitude of both FFT_comparison cases)
DT_PLOT = 2e-4    # s, the 5 kHz classification rate of the displayed signals
N_ALIGN_TB = 10   # phase-alignment window in buffet periods
LINE_WIDTH = 1.4

# the two cases of the single-case FFT comparisons: (f_p in Hz, f_p / f_b tag, name suffix)
CASES = [(4.0, "0.27", "_fbpm2fp"), (25.0, "1.70", "")]


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the driven time-domain reconstruction "
                                        "figures of the two single-case comparisons.")
    parser.add_argument("--output-root", default=None,
                        help="output root for the catalogue (default: the deployed "
                             "run/plots; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the read-only inputs (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--variants", choices=("zero_padding", "no_zero_padding", "both"),
                        default="both",
                        help="which catalogue variants to render: these figures are part "
                             "of no_zero_padding (default: both)")
    parser.add_argument("--configuration", choices=EXTENDED_CONFIGURATIONS,
                        default=S_FROM_UNFORCED,
                        help="extended configuration (default: s_from_unforced)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def load_trajectory(f_p: float, data_root: str, configuration: str = S_FROM_UNFORCED) -> dict:
    """
    Load the driven trajectory of the case (the producer's self-describing master series on
    the 1 MHz grid, with the identified parameters and the settling discard).

    :param f_p: pitching frequency of the case in [Hz]
    :type f_p: float
    :param data_root: the data root holding the model-derived products
    :type data_root: str
    :return: the trajectory arrays and parameters keyed by name
    :rtype: dict
    """
    path = join(data_root, "model_derived", "stuart_landau_extended", configuration,
                "integration", TRAJECTORY_NAME.format(amplitude=AMPLITUDE, f_p=f_p))
    npz = np.load(path)
    return {key: npz[key] for key in npz.files} | {"_path": path}


def cfd_record(f_p: float, f_p_cfd: np.ndarray, cl_all: pt.Tensor,
               t_cfd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Stored URANS lift record of the case, decimated to the 5 kHz classification rate.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :param f_p_cfd: pitching frequencies of the stored cases in [Hz]
    :type f_p_cfd: np.ndarray
    :param cl_all: stored lift records (1 MHz) of every case
    :type cl_all: torch.Tensor
    :param t_cfd: physical time instants of the stored records in [s]
    :type t_cfd: np.ndarray
    :return: time instants in [s] and the raw lift record (mean included)
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    i = int(np.argmin(np.abs(f_p_cfd - f_p)))
    assert f_p_cfd[i] == f_p, f"no stored case at f_p = {f_p} Hz"
    return (t_cfd[::DECIMATION].copy(),
            np.asarray(cl_all[i], dtype=float)[::DECIMATION].copy())


def model_prediction(f_p: float, tau: np.ndarray, tau_settle: float,
                     trajectory: dict) -> tuple:
    r"""
    Extended-model fluctuation over the settling, the CFD-length window and the shift
    margin, decimated from the persisted 1 MHz master series to the 5 kHz display rate.

    The oscillator starts on the unforced limit cycle :math:`z(0) = \sqrt{\lambda}` with the
    drive switching on at :math:`t = 0`; the master series is integrated to the extended
    window's end and therefore covers the display window
    :math:`\tau_\mathrm{model} = \tau_\mathrm{cfd, end} + \tau_\mathrm{settle} + T_b / 2`
    (the extra half buffet period covers positive display shifts) many times over.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :param tau: convective-time grid of the CFD window in [-]
    :type tau: np.ndarray
    :param tau_settle: settling discard before the analysis window in [-]
    :type tau_settle: float
    :param trajectory: the loaded driven trajectory of the case
    :type trajectory: dict
    :return: evaluation instants in [s] and the model fluctuation Re z on them
    :rtype: tuple
    """
    dt_master = float(trajectory["dt"])
    cl_master = np.asarray(trajectory["cl"], dtype=float)
    t_master = np.arange(len(cl_master)) * dt_master
    t_end = ((tau[-1] + tau_settle) * CHORD / U_INF) + 0.5 / F_B
    n_plot = len(np.arange(0.0, t_end + 0.5 * DT_PLOT, DT_PLOT))
    assert n_plot <= len(cl_master[::DECIMATION]), \
        f"the master series does not cover the display window ({n_plot} points needed)"
    t_eval = t_master[::DECIMATION][:n_plot]
    cl_model = cl_master[::DECIMATION][:n_plot]
    return t_eval, cl_model


def align_phase(cfd_fluct: np.ndarray, tau: np.ndarray, cl_model: np.ndarray,
                tau_model: np.ndarray, t_b: float, tau_settle: float) -> float:
    r"""
    Least-squares display shift of the model curve, in :math:`[-T_b/2, T_b/2)`.

    The shift minimizes the mean-square difference to the URANS fluctuation over the first
    ``N_ALIGN_TB`` buffet periods (the dominant buffet-line phase is aligned at the window
    start; the forced component keeps its own relative phase, which no single shift can change
    for a quasiperiodic response).  The query includes the window mapping
    :math:`\tau_\mathrm{model} = \tau_\mathrm{cfd} + \tau_\mathrm{settle}`, consistent with the
    displayed curve.

    :param cfd_fluct: mean-subtracted URANS record
    :type cfd_fluct: np.ndarray
    :param tau: convective-time grid of the CFD window in [-]
    :type tau: np.ndarray
    :param cl_model: model fluctuation on the full integrated record
    :type cl_model: np.ndarray
    :param tau_model: time grid of ``cl_model`` in convective units (model time base)
    :type tau_model: np.ndarray
    :param t_b: buffet period in [s]
    :type t_b: float
    :param tau_settle: settling discard before the analysis window in [-]
    :type tau_settle: float
    :return: best display shift in [s] (the model curve is evaluated at tau_model + shift)
    :rtype: float
    """
    n_align = int(round(N_ALIGN_TB * t_b / DT_PLOT))
    seg = slice(0, n_align)
    grid = np.arange(-0.5 * t_b, 0.5 * t_b, 0.25 * DT_PLOT)
    errs = np.array([np.mean((cfd_fluct[seg]
                              - np.interp(tau[seg] + tau_settle + d * U_INF / CHORD,
                                          tau_model, cl_model)) ** 2)
                     for d in grid])
    return float(grid[int(np.argmin(errs))])


def plot_case(c: dict, save_path: str, slidev: bool = False) -> None:
    r"""
    Plot the raw URANS record and the shifted model prediction as two stacked panels sharing
    the abscissa (one signal per panel) with the colors of the FFT_comparison figures and the
    legend above the axes.

    :param c: case bundle (``tag``, ``tau``, ``cl``, ``c_bar``, ``model``, ``y_lims``)
    :type c: dict
    :param save_path: path of the PNG export
    :type save_path: str
    :param slidev: whether to export the dark slidev variant (transparent background)
    :type slidev: bool
    :return: None
    :rtype: None
    """
    apply_style(slidev)
    # the catalogue export resolution of the extended-model family (360 dpi;
    # export_figure derives the PNG size from the figure dpi)
    plt.rcParams["figure.dpi"] = 360
    label_cfd = rf"$f_p / f_b = {c['tag']}$"
    label_model = r"$\mathrm{Stuart{-}Landau~(extended)}$"
    model_curve = c["c_bar"] + c["model"]

    fig, (ax_cfd, ax_model) = plt.subplots(2, 1, figsize=(6, 4.6), sharex=True)
    line_cfd, = ax_cfd.plot(c["tau"], c["cl"], color="C0", lw=LINE_WIDTH, label=label_cfd,
                            zorder=2)
    ax_cfd.set_ylim(*c["y_lims"])
    ax_cfd.set_ylabel(r"$c_L \quad [-]$")
    ax_cfd.tick_params(axis="x", labelbottom=False)
    line_model, = ax_model.plot(c["tau"], model_curve, color="C1", lw=LINE_WIDTH,
                                label=label_model, zorder=2)
    ax_model.set_ylim(*c["y_lims"])
    ax_model.set_xlim(c["tau"][0], c["tau"][-1])
    ax_model.set_xlabel(r"$\tau \quad [-]$")
    ax_model.set_ylabel(r"$c_L \quad [-]$")
    fig.legend(handles=[line_cfd, line_model], labels=[label_cfd, label_model],
               loc="upper center", ncols=2, framealpha=0.8)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    export_figure(save_path, slidev)
    plt.close(fig)


def prepare_case(f_p: float, tag: str, suffix: str, trajectory: dict, f_p_cfd: np.ndarray,
                 cl_all: pt.Tensor, t_cfd: np.ndarray) -> dict:
    """
    Build the case bundle: CFD record, model prediction, phase alignment and diagnostics.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :param tag: f_p / f_b label of the case
    :type tag: str
    :param suffix: file-name suffix (the FFT_comparison companion marker-convention tag)
    :type suffix: str
    :param trajectory: the loaded driven trajectory of the case
    :type trajectory: dict
    :param f_p_cfd: pitching frequencies of the stored cases in [Hz]
    :type f_p_cfd: np.ndarray
    :param cl_all: stored lift records (1 MHz) of every case
    :type cl_all: torch.Tensor
    :param t_cfd: physical time instants of the stored records in [s]
    :type t_cfd: np.ndarray
    :return: case bundle for ``plot_case`` (the y-limits are assigned in ``main``)
    :rtype: dict
    """
    t_w, cl_w = cfd_record(f_p, f_p_cfd, cl_all, t_cfd)
    tau = t_w * U_INF / CHORD
    t_b = 1.0 / F_B
    tau_settle = float(trajectory["tau_settle"])
    t_eval, cl_model = model_prediction(f_p, tau, tau_settle, trajectory)
    tau_model = t_eval * U_INF / CHORD
    c_bar = float(cl_w.mean())
    cfd_fluct = cl_w - c_bar
    shift = align_phase(cfd_fluct, tau, cl_model, tau_model, t_b, tau_settle)
    model = np.interp(tau + tau_settle + shift * U_INF / CHORD,
                      tau_model, cl_model)
    n_align = int(round(N_ALIGN_TB * t_b / DT_PLOT))
    rmse_align = float(np.sqrt(np.mean((cfd_fluct[:n_align] - model[:n_align]) ** 2)))
    rmse_full = float(np.sqrt(np.mean((cfd_fluct - model) ** 2)))
    logger.info("f_p = %g Hz (f_p / f_b = %s): shift = %+.2f ms (%+.1f deg), "
                "RMSE first %g T_b = %.4f, RMSE full window = %.4f, rms URANS = %.4f, "
                "rms model = %.4f, c_bar = %.4f", f_p, tag, shift * 1e3, shift / t_b * 360,
                N_ALIGN_TB, rmse_align, rmse_full, cfd_fluct.std(), model.std(), c_bar)
    return dict(f_p=f_p, tag=tag, suffix=suffix, tau=tau, cl=cl_w, c_bar=c_bar, model=model,
                shift=shift, rmse_full=rmse_full)


def main() -> None:
    """
    Generate the two time-domain reconstruction figures (paper PNG + PDF, slidev PNG).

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
    if args.variants == "zero_padding":
        logger.info("the driven reconstruction figures belong to the no_zero_padding "
                    "catalogue variant - nothing to render for zero_padding")
        return

    configuration = args.configuration
    out_dir = join(output_root, "synchronization_analysis_4_stuart_landau_extended",
                   configuration, "no_zero_padding")
    slidev_dir = join(out_dir, "slidev")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        for f_p, tag, _suffix in CASES:
            logger.info("would read the driven trajectory of f_p = %g Hz and the CFD record",
                        f_p)
            logger.info("would write %s", join(out_dir,
                          f"slReconstruction_pitching_fp{tag}_A{AMPLITUDE:.3f}{_suffix}.pdf"))
            logger.info("would write %s", join(out_dir,
                          f"slReconstruction_pitching_fp{tag}_A{AMPLITUDE:.3f}{_suffix}.png"))
            logger.info("would write %s", join(slidev_dir,
                          f"slReconstruction_pitching_fp{tag}_A{AMPLITUDE:.3f}{_suffix}.png"))
        return

    data = pt.load(join(data_root, CFD_CACHE_NAME), weights_only=False)[CFD_KEY]
    f_p_cfd = np.asarray(data["f_p"], dtype=float)
    t_cfd = np.asarray(data["t_inter"], dtype=float)[0].copy()

    cases = []
    for f_p, tag, suffix in CASES:
        trajectory = load_trajectory(f_p, data_root, configuration)
        logger.info("coefficients from %s: s = %.4g 1/s, tau_settle = %g tau, "
                    "F0_1 = %.4g, F1_2 = %.4g", trajectory["_path"],
                    float(trajectory["relax"]), float(trajectory["tau_settle"]),
                    float(trajectory["f0_1"]), float(trajectory["f1_2"]))
        cases.append(prepare_case(f_p, tag, suffix, trajectory, f_p_cfd,
                                  data["cl_inter"], t_cfd))

    # common y-limits of the two figures: the range of BOTH signals (URANS record and model
    # prediction) with a small margin, rounded outward to 0.01 (the model peaks may exceed the
    # URANS range and would otherwise be clipped at the panel edge)
    vals = [v for c in cases for v in (c["cl"].min(), c["cl"].max(),
                                       c["c_bar"] + c["model"].min(),
                                       c["c_bar"] + c["model"].max())]
    y_lims = (float(np.floor((min(vals) - 0.005) * 100.0) / 100.0),
              float(np.ceil((max(vals) + 0.005) * 100.0) / 100.0))
    logger.info("common y-limits from both signals: %.2f to %.2f", y_lims[0], y_lims[1])

    makedirs(slidev_dir, exist_ok=True)
    for c in cases:
        c["y_lims"] = y_lims
        name = f"slReconstruction_pitching_fp{c['tag']}_A{AMPLITUDE:.3f}{c['suffix']}"
        save_path = join(out_dir, name + ".png")
        plot_case(c, save_path, slidev=False)
        plot_case(c, join(slidev_dir, name + ".png"), slidev=True)
        logger.info("saved %s (+pdf) and the slidev variant", save_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
