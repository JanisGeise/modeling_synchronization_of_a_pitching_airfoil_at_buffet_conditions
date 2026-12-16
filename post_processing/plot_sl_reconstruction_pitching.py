r"""Generate the driven companions of the rung-1 figure ``slReconstruction``: the raw URANS
lift record of the two single-case FFT comparisons (the catalogue cases
``FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A0.350_fbpm2fp`` and
``..._fp1.70_A0.350``) with the extended Stuart-Landau prediction overlaid in the time domain.

The figure is the time-domain counterpart of the single-case spectral comparisons: it shows
that the identified extended model reproduces the measured pitching lift oscillation - mean
level, amplitude and the coexistence of the buffet and forced components - while the
instantaneous phase of a quasiperiodic response is only meaningful at the alignment instant
(both cases are outside the lock-in tongues, so model and URANS dephase slowly over the
record; the global agreement measure remains the spectrum, cf. the FFT_comparison figures).

Recipe (the analog of ``plot_sl_reconstruction.py``, the preserved generator of the rung-1
figure, with the driven model instead of the identified single-frequency sinusoid):

- the raw lift record of the stored analysis window (``CFD_PT``, :math:`\tau \in [150, 678]`,
  decimated to the 5 kHz classification rate), plotted as the gray line;
- the prediction :math:`c_L = \bar c_L + \operatorname{Re} z(t)`: the extended oscillator
  (``ext.solve_case`` with the identified coefficients CSV) integrated from the unforced limit
  cycle :math:`z(0) = \sqrt{\lambda}` with the drive switching on at :math:`t = 0`, evaluated
  on the 5 kHz grid (the solver controls its own internal steps; the sampling rate only sets
  the output grid).  The analysis window is mapped as :math:`\tau_\mathrm{model} =
  \tau_\mathrm{cfd} + \tau_\mathrm{settle}` - the model discards its own drive-on transient
  before the window opens, exactly as in the spectral pipeline; :math:`\bar c_L` is the mean of
  the URANS window (the model carries the fluctuation only);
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
``no_zero_padding/slReconstruction_pitching_fp1.70_A0.350.{png,pdf}`` plus the slidev variants
in ``slidev_no_zero_padding/``.  The coefficients and the output directories come from
``ext.SAVE_DIR`` / ``ext.FIG_DIR_NOPAD`` at call time, so the script serves the deployed
catalogue (resonant-balance values) and the s-growth study (growth-regime values, via the
redirecting wrapper) alike.
"""
import sys
import numpy as np
import torch as pt
import matplotlib.pyplot as plt

from csv import DictReader
from os.path import join, dirname, abspath

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau as sl
import analyze_synchronization_stuart_landau_extended as ext

AMPLITUDE = 0.35  # deg, A_p / alpha_0 = 0.1 (the amplitude of both FFT_comparison cases)
DT_PLOT = 2e-4    # s, the 5 kHz classification rate of the displayed signals
N_ALIGN_TB = 10   # phase-alignment window in buffet periods
LINE_WIDTH = 1.4

# the two cases of the single-case FFT comparisons: (f_p in Hz, f_p / f_b tag, name suffix)
CASES = [(4.0, "0.27", "_fbpm2fp"), (25.0, "1.70", "")]


def load_coefficients() -> dict:
    """
    Read the identified coefficients (the deployed catalogue or the redirecting study copy).

    :return: coefficients keyed by symbol (incl. ``tau_settle``)
    :rtype: dict
    """
    return {row["symbol"]: float(row["value"])
            for row in DictReader(open(join(ext.SAVE_DIR, "identified_coefficients.csv")))}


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
    return (t_cfd[::sl.DECIMATION].copy(),
            np.asarray(cl_all[i], dtype=float)[::sl.DECIMATION].copy())


def model_prediction(f_p: float, tau: np.ndarray, tau_settle: float, coef: dict) -> tuple:
    r"""
    Extended-model fluctuation integrated over the settling, the CFD-length window and the
    shift margin.

    The oscillator starts on the unforced limit cycle :math:`z(0) = \sqrt{\lambda}` with the
    drive switching on at :math:`t = 0` and is integrated to
    :math:`\tau_\mathrm{model} = \tau_\mathrm{cfd, end} + \tau_\mathrm{settle} + T_b / 2`
    (the extra half buffet period covers positive display shifts), evaluated on the 5 kHz grid.
    The analysis window corresponds to :math:`\tau_\mathrm{model} = \tau_\mathrm{cfd} +
    \tau_\mathrm{settle}`.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :param tau: convective-time grid of the CFD window in [-]
    :type tau: np.ndarray
    :param tau_settle: settling discard before the analysis window in [-]
    :type tau_settle: float
    :param coef: identified coefficients keyed by symbol
    :type coef: dict
    :return: evaluation instants in [s] and the model fluctuation Re z on them
    :rtype: tuple
    """
    t_end = ((tau[-1] + tau_settle) * sl.CHORD / sl.U_INF) + 0.5 / ext.F_B
    t_eval = np.arange(0.0, t_end + 0.5 * DT_PLOT, DT_PLOT)
    cl_model = ext.solve_case(f_p, t_eval, coef["lambda"], coef["omega"], coef["beta"],
                              coef["F1_1"], coef["F1_2"], coef["F0_1"], coef["F2_1"],
                              coef["F0_0"], coef["s"], AMPLITUDE)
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
                              - np.interp(tau[seg] + tau_settle + d * sl.U_INF / sl.CHORD,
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
    ext.apply_style(slidev)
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
    ext.export_figure(save_path, slidev)
    plt.close(fig)


def prepare_case(f_p: float, tag: str, suffix: str, coef: dict, f_p_cfd: np.ndarray,
                 cl_all: pt.Tensor, t_cfd: np.ndarray) -> dict:
    """
    Build the case bundle: CFD record, model prediction, phase alignment and diagnostics.

    :param f_p: pitching frequency in [Hz]
    :type f_p: float
    :param tag: f_p / f_b label of the case
    :type tag: str
    :param suffix: file-name suffix (the FFT_comparison companion marker-convention tag)
    :type suffix: str
    :param coef: identified coefficients keyed by symbol
    :type coef: dict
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
    tau = t_w * sl.U_INF / sl.CHORD
    t_b = 1.0 / ext.F_B
    t_eval, cl_model = model_prediction(f_p, tau, coef["tau_settle"], coef)
    tau_model = t_eval * sl.U_INF / sl.CHORD
    c_bar = float(cl_w.mean())
    cfd_fluct = cl_w - c_bar
    shift = align_phase(cfd_fluct, tau, cl_model, tau_model, t_b, coef["tau_settle"])
    model = np.interp(tau + coef["tau_settle"] + shift * sl.U_INF / sl.CHORD,
                      tau_model, cl_model)
    n_align = int(round(N_ALIGN_TB * t_b / DT_PLOT))
    rmse_align = float(np.sqrt(np.mean((cfd_fluct[:n_align] - model[:n_align]) ** 2)))
    rmse_full = float(np.sqrt(np.mean((cfd_fluct - model) ** 2)))
    print(f"f_p = {f_p} Hz (f_p / f_b = {tag}): shift = {shift * 1e3:+.2f} ms "
          f"({shift / t_b * 360:+.1f} deg), RMSE first {N_ALIGN_TB:g} T_b = {rmse_align:.4f}, "
          f"RMSE full window = {rmse_full:.4f}, rms URANS = {cfd_fluct.std():.4f}, "
          f"rms model = {model.std():.4f}, c_bar = {c_bar:.4f}")
    return dict(f_p=f_p, tag=tag, suffix=suffix, tau=tau, cl=cl_w, c_bar=c_bar, model=model,
                shift=shift, rmse_full=rmse_full)


def main() -> None:
    """
    Generate the two time-domain reconstruction figures (paper PNG + PDF, slidev PNG).

    :return: None
    :rtype: None
    """
    coef = load_coefficients()
    print(f"coefficients from {join(ext.SAVE_DIR, 'identified_coefficients.csv')}: "
          f"s = {coef['s']:.4g} 1/s, tau_settle = {coef['tau_settle']:g} tau, "
          f"F0_1 = {coef['F0_1']:.4g}, F1_2 = {coef['F1_2']:.4g}")
    data = pt.load(ext.CFD_PT, weights_only=False)[sl.CFD_KEY]
    f_p_cfd = np.asarray(data["f_p"], dtype=float)
    t_cfd = np.asarray(data["t_inter"], dtype=float)[0].copy()

    cases = [prepare_case(f_p, tag, suffix, coef, f_p_cfd, data["cl_inter"], t_cfd)
             for f_p, tag, suffix in CASES]

    # common y-limits of the two figures: the range of BOTH signals (URANS record and model
    # prediction) with a small margin, rounded outward to 0.01 (the model peaks may exceed the
    # URANS range and would otherwise be clipped at the panel edge)
    vals = [v for c in cases for v in (c["cl"].min(), c["cl"].max(),
                                       c["c_bar"] + c["model"].min(),
                                       c["c_bar"] + c["model"].max())]
    y_lims = (float(np.floor((min(vals) - 0.005) * 100.0) / 100.0),
              float(np.ceil((max(vals) + 0.005) * 100.0) / 100.0))
    print(f"common y-limits from both signals: {y_lims[0]:.2f} to {y_lims[1]:.2f}")

    for c in cases:
        c["y_lims"] = y_lims
        name = f"slReconstruction_pitching_fp{c['tag']}_A{AMPLITUDE:.3f}{c['suffix']}"
        save_path = join(ext.FIG_DIR_NOPAD, name + ".png")
        plot_case(c, save_path, slidev=False)
        plot_case(c, join(ext.SLIDEV_DIR_NOPAD, name + ".png"), slidev=True)
        print(f"saved {save_path} (+pdf) and the slidev variant")


if __name__ == "__main__":
    main()
