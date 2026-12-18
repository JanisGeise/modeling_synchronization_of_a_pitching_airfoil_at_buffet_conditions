"""The Arnold-tongue comparison figures of the prominence/peak-height sensitivity study of
the spectral-peak locking classification:

- ``prominence_sensitivity_arnold_multiples.{png,pdf}`` - one panel per threshold setting:
  the reclassified URANS lock markers of that setting with its analytic lock-in wedges
  (the tongue slopes from the setting's re-identified drive coefficients; the deployed
  coefficients apply where the verdicts do not change).
- ``prominence_sensitivity_arnold_overlay.{png,pdf}`` - the distinct analytic wedge sets of
  the threshold settings overlaid on the deployed URANS lock map.

The figures are rendered from the persisted sensitivity outputs under
``<output-root>/urans_locking_classification/prominence_sensitivity/``:
``prominence_sensitivity.json`` (the per-setting counts and re-identified coefficients),
``cases_peak<peak_frac>_prom<prom_frac>.csv`` (the per-case classification tables) and the
unforced parameters (``lambda`` and ``beta``) from the identified-coefficients CSV of the
resonant-balance configuration under the data root. The wedge slopes follow the shared
``tongue_slopes`` width relations (Herrmann et al. (2020), Eqs. (7) and (8)); the markers
use the shared Arnold-tongue renderer.

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, plus ``--dry-run``
(``DRY_RUN=1`` compatibility). A redirected run refuses to write anywhere under the
deployed ``run/plots/`` tree. Missing sensitivity outputs skip the figures with a warning.
"""
import json
import logging
import sys

import numpy as np
import matplotlib.pyplot as plt
from csv import DictReader
from matplotlib.lines import Line2D

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from os.path import abspath, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
POST_DIR = join(ROOT, "post_processing")
for path in (POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from figure_style import (apply_style, draw_arnold_tongue, export_figure, tongue_slopes)
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              load_coefficients, resolve_root)

from constants import ALPHA0_DEG, F_B

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = join("urans_locking_classification", "prominence_sensitivity")
COEFF_CSV_SUBPATH = join("model_derived", "identified_coefficients", "resonant_balance.csv")
STEM_MULTIPLES = "prominence_sensitivity_arnold_multiples"
STEM_OVERLAY = "prominence_sensitivity_arnold_overlay"

YLIM = 0.3
N_WEDGE_SAMPLES = 200
MULTIPLES_MARKERSIZE = 14.0
OVERLAY_MARKERSIZE = 32.0
N_COLS = 3

# the tongue centers in [Hz] and their slope keys: 1:1 at f_b, 2:1 at f_b/2, 1:2 at 2 f_b
TONGUES = (("1:1", F_B, "1:1"), ("2:1", F_B / 2.0, "2:1"), ("1:2", 2.0 * F_B, "1:2"))

# the line style of each changed-setting coefficient set in the overlay (the deployed set
# is solid black with a light fill): (linestyle, color, linewidth, alpha, fill_alpha,
# zorder)
OVERLAY_STYLES = {
    (0.05, 0.05): (":", "0.4", 1.6, 0.9, 0.0, 4),
    (0.05, 0.1): ("--", "tab:blue", 1.6, 0.9, 0.0, 3),
    (0.05, 0.2): ("-.", "tab:orange", 1.8, 0.9, 0.0, 3),
    (0.02, 0.02): ((0, (3, 1, 1, 1)), "tab:red", 1.6, 0.9, 0.0, 3),
    (0.1, 0.02): ((0, (5, 1)), "tab:purple", 1.6, 0.9, 0.0, 2),
    (0.1, 0.1): ((0, (1, 1)), "tab:green", 1.6, 0.9, 0.0, 2),
}
OVERLAY_DEFAULT_STYLE = ("--", "tab:brown", 1.4, 0.8, 0.0, 1)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Render the prominence-sensitivity Arnold tongue "
                                        "comparison figures.")
    parser.add_argument("--output-root", default=None,
                        help="output root of the sensitivity study and figures (default: the "
                             "deployed run/plots; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the identified-coefficients CSV (default: the "
                             "deployed run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without "
                             "reading, computing or writing anything")
    return parser.parse_args()


def load_case_rows(csv_path: str) -> list[dict]:
    """
    Read one per-setting classification table.

    :param csv_path: the path of a ``cases_peak*_prom*.csv`` table
    :type csv_path: str
    :return: the rows of the table
    :rtype: list[dict]
    """
    with open(csv_path, newline="") as f_stream:
        return list(DictReader(f_stream))


def collect_cases(rows: list[dict]) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """
    Convert the per-case rows of one setting into the amplitude-grouped arrays of the
    Arnold-tongue renderer.

    :param rows: the per-case rows of a classification table
    :type rows: list[dict]
    :return: the pitching frequencies in [Hz], the locking flags and the amplitudes in [deg],
             one array/value per amplitude
    :rtype: tuple
    """
    amps = sorted({float(row["amp_deg"]) for row in rows})
    f_p_cases, sync_cases, amplitudes = [], [], []
    for amp in amps:
        sub = sorted((row for row in rows if abs(float(row["amp_deg"]) - amp) < 1e-9),
                     key=lambda row: float(row["f_p_Hz"]))
        f_p_cases.append(np.array([float(row["f_p_Hz"]) for row in sub], dtype=float))
        sync_cases.append(np.array(
            [str(row["locked"]).strip().lower() == "true" for row in sub], dtype=bool))
        amplitudes.append(amp)
    return f_p_cases, sync_cases, amplitudes


def setting_coefficients(setting: dict, deployed: dict) -> tuple[float, float, float]:
    """
    Resolve the drive coefficients (F1_1, F1_2, F2_1) of one threshold setting: the
    re-identified values where the verdicts change, otherwise the deployed values.

    :param setting: the sensitivity-summary entry of the setting
    :type setting: dict
    :param deployed: the deployed reference entry of the sensitivity summary
    :type deployed: dict
    :return: the direct-drive first- and second-harmonic coefficients and the
             conjugate/parametric coupling coefficient in [1/(s deg)]
    :rtype: tuple[float, float, float]
    """
    ident = setting.get("identification")
    if isinstance(ident, dict):
        return ident["F1_1"], ident["F1_2"], ident["F2_1"]
    return deployed["F1_1"], deployed["F1_2"], deployed["F2_1"]


def load_settings(sens_dir: str, sensitivity: dict) -> tuple[list[dict], list[str]]:
    """
    Load the per-setting case tables of the sensitivity summary.

    :param sens_dir: the prominence-sensitivity output directory
    :type sens_dir: str
    :param sensitivity: the parsed ``prominence_sensitivity.json``
    :type sensitivity: dict
    :return: the setting entries with their loaded rows (``rows`` is None when the table is
             missing) and the missing table paths
    :rtype: tuple
    """
    settings, missing = [], []
    for entry in sensitivity["settings"]:
        peak_frac, prom_frac = float(entry["peak_frac"]), float(entry["prom_frac"])
        tag = f"peak{peak_frac:g}_prom{prom_frac:g}"
        csv_path = join(sens_dir, f"cases_{tag}.csv")
        rows = load_case_rows(csv_path) if exists(csv_path) else None
        if rows is None:
            missing.append(csv_path)
        settings.append({"entry": entry, "peak_frac": peak_frac, "prom_frac": prom_frac,
                         "tag": tag, "rows": rows})
    return settings, missing


def draw_tongues(ax: plt.Axes, slopes: dict, color: str = "black",
                 linestyle="solid", linewidth: float = 1.2, alpha: float = 0.9,
                 fill_alpha: float = 0.07, label: str | None = None,
                 zorder: float = 1.0) -> None:
    """
    Draw the three analytic lock-in wedges (1:1, 2:1, 1:2) of one coefficient set beneath
    the markers.

    :param ax: axes to draw on
    :type ax: plt.Axes
    :param slopes: the tongue slopes in [Hz/deg] with the keys "1:1", "2:1" and "1:2"
    :type slopes: dict
    :param color: color of the wedge lines and fill
    :type color: str
    :param linestyle: line style of the wedge flanks
    :type linestyle: str | tuple
    :param linewidth: line width of the wedge flanks
    :type linewidth: float
    :param alpha: opacity of the wedge flanks
    :type alpha: float
    :param fill_alpha: opacity of the shaded interior (0 disables the fill)
    :type fill_alpha: float
    :param label: legend label attached to the first flank of the 1:1 tongue
    :type label: str | None
    :param zorder: z-order of the wedge artists
    :type zorder: float
    :return: None
    :rtype: None
    """
    a_deg = np.linspace(0.0, YLIM * ALPHA0_DEG, N_WEDGE_SAMPLES)
    y = a_deg / ALPHA0_DEG
    for index, (name, center, key) in enumerate(TONGUES):
        slope = slopes[key]
        x_lo = (center - slope * a_deg) / F_B
        x_hi = (center + slope * a_deg) / F_B
        if fill_alpha > 0.0:
            ax.fill_betweenx(y, x_lo, x_hi, color=color, alpha=fill_alpha, linewidth=0.0,
                             zorder=zorder)
        wedge_label = label if index == 0 else None
        ax.plot(x_lo, y, color=color, linestyle=linestyle, linewidth=linewidth,
                alpha=alpha, label=wedge_label, zorder=zorder + 0.1)
        ax.plot(x_hi, y, color=color, linestyle=linestyle, linewidth=linewidth,
                alpha=alpha, zorder=zorder + 0.1)


def overlay_entries(settings: list[dict], deployed: dict) -> list[dict]:
    """
    Build the distinct coefficient sets of the overlay figure in first-seen order: the
    deployed set first, then every threshold setting whose re-identified coefficients differ.

    :param settings: the loaded sensitivity settings
    :type settings: list[dict]
    :param deployed: the deployed reference entry of the sensitivity summary
    :type deployed: dict
    :return: the coefficient-set entries with label, coefficients and style
    :rtype: list[dict]
    """
    seen = set()
    entries = []

    def add(label, f1_1, f1_2, f2_1, linestyle, color, linewidth, alpha, fill_alpha, zorder):
        key = (round(f1_1, 5), round(f1_2, 5), round(f2_1, 5))
        if key in seen:
            return
        seen.add(key)
        entries.append({"label": label, "F1_1": f1_1, "F1_2": f1_2, "F2_1": f2_1,
                        "linestyle": linestyle, "color": color, "linewidth": linewidth,
                        "alpha": alpha, "fill_alpha": fill_alpha, "zorder": zorder})

    dep_label = f"deployed ({deployed['peak_frac']:g}/{deployed['prom_frac']:g})"
    add(dep_label, deployed["F1_1"], deployed["F1_2"], deployed["F2_1"],
        "-", "k", 2.2, 0.95, 0.05, 5)
    for setting in settings:
        ident = setting["entry"].get("identification")
        if not isinstance(ident, dict):
            continue
        key = (setting["peak_frac"], setting["prom_frac"])
        style = OVERLAY_STYLES.get(key, OVERLAY_DEFAULT_STYLE)
        label = f"peak {setting['peak_frac']:g} / prom {setting['prom_frac']:g}"
        add(label, ident["F1_1"], ident["F1_2"], ident["F2_1"], *style)
    return entries


def render_multiples(settings: list[dict], deployed: dict, lam: float, beta: float,
                     save_path: str) -> None:
    """
    Render the small-multiples figure: one panel per threshold setting with that setting's
    analytic wedges and reclassified URANS markers.

    :param settings: the loaded sensitivity settings
    :type settings: list[dict]
    :param deployed: the deployed reference entry of the sensitivity summary
    :type deployed: dict
    :param lam: the identified unforced squared limit-cycle radius
    :type lam: float
    :param beta: the identified non-isochronicity ratio
    :type beta: float
    :param save_path: the PNG export path (the PDF path replaces the suffix)
    :type save_path: str
    :return: None
    :rtype: None
    """
    apply_style(False)
    n = len(settings)
    nrows = int(np.ceil(n / N_COLS))
    fig, axes = plt.subplots(nrows, N_COLS, figsize=(13.5, 3.4 * nrows),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, setting in zip(axes, settings):
        f1_1, f1_2, f2_1 = setting_coefficients(setting["entry"], deployed)
        slopes = tongue_slopes(f1_1, f1_2, f2_1, lam, beta)
        draw_tongues(ax, slopes, color="k", linestyle="-", linewidth=1.2, alpha=0.9,
                     fill_alpha=0.07, zorder=1.0)
        f_p_cases, sync_cases, amplitudes = collect_cases(setting["rows"])
        draw_arnold_tongue(ax, f_p_cases, sync_cases, amplitudes, label=False,
                           markersize=MULTIPLES_MARKERSIZE, ylim=YLIM, zorder=3.0)
        entry = setting["entry"]
        is_deployed = (setting["peak_frac"] == deployed["peak_frac"]
                       and setting["prom_frac"] == deployed["prom_frac"])
        title = (f"peak={setting['peak_frac']:g}, prom={setting['prom_frac']:g}"
                 + (" (deployed)" if is_deployed else ""))
        title += (f"\nlocked={entry['n_locked']}, changed={entry['n_changed']}"
                  f"; F11={f1_1:.2f} F12={f1_2:.2f} F21={f2_1:.3f}")
        ax.set_title(title, fontsize=9.0, pad=5)
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.0, YLIM)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.label_outer()
    for ax in axes[n:]:
        ax.axis("off")
    handles = [
        Line2D([], [], marker="o", color="C0", linestyle="none",
               label=r"$\mathrm{synchronization}$"),
        Line2D([], [], marker="x", color="red", linestyle="none",
               label=r"$\mathrm{no~synchronization}$"),
        Line2D([], [], color="k", linewidth=1.2, label="analytic tongue (this setting)"),
    ]
    fig.supxlabel(r"$f_p \, / \, f_b \quad [-]$")
    fig.supylabel(r"$A_p \, / \, \alpha_0 \quad [-]$")
    fig.legend(handles=handles, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.995),
               fontsize=9, handlelength=2.4, columnspacing=1.4)
    fig.tight_layout(rect=[0.03, 0.02, 1.0, 0.95])
    export_figure(save_path, slidev=False)
    plt.close(fig)


def render_overlay(settings: list[dict], deployed: dict, lam: float, beta: float,
                   save_path: str) -> None:
    """
    Render the overlay figure: the distinct analytic wedge sets of the threshold settings
    over the deployed URANS lock markers.

    :param settings: the loaded sensitivity settings
    :type settings: list[dict]
    :param deployed: the deployed reference entry of the sensitivity summary
    :type deployed: dict
    :param lam: the identified unforced squared limit-cycle radius
    :type lam: float
    :param beta: the identified non-isochronicity ratio
    :type beta: float
    :param save_path: the PNG export path (the PDF path replaces the suffix)
    :type save_path: str
    :return: None
    :rtype: None
    """
    apply_style(False)
    dep_tag = f"peak{deployed['peak_frac']:g}_prom{deployed['prom_frac']:g}"
    dep_rows = next(setting["rows"] for setting in settings
                    if setting["tag"] == dep_tag)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    entries = overlay_entries(settings, deployed)
    for entry in entries:
        slopes = tongue_slopes(entry["F1_1"], entry["F1_2"], entry["F2_1"], lam, beta)
        draw_tongues(ax, slopes, color=entry["color"], linestyle=entry["linestyle"],
                     linewidth=entry["linewidth"], alpha=entry["alpha"],
                     fill_alpha=entry["fill_alpha"], label=entry["label"],
                     zorder=entry["zorder"])
    f_p_cases, sync_cases, amplitudes = collect_cases(dep_rows)
    draw_arnold_tongue(ax, f_p_cases, sync_cases, amplitudes, label=True,
                       markersize=OVERLAY_MARKERSIZE, ylim=YLIM, zorder=6.0)
    ax.set_xlim(0.2, 2.0)
    ax.set_ylim(0.0, YLIM)
    ax.set_title("Prominence/height sensitivity: analytic tongues (distinct coefficient "
                 "sets) over deployed CFD classification")
    handles, labels = ax.get_legend_handles_labels()
    legend_handles = [
        Line2D([], [], color=handle.get_color(), linestyle=handle.get_linestyle(),
               linewidth=max(handle.get_linewidth() * 1.4, 2.4), label=label)
        if isinstance(handle, Line2D) else handle
        for handle, label in zip(handles, labels)
    ]
    fig.tight_layout(rect=[0.02, 0.18, 1.0, 1.0])
    fig.legend(legend_handles, labels, loc="lower center", ncols=3, fontsize=9.5,
               handlelength=2.8, columnspacing=1.6)
    export_figure(save_path, slidev=False)
    plt.close(fig)


def main() -> None:
    """
    Resolve the roots, load the persisted sensitivity outputs and export the two comparison
    figures, or log the plan in the dry run. Missing inputs skip the figures with a warning.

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

    sens_dir = join(output_root, OUTPUT_SUBDIR)
    sens_json = join(sens_dir, "prominence_sensitivity.json")
    coeff_csv = join(data_root, COEFF_CSV_SUBPATH)

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(sens_json):
            logger.warning("the sensitivity summary %s does not exist - the figures would "
                           "be skipped", sens_json)
        else:
            logger.info("would read %s", sens_json)
        if not exists(coeff_csv):
            logger.warning("the coefficients CSV %s does not exist - the figures would "
                           "be skipped", coeff_csv)
        else:
            logger.info("would read %s", coeff_csv)
        logger.info("would write %s", join(sens_dir, STEM_MULTIPLES + ".pdf"))
        logger.info("would write %s", join(sens_dir, STEM_MULTIPLES + ".png"))
        logger.info("would write %s", join(sens_dir, STEM_OVERLAY + ".pdf"))
        logger.info("would write %s", join(sens_dir, STEM_OVERLAY + ".png"))
        return

    if not exists(sens_json):
        logger.warning("the sensitivity summary %s does not exist - the comparison figures "
                       "are skipped", sens_json)
        return
    if not exists(coeff_csv):
        logger.warning("the coefficients CSV %s does not exist - the comparison figures "
                       "are skipped", coeff_csv)
        return

    with open(sens_json) as f_stream:
        sensitivity = json.load(f_stream)
    coefficients = load_coefficients(coeff_csv)
    lam, beta = coefficients["lambda"], coefficients["beta"]
    deployed = sensitivity["deployed"]
    settings, missing = load_settings(sens_dir, sensitivity)
    if missing or not settings:
        logger.warning("the setting case tables are incomplete (%s) - the comparison figures "
                       "are skipped", ", ".join(missing) if missing else "no settings")
        return

    makedirs(sens_dir, exist_ok=True)
    render_multiples(settings, deployed, lam, beta,
                     join(sens_dir, STEM_MULTIPLES + ".png"))
    logger.info("saved %s.{pdf,png} to %s", STEM_MULTIPLES, sens_dir)
    render_overlay(settings, deployed, lam, beta, join(sens_dir, STEM_OVERLAY + ".png"))
    logger.info("saved %s.{pdf,png} to %s", STEM_OVERLAY, sens_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
