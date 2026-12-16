"""
Identification map of the extended Stuart-Landau report (report fig. 2.1).

Recreates ``run/plots/report/figures/identificationMapByStep_v2.pdf`` from the
deployed CFD classification and the identification report: the URANS lock map with the cases of
every identification step circled, solid where the case determines the coefficient and dashed
where it only enters the classification loss (legend entry "L computation only"). The consistent
1:2 interval is represented by its two bound-setting cases (solid green, no dashed green rings).

The 1:1 width extremes are read from the classification table exactly as ``fit_f1_1`` does, i.e.
as the outermost locked 1:1 case per amplitude, so the orange rings track the deployed verdicts
and cannot go stale.
"""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "modeling_synchronization"))

from analyze_synchronization_stuart_landau import load_locking_table
from analyze_synchronization_stuart_landau_extended import plot_arnold_identification_map

REPORT_JSON = (ROOT / "run/plots/synchronization_analysis_4_stuart_landau_extended"
               / "resonant_balance" / "identification_report.json")
OUT = ROOT / "run/plots/report/figures/identificationMapByStep_v2.pdf"

# scan windows of the classification matches and the fixed calibration/diagnostic cases
SCAN_12 = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
SCAN_21 = (25.0, 26.0, 27.0, 28.0)
FLOOR_12 = (0.7, 6.0)  # locked case below f_b/2 that fixes the candidate-box floor
BOUNDS_21 = ((0.7, 28.0), (0.525, 28.0))  # locked lower / unlocked upper bound of the 1:2 window
CALIB_F01 = (0.35, 10.0)
CALIB_S = (0.35, 14.0)
NONRES_FP = 24.0  # representative off-resonant frequency of the F00 diagnostic


def cfd_cases(locking: dict) -> tuple[list[float], list[np.ndarray], list[np.ndarray]]:
    """
    Collect the URANS sweep into the per-amplitude arrays of the Arnold map.

    :param locking: deployed CFD classification (``load_locking_table``) keyed by (amplitude
                    string, pitching frequency)
    :type locking: dict
    :return: amplitudes in [deg], the pitching frequencies in [Hz] and the locking flags, one
             array per amplitude
    :rtype: tuple[list[float], list[np.ndarray], list[np.ndarray]]
    """
    by_amp = {}
    for (a_str, f_p), row in locking.items():
        by_amp.setdefault(round(float(a_str), 3), []).append((f_p, row["locked"]))
    amplitudes = sorted(by_amp)
    f_p_cases = [np.array([f_p for f_p, _ in sorted(by_amp[a])]) for a in amplitudes]
    sync_cases = [np.array([locked for _, locked in sorted(by_amp[a])], dtype=bool)
                  for a in amplitudes]
    return amplitudes, f_p_cases, sync_cases


def width_extremes_11(locking: dict, amplitudes: list[float]) -> set[tuple[float, float]]:
    """
    Cases of the 1:1 width identification, i.e. the lowest and highest locked 1:1 frequency of
    every amplitude (the same ``locked`` list that ``fit_f1_1`` evaluates).

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list[float]
    :return: the (amplitude in deg, f_p in Hz) cases of the 1:1 width extremes
    :rtype: set[tuple[float, float]]
    """
    extremes = set()
    for a in amplitudes:
        locked = sorted(f_p for (a_str, f_p), row in locking.items()
                        if round(float(a_str), 3) == a and row["locked"]
                        and row["branch"] == "1:1")
        if len(locked) >= 2:
            extremes |= {(a, locked[0]), (a, locked[-1])}
    return extremes


def build_sets(locking: dict, report: dict) -> dict:
    """
    Assemble the case sets of the identification map.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param report: parsed ``identification_report.json`` (inert case lists of the two matches)
    :type report: dict
    :return: the case sets consumed by ``plot_arnold_identification_map``
    :rtype: dict
    """
    amplitudes = sorted({round(float(a), 3) for a, _ in locking})
    match_12 = {(a, f_p) for a in amplitudes for f_p in SCAN_12}
    match_21_report = report["match_21"]
    if match_21_report.get("method") == "classification_match":
        match_21 = {(a, f_p) for a in amplitudes for f_p in SCAN_21}
        loss_only_21 = match_21 - set(BOUNDS_21)
    else:
        # consistent 1:2 interval: only the bound-setting locked/unlocked cases determine F2_1;
        # there is no loss-only scan, so no dashed green rings
        bindings = match_21_report.get("binding_cases",
                                       {"lower": [[0.7, 28.0]], "upper": [[0.525, 28.0]]})
        match_21 = {(float(a), float(f)) for key in ("lower", "upper")
                    for a, f in bindings[key]}
        loss_only_21 = set()
    # cases that all candidates classify identically: they enter the loss without deciding the
    # coefficient, except the interval-floor case of the 2:1 match
    loss_only_12 = ({(round(a, 3), float(f_p)) for a, f_p in report["match_12"]["inert"]}
                    - {FLOOR_12})
    return {
        "extremes11": width_extremes_11(locking, amplitudes),
        "match12": match_12,
        "match21": match_21,
        "calib_f01": {CALIB_F01},
        "calib_s": {CALIB_S},
        "nonres": {(a, NONRES_FP) for a in amplitudes},
        "loss_only_12": loss_only_12,
        "loss_only_21": loss_only_21,
        "inert": set(),
        "validation": set(),
    }


def main() -> None:
    """
    Build the identification map and place its PDF in the report figure directory.

    :return: None
    :rtype: None
    """
    locking = load_locking_table()
    report = json.loads(REPORT_JSON.read_text())
    amplitudes, f_p_cases, sync_cases = cfd_cases(locking)
    sets = build_sets(locking, report)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # the export writes the PNG and derives the PDF from its path; the report keeps the PDF only
    with TemporaryDirectory() as tmp:
        png = Path(tmp) / OUT.with_suffix(".png").name
        plot_arnold_identification_map(sets, f_p_cases, sync_cases, amplitudes, str(png),
                                       slidev=False, by_step=True)
        copyfile(png.with_suffix(".pdf"), OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
