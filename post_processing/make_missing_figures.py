r"""Complete the s-growth study's figure inventory (the plots still missing after the two
recovery scripts): the full per-amplitude waterfall/comparison sets (padded + no-padding,
paper + slidev) for the swept amplitudes, the response-surface comparison, the Arnold tongue
figures, the Herrmann mean-response comparisons (incl. the no-lines variant), the
model-hierarchy ladder figure, the A0.350 extrapolation v2 variant, the CFD-overlay Arnold
tongue (the preprint's Fig. 9 layout, rendered here by the local
``plot_arnold_tongue_analytic_cfd`` wrapper around ``ext.plot_arnold_tongue``) and the
identification maps with the growth-route convention in the
directories that still hold the interrupted run's stale versions.

The five CFD-amplitude sweeps resume from merged resume caches built from THIS study's npz
files (no re-integration); the three extrapolated amplitudes integrate fresh with the
growth value of s (~20 min each).  Every output stays inside this study directory; the
deployed plots, tables and the preprint are never touched.  Paper figures already present
from the approved recovery runs are skipped; the stale identification maps are overwritten
deliberately (the slidev/no-padding copies still carry the pre-correction ring convention).

By default the three extrapolated amplitudes (A1.050/A1.225/A1.400) are SKIPPED (no npz
exists with the growth value of s, so they would integrate fresh for ~20 min each; the
figures that need them - the A1.* waterfall sets, ``response_surface_model`` and
``Arnold_tongue_model`` - are left out accordingly).  Set ``WITH_EXTRAPOLATED=1`` for the
complete eight-amplitude inventory including those figures.

Run from the project root:

    pitching_venv/bin/python post_processing/make_missing_figures.py

DRY_RUN=1 lists everything that WOULD be rendered without writing a single file.
"""
import os
import sys
import csv
import json
import inspect
import shutil
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "run", "plots",
                     "synchronization_analysis_4_stuart_landau_extended", "s_growth_study")
MODEL_DIR = os.path.join(ROOT, "modeling_synchronization")
POST_DIR = os.path.join(ROOT, "post_processing")
DRY_RUN = os.environ.get("DRY_RUN", "") == "1"
# the extrapolated amplitudes have no npz with the growth value of s: including them costs
# three fresh integrations (~20 min each); the figures needing them are skipped by default
WITH_EXTRAPOLATED = os.environ.get("WITH_EXTRAPOLATED", "") == "1"

for _d in (POST_DIR, MODEL_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import analyze_synchronization_stuart_landau_extended as ext  # noqa: E402
from analyze_synchronization_stuart_landau import (  # noqa: E402
    AMPLITUDES, F_B, U_INF, CHORD, DT, TSTAR_START, TSTAR_END, TSTAR_CFD_END,
    load_locking_table)

# redirect every output directory into the study BEFORE importing the plot modules whose
# constants bind at import time (the ladder and the extrapolation-v2 scripts)
ext.SAVE_DIR = STUDY
ext.MODEL_TAG = "s_growth"
ext.FIG_DIR_PADDLED = os.path.join(STUDY, "zero_padding")
ext.FIG_DIR_NOPAD = os.path.join(STUDY, "no_zero_padding")
ext.SLIDEV_DIR = os.path.join(STUDY, "slidev")
ext.SLIDEV_DIR_NOPAD = os.path.join(STUDY, "slidev_no_zero_padding")
FIG = ext.FIG_DIR_PADDLED
NOPAD = ext.FIG_DIR_NOPAD
for d in (FIG, NOPAD, ext.SLIDEV_DIR, ext.SLIDEV_DIR_NOPAD,
          os.path.join(FIG, "extrapolation"), os.path.join(NOPAD, "extrapolation")):
    os.makedirs(d, exist_ok=True)

# now the dependent plot modules (their output paths bind to the redirected directories)
import plot_ladder_mean_response as ladder  # noqa: E402
import plot_extrapolation_a0350_v2 as extrap_v2  # noqa: E402
import plot_mean_amplitude_response_v2 as amp_v2  # noqa: E402

ladder.SINGLE_HARMONIC_NPZ = os.path.join(
    ext.DATA_DIR, "spectra_model_single_harmonic_A0.875_scaled.npz")
ladder.EXTENDED_NPZ = os.path.join(
    ext.DATA_DIR, f"spectra_model_{ext.MODEL_TAG}_A0.875_scaled.npz")
ladder.OUT_DIRS = [FIG, NOPAD]   # the deployed report/figures copy is NOT written

# the identification map with the growth-route legend (one column fewer: no red ring)
_src = inspect.getsource(ext.plot_arnold_identification_map)
assert "ncols=5" in _src
exec(compile(_src.replace("ncols=5", "ncols=4"), "<s_growth_map_ncols4>", "exec"), ext.__dict__)

RENDERED = []   # (path, kind) manifest, filled by render(); printed by main()


def render(path: str, kind: str, skip_existing: bool = False, func=None) -> None:
    """Render one figure through the pipeline's export helper (or record it in the dry run).

    :param path: target PNG path (the paper PDF twin is derived by export_figure)
    :type path: str
    :param kind: short figure-family tag for the run log
    :type kind: str
    :param skip_existing: skip silently when the PNG already exists (approved paper figures)
    :type skip_existing: bool
    :param func: callable taking the PNG path and rendering the figure
    :type func: collections.abc.Callible
    :return: None
    :rtype: None
    """
    if DRY_RUN:
        exists = os.path.exists(path)
        RENDERED.append((path, kind + (" [exists]" if exists else "")))
        return
    if skip_existing and os.path.exists(path):
        print(f"  skip (exists): {os.path.relpath(path, STUDY)}")
        return
    func(path)
    RENDERED.append((path, kind))


def load_study_coefficients() -> dict:
    """The study's identified coefficients: the exact floats from the sweep npz parameter
    keys (guaranteeing the resume check passes) cross-checked against the CSV record.

    :return: coefficient dict (lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0, relax,
             e_ref_density, tau_settle)
    :rtype: dict
    """
    zp = np.load(os.path.join(
        ext.DATA_DIR, f"spectra_model_{ext.MODEL_TAG}_padding_A0.350_scaled.npz"))
    coeffs = {k: float(zp[k]) for k in ("lam", "omega", "beta", "f1_1", "f1_2", "f0_1",
                                        "f2_1", "f0_0", "relax", "e_ref_density")}
    with open(os.path.join(STUDY, "identified_coefficients.csv")) as f:
        recorded = {row["symbol"]: float(row["value"]) for row in csv.DictReader(f)}
    pairs = [("lam", "lambda"), ("omega", "omega"), ("beta", "beta"), ("f1_1", "F1_1"),
             ("f1_2", "F1_2"), ("f0_1", "F0_1"), ("f2_1", "F2_1"), ("f0_0", "F0_0"),
             ("relax", "s")]
    for key, symbol in pairs:
        assert np.isclose(coeffs[key], recorded[symbol], rtol=1e-5), \
            f"npz/{symbol} = {coeffs[key]:.6g} disagrees with the CSV {recorded[symbol]:.6g}"
    coeffs["tau_settle"] = int(np.ceil(
        6.0 / (2.0 * coeffs["relax"] * coeffs["lam"]) * U_INF / CHORD))
    assert coeffs["tau_settle"] == int(recorded["tau_settle"]), \
        f"re-derived tau_settle {coeffs['tau_settle']} != recorded {int(recorded['tau_settle'])}"
    return coeffs


def build_resume_caches(coeffs: dict) -> None:
    """Merge the study's padded and no-padding sweep npz files into full resume caches in the
    study root (the padded npz lacks the nopad spectra keys and tau_settle, so the plain
    copies never satisfied the resume check and every recovery sweep re-integrated).

    :param coeffs: the study coefficients (tau_settle enters the cache)
    :type coeffs: dict
    :return: None
    :rtype: None
    """
    for a_str in AMPLITUDES:
        stem = f"spectra_model_{ext.MODEL_TAG}_padding_A{float(a_str):.3f}"
        zp = np.load(os.path.join(ext.DATA_DIR, stem + "_scaled.npz"))
        nopad = np.load(os.path.join(ext.DATA_DIR, stem + "_no_zero_padding.npz"))
        for key in ("lam", "relax"):
            assert np.isclose(float(zp[key]), float(nopad[key]), rtol=1e-9), \
                f"{stem}: padded/nopad {key} mismatch"
        data = {k: zp[k] for k in zp.files}
        data["f_cl_nopad_ext"] = nopad["f_cl"]
        data["f_cl_nopad_cfd"] = nopad["f_cl_cfd"]
        data["a_cl_nopad_extended"] = nopad["a_cl_extended"]
        data["a_cl_nopad_cfd_length"] = nopad["a_cl_cfd_length"]
        data["tau_settle"] = np.array(coeffs["tau_settle"])
        merged = os.path.join(
            ext.DATA_DIR, f"spectra_model_{ext.MODEL_TAG}_A{float(a_str):.3f}_scaled.npz")
        if not DRY_RUN and not os.path.exists(merged):
            np.savez(merged, **data)
        RENDERED.append((merged, "resume cache"))


def plot_arnold_tongue_analytic_cfd(cfd_f_p_cases: list, cfd_sync_cases: list,
                                    amplitudes: list, slopes: dict, save_path: str) -> None:
    """The CFD-overlay Arnold tongue figure (the preprint's Fig. 9, deployed as
    ``Arnold_tongue_analytic_CFD``): a thin wrapper around the pipeline's own
    ``plot_arnold_tongue`` (the deployed layout: figsize (6, 1.9), wedge fills alpha 0.3 with
    0.8/0.6 flank lines beneath the markers, the dynamic legend-bbox top margin) with the
    CFD classification as the cases and the analytic tongue slopes overlaid.

    :param cfd_f_p_cases: CFD pitching frequencies of every amplitude in [Hz]
    :type cfd_f_p_cases: list
    :param cfd_sync_cases: CFD locking flags of every amplitude
    :type cfd_sync_cases: list
    :param amplitudes: pitching amplitudes in [deg]
    :type amplitudes: list
    :param slopes: tongue slopes in [Hz/deg] with the keys "1:1", "2:1" and "1:2"
    :type slopes: dict
    :param save_path: path to save the figure to (PNG; export_figure adds the PDF twin)
    :type save_path: str
    :return: None
    :rtype: None
    """
    ext.plot_arnold_tongue(cfd_f_p_cases, cfd_sync_cases, amplitudes, save_path,
                           markersize=25.0, slopes=slopes, xlim=(0.2, 2.0))


def main() -> None:
    t0 = time.perf_counter()
    coeffs = load_study_coefficients()
    s = coeffs["relax"]
    lam, omega, beta = coeffs["lam"], coeffs["omega"], coeffs["beta"]
    f1_1, f1_2, f0_1, f2_1, f0_0 = (coeffs["f1_1"], coeffs["f1_2"], coeffs["f0_1"],
                                    coeffs["f2_1"], coeffs["f0_0"])
    e_ref_density = coeffs["e_ref_density"]
    tau_settle = coeffs["tau_settle"]
    r_star = float(np.sqrt(lam))
    print(f"study coefficients: s = {s:.4g}, F1_1 = {f1_1:.4g}, F1_2 = {f1_2:.4g}, "
          f"F2_1 = {f2_1:.4g}, F0_1 = {f0_1:.4g}, tau_settle = {tau_settle} tau")
    build_resume_caches(coeffs)
    if DRY_RUN:
        print("[DRY_RUN] resume caches planned (nothing written)")

    f_p_values = np.arange(ext.F_P_SWEEP_START, ext.F_P_SWEEP_END + 0.0625, 0.125)
    t_eval = np.arange(0.0, (TSTAR_END + tau_settle) * CHORD / U_INF, DT)
    tau = t_eval * U_INF / CHORD
    idx_window = tau > TSTAR_START + tau_settle
    idx_cfd_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_CFD_END + tau_settle)

    amplitudes_cfd = ext.pt.load(ext.CFD_PT, weights_only=False)

    # ---- the sweeps (5 resume from the merged caches, 3 fresh with the growth s) ----
    arnold_f_p_model, arnold_sync_model, arnold_sync_model_cfd_length = [], [], []
    model_omega_cfd_length, model_r_line_cfd_length = [], []
    delta_cl_list, cls_by_amplitude = [], []
    cfd_nopad_store = {}
    for a_str in (ext.AMPLITUDES_SWEEP if WITH_EXTRAPOLATED else AMPLITUDES):
        amplitude = float(a_str)
        has_cfd = a_str in amplitudes_cfd
        if DRY_RUN:
            print(f"[DRY_RUN] would sweep A{amplitude:.3f} "
                  f"({'resume' if has_cfd else 'FRESH integration (~20 min)'})")
            f_cl = f_cl_cfd_len = a_cl = a_cl_cfd_len = delta_cl = None
            f_cl_nopad = a_cl_nopad = f_cl_nopad_cfd = a_cl_nopad_cfd = None
            f_p_cfd_sorted = f_cfd_nopad = a_cfd_nopad = None
            cfd = amplitudes_cfd[a_str] if has_cfd else None
        else:
            (f_p_values, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
             f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd) = ext.sweep_amplitude(
                amplitude, f_p_values, t_eval, idx_window, idx_cfd_window, lam, omega, beta,
                f1_1, f1_2, f0_1, f2_1, f0_0, s, e_ref_density, tau_settle)
            if has_cfd:
                cfd = amplitudes_cfd[a_str]
                f_p_cfd_sorted, f_cfd_nopad, a_cfd_nopad = ext.cfd_spectra_nopad(cfd)
                cfd_nopad_store[a_str] = (f_p_cfd_sorted, f_cfd_nopad, a_cfd_nopad)
        # waterfalls of this amplitude as paper and slidev versions
        for slidev in (False, True):
            figure_dir = ext.SLIDEV_DIR if slidev else FIG
            render(os.path.join(figure_dir, f"FFTs_vs_pitching_frequency_A{amplitude:.3f}.png"),
                   "waterfall", skip_existing=not slidev,
                   func=lambda p, a=f_p_values, c=f_cl, r=a_cl, sv=slidev:
                   ext.plot_waterfall(a, c, r, p, slidev=sv))
            render(os.path.join(figure_dir,
                                f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_no_lines.png"),
                   "waterfall", skip_existing=not slidev,
                   func=lambda p, a=f_p_values, c=f_cl, r=a_cl, sv=slidev:
                   ext.plot_waterfall(a, c, r, p, overlay=False, slidev=sv))
            if has_cfd:
                render(os.path.join(figure_dir,
                                    f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison.png"),
                       "waterfall", skip_existing=not slidev,
                       func=lambda p, cf=cfd, a=f_p_values, c=f_cl_cfd_len, r=a_cl_cfd_len,
                       sv=slidev: ext.plot_comparison(
                           np.asarray(cf["f_p"]), np.asarray(cf["f_cl"]), np.asarray(cf["a_cl"]),
                           a, c, r, p, slidev=sv))
                render(os.path.join(figure_dir,
                                    f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison_no_lines.png"),
                       "waterfall", skip_existing=not slidev,
                       func=lambda p, cf=cfd, a=f_p_values, c=f_cl_cfd_len, r=a_cl_cfd_len,
                       sv=slidev: ext.plot_comparison(
                           np.asarray(cf["f_p"]), np.asarray(cf["f_cl"]), np.asarray(cf["a_cl"]),
                           a, c, r, p, overlay=False, slidev=sv))
        # no-zero-padding variants (raw resolution, 4x color norm)
        for slidev in (False, True):
            figure_dir_nopad = ext.SLIDEV_DIR_NOPAD if slidev else NOPAD
            render(os.path.join(figure_dir_nopad,
                                f"FFTs_vs_pitching_frequency_A{amplitude:.3f}.png"),
                   "waterfall", skip_existing=not slidev,
                   func=lambda p, a=f_p_values, c=f_cl_nopad, r=a_cl_nopad, sv=slidev:
                   ext.plot_waterfall(a, c, r, p, slidev=sv, norm_limits=(2e-8, 4e-6)))
            render(os.path.join(figure_dir_nopad,
                                f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_no_lines.png"),
                   "waterfall", skip_existing=not slidev,
                   func=lambda p, a=f_p_values, c=f_cl_nopad, r=a_cl_nopad, sv=slidev:
                   ext.plot_waterfall(a, c, r, p, overlay=False, slidev=sv,
                                      norm_limits=(2e-8, 4e-6)))
            if has_cfd:
                render(os.path.join(figure_dir_nopad,
                                    f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison.png"),
                       "waterfall", skip_existing=not slidev,
                       func=lambda p, fp=f_p_cfd_sorted, fc=f_cfd_nopad, ac=a_cfd_nopad,
                       a=f_p_values, c=f_cl_nopad_cfd, r=a_cl_nopad_cfd, sv=slidev:
                       ext.plot_comparison(fp, fc, ac, a, c, r, p, slidev=sv,
                                           norm_limits=(4e-9, 4e-6)))
                render(os.path.join(figure_dir_nopad,
                                    f"FFTs_vs_pitching_frequency_A{amplitude:.3f}_CFD_comparison_no_lines.png"),
                       "waterfall", skip_existing=not slidev,
                       func=lambda p, fp=f_p_cfd_sorted, fc=f_cfd_nopad, ac=a_cfd_nopad,
                       a=f_p_values, c=f_cl_nopad_cfd, r=a_cl_nopad_cfd, sv=slidev:
                       ext.plot_comparison(fp, fc, ac, a, c, r, p, overlay=False, slidev=sv,
                                           norm_limits=(4e-9, 4e-6)))
        # the extrapolation demonstration figures (paper in extrapolation/, slidev flat)
        for is_paper, d_out, f_cl_v, a_cl_v in ((True, FIG, f_cl, a_cl),
                                                (False, ext.SLIDEV_DIR, f_cl, a_cl),
                                                (True, NOPAD, f_cl_nopad, a_cl_nopad),
                                                (False, ext.SLIDEV_DIR_NOPAD, f_cl_nopad,
                                                 a_cl_nopad)):
            sub = "extrapolation" if is_paper else ""
            render(os.path.join(d_out, sub,
                                f"frequency_sweep_extrapolation_A{amplitude:.3f}.png"),
                   "extrapolation", skip_existing=is_paper,
                   func=lambda p, a=f_p_values, c=f_cl_v, r=a_cl_v:
                   ext.plot_extrapolation_waterfall(a, c, r, p, slidev=not is_paper,
                                                    interpolation_arrow=False))
            render(os.path.join(d_out, sub,
                                f"frequency_sweep_extrapolation_A{amplitude:.3f}_no_lines.png"),
                   "extrapolation", skip_existing=is_paper,
                   func=lambda p, a=f_p_values, c=f_cl_v, r=a_cl_v:
                   ext.plot_extrapolation_waterfall(a, c, r, p, slidev=not is_paper,
                                                    overlay=False))
        if not DRY_RUN:
            arnold_f_p_model.append(np.array(f_p_values, dtype=float))
            arnold_sync_model.append(np.array([c["locked"] for c in cls_ext], dtype=bool))
            arnold_sync_model_cfd_length.append(np.array([c["locked"] for c in cls_cfd],
                                                         dtype=bool))
            model_omega_cfd_length.append(np.array([c["omega_osc"] / F_B for c in cls_cfd],
                                                   dtype=float))
            model_r_line_cfd_length.append(np.array([c["r_line"] for c in cls_cfd], dtype=float))
            cls_by_amplitude.append(cls_cfd)
            delta_cl_list.append(delta_cl)
            print(f"  A{amplitude:.3f}: locked {int(arnold_sync_model[-1].sum())}/"
                  f"{len(f_p_values)} (extended window), "
                  f"{int(arnold_sync_model_cfd_length[-1].sum())}/{len(f_p_values)} (CFD length)")

    cfd_nopad_npz = os.path.join(ext.DATA_DIR, "spectra_cfd_no_zero_padding.npz")
    if DRY_RUN:
        render(cfd_nopad_npz, "data")
        render(os.path.join(FIG, "response_surface_model.png"), "aggregate")
        render(os.path.join(FIG, "response_surface_comparison.png"), "aggregate")
        render(os.path.join(FIG, "extrapolation", "Arnold_tongue_model.png"), "aggregate")
        render(os.path.join(ext.SLIDEV_DIR, "Arnold_tongue_model.png"), "aggregate")
        render(os.path.join(FIG, "Arnold_tongue_CFD_comparison.png"), "aggregate")
        render(os.path.join(ext.SLIDEV_DIR, "Arnold_tongue_CFD_comparison.png"), "aggregate")
        render(os.path.join(NOPAD, "Arnold_tongue_CFD_comparison.png"), "copy")
        render(os.path.join(NOPAD, "extrapolation", "Arnold_tongue_model.png"), "copy")
        for name in ("Arnold_tongue_model.png", "Arnold_tongue_CFD_comparison.png",
                     "Arnold_tongue_analytic.png"):
            render(os.path.join(ext.SLIDEV_DIR_NOPAD, name), "copy")
        render(os.path.join(ext.SLIDEV_DIR, "Arnold_tongue_analytic.png"), "aggregate")
        render(os.path.join(FIG, "herrmann_mean_frequency_response_comparison.png"), "aggregate")
        render(os.path.join(FIG, "herrmann_mean_frequency_response_comparison_no_lines.png"),
               "aggregate")
        render(os.path.join(FIG, "herrmann_mean_amplitude_response_comparison.png"), "aggregate")
        render(os.path.join(FIG, "herrmann_mean_amplitude_response_comparison_no_lines.png"),
               "aggregate")
        for name in ("herrmann_mean_frequency_response_comparison.png",
                     "herrmann_mean_frequency_response_comparison_no_lines.png",
                     "herrmann_mean_amplitude_response_comparison.png",
                     "herrmann_mean_amplitude_response_comparison_no_lines.png"):
            render(os.path.join(ext.SLIDEV_DIR, name), "aggregate")
        render(os.path.join(FIG, "Arnold_tongue_analytic_CFD.png"), "aggregate")
        render(os.path.join(FIG, "meanFreqResponseLadder.png"), "ladder")
        render(os.path.join(NOPAD, "meanFreqResponseLadder.png"), "ladder")
        render(os.path.join(FIG, "extrapolation",
                            "frequency_sweep_extrapolation_A0.350_no_lines_v2.png"), "v2")
        render(os.path.join(FIG,
                            "herrmann_mean_amplitude_response_comparison_no_lines_v2.png"), "v2")
        for d_map in (NOPAD, ext.SLIDEV_DIR, ext.SLIDEV_DIR_NOPAD):
            render(os.path.join(d_map, "identification_map.png"), "identification map")
            render(os.path.join(d_map, "identification_map_by_step.png"), "identification map")
        print(f"[DRY_RUN] {len(RENDERED)} outputs planned, nothing written "
              f"({time.perf_counter() - t0:.1f} s)")
        for path, kind in RENDERED:
            print(f"  {kind:18s} {os.path.relpath(path, STUDY)}")
        return

    delta_cl_model = np.stack(delta_cl_list)
    if not os.path.exists(cfd_nopad_npz):
        np.savez(cfd_nopad_npz,
                 amplitudes=np.array([float(a) for a in AMPLITUDES]),
                 **{f"f_p_{k}": v[0] for k, v in cfd_nopad_store.items()},
                 **{f"f_{k}": v[1] for k, v in cfd_nopad_store.items()},
                 **{f"a_{k}": v[2] for k, v in cfd_nopad_store.items()})
    RENDERED.append((cfd_nopad_npz, "data"))

    # ---- the aggregate figures (the pipeline's construction) ----
    locking_cfd = load_locking_table()
    amplitudes_deg = [float(a) for a in AMPLITUDES]
    cfd_f_p_cases, cfd_sync_cases, cfd_omega_cases, cfd_r_line_cases = [], [], [], []
    for a_str in AMPLITUDES:
        cfd = amplitudes_cfd[a_str]
        f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
        rows = [locking_cfd[(a_str, float(f_p))] for f_p in f_p_cfd]
        cfd_f_p_cases.append(f_p_cfd)
        cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
        cfd_omega_cases.append(np.array([row["omega_osc"] / F_B for row in rows], dtype=float))
        cfd_r_line_cases.append(np.array([row["r_line"] for row in rows], dtype=float))
    delta_cl_cfd = np.stack([np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).max(axis=1)
                             - np.asarray(amplitudes_cfd[key]["cl_inter"], dtype=float).min(axis=1)
                             for key in AMPLITUDES])
    slopes = {"1:1": f1_1 * np.sqrt(1.0 + beta ** 2) / (4.0 * np.pi * r_star),
              "2:1": f1_2 * np.sqrt(1.0 + beta ** 2) / (8.0 * np.pi * r_star),
              "1:2": f2_1 * np.sqrt(1.0 + beta ** 2) / (2.0 * np.pi)}
    amplitudes_sweep_deg = [float(a) for a in ext.AMPLITUDES_SWEEP]
    cfd_range = (f_p_values >= 3.0) & (f_p_values <= 29.0)

    for slidev in (False, True):
        figure_dir = ext.SLIDEV_DIR if slidev else FIG
        if WITH_EXTRAPOLATED:
            render(os.path.join(figure_dir, "response_surface_model.png"), "aggregate",
                   skip_existing=not slidev,
                   func=lambda p, sv=slidev: ext.plot_response_surface(
                       delta_cl_model, f_p_values, amplitudes_sweep_deg, p,
                       "Stuart-Landau (extended)", slidev=sv))
        render(os.path.join(figure_dir, "response_surface_comparison.png"), "aggregate",
               skip_existing=not slidev,
               func=lambda p, sv=slidev: ext.plot_response_surface_comparison(
                   delta_cl_cfd, np.asarray(amplitudes_cfd[AMPLITUDES[0]]["f_p"], dtype=float),
                   delta_cl_model[:5, cfd_range], f_p_values[cfd_range], amplitudes_deg,
                   amplitudes_deg, p, slidev=sv))
        # the model map: the paper variant belongs to extrapolation/, the slidev variant flat
        arnold_model_path = (os.path.join(figure_dir, "extrapolation", "Arnold_tongue_model.png")
                             if not slidev else os.path.join(figure_dir, "Arnold_tongue_model.png"))
        if WITH_EXTRAPOLATED:
            render(arnold_model_path, "aggregate", skip_existing=not slidev,
                   func=lambda p, sv=slidev: ext.plot_arnold_tongue(
                       arnold_f_p_model, arnold_sync_model, amplitudes_sweep_deg, p, slidev=sv,
                       ylim=0.45, slopes=slopes,
                       xlim=(f_p_values.min() / F_B, f_p_values.max() / F_B)))
        render(os.path.join(figure_dir, "Arnold_tongue_CFD_comparison.png"), "aggregate",
               skip_existing=not slidev,
               func=lambda p, sv=slidev: ext.plot_arnold_tongue_comparison(
                   cfd_f_p_cases, cfd_sync_cases, arnold_f_p_model[:5],
                   arnold_sync_model_cfd_length[:5], amplitudes_deg[:5], p, slidev=sv))
        for reference_lines in (True, False):
            suffix = "" if reference_lines else "_no_lines"
            render(os.path.join(figure_dir,
                                f"herrmann_mean_frequency_response_comparison{suffix}.png"),
                   "aggregate", skip_existing=not slidev,
                   func=lambda p, sv=slidev, rl=reference_lines:
                   ext.plot_mean_response_comparison(
                       cfd_f_p_cases, cfd_omega_cases, cfd_sync_cases, f_p_values,
                       model_omega_cfd_length, arnold_sync_model_cfd_length, amplitudes_deg, p,
                       r"$f_{c_L} \, / \, f_b \quad [-]$", "Stuart-Landau (extended)",
                       reference_lines=rl, slidev=sv))
        for reference_lines in (True, False):
            suffix = "" if reference_lines else "_no_lines"
            render(os.path.join(figure_dir,
                                f"herrmann_mean_amplitude_response_comparison{suffix}.png"),
                   "aggregate", skip_existing=not slidev,
                   func=lambda p, sv=slidev, rl=reference_lines:
                   ext.plot_mean_response_comparison(
                       cfd_f_p_cases, cfd_r_line_cases, cfd_sync_cases, f_p_values,
                       model_r_line_cfd_length, arnold_sync_model_cfd_length, amplitudes_deg, p,
                       r"$r_{c_L} \quad [-]$", "Stuart-Landau (extended)",
                       reference_lines=rl, slidev=sv, ylabel_pad=6.0))
        if slidev:
            render(os.path.join(figure_dir, "Arnold_tongue_analytic.png"), "aggregate",
                   func=lambda p, sv=slidev: ext.plot_arnold_tongue_analytic(
                       cfd_f_p_cases, cfd_sync_cases, amplitudes_deg, slopes, p, slidev=sv))

    # the CFD-overlay Arnold tongue (the preprint's Fig. 9 layout; paper variant only)
    arnold_cfd_path = os.path.join(FIG, "Arnold_tongue_analytic_CFD.png")
    if os.path.exists(arnold_cfd_path):
        print("  skip (exists): zero_padding/Arnold_tongue_analytic_CFD.png")
    else:
        plot_arnold_tongue_analytic_cfd(cfd_f_p_cases, cfd_sync_cases, amplitudes_deg, slopes,
                                        arnold_cfd_path)
    RENDERED.append((arnold_cfd_path, "aggregate"))

    # the padding-independent Arnold figures are duplicated into no_zero_padding/ (PNG only,
    # the pipeline's copy convention; approved existing copies are skipped)
    copies = [(os.path.join("extrapolation", "Arnold_tongue_model.png"),
               os.path.join("extrapolation", "Arnold_tongue_model.png")),
              ("Arnold_tongue_CFD_comparison.png", "Arnold_tongue_CFD_comparison.png")]
    if not WITH_EXTRAPOLATED:
        copies = copies[1:]
    for src_name, dst_name in copies:
        dst = os.path.join(NOPAD, dst_name)
        if os.path.exists(dst):
            print(f"  skip (exists): no_zero_padding/{dst_name}")
        else:
            shutil.copyfile(os.path.join(FIG, src_name), dst)
        RENDERED.append((dst, "copy"))
    slidev_copies = ["Arnold_tongue_model.png", "Arnold_tongue_CFD_comparison.png",
                    "Arnold_tongue_analytic.png"]
    if not WITH_EXTRAPOLATED:
        slidev_copies.remove("Arnold_tongue_model.png")
    for src_name in slidev_copies:
        dst = os.path.join(ext.SLIDEV_DIR_NOPAD, src_name)
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(ext.SLIDEV_DIR, src_name), dst)
        RENDERED.append((dst, "copy"))

    # ---- the model-hierarchy ladder figure (paper only, study directories) ----
    ladder.main()
    RENDERED.append((os.path.join(FIG, "meanFreqResponseLadder.png"), "ladder"))

    # ---- the A0.350 extrapolation v2 variant (the appendix's three-arrow version) ----
    extrap_v2.main()
    RENDERED.append((extrap_v2.SAVE_PNG, "v2"))

    # ---- the r_star-normalised amplitude-response v2 variant (Herrmann Fig. 5 scaling) ----
    amp_v2.main()
    RENDERED.append((amp_v2.SAVE_PNG, "v2"))

    # ---- the identification maps with the growth-route convention (nzp + both slidev
    # directories; the approved zero_padding paper maps stay untouched) ----
    locking = load_locking_table()
    f1_2_map, match12 = ext.fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, s, tau_settle)
    f2_1_map, match21 = ext.fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, s, tau_settle)
    print(f"match minima with the growth s: F1_2 = {f1_2_map:.4g}, F2_1 = {f2_1_map:.4g}")
    locked_by_amp = {}
    for (a_key, f_key), row in locking.items():
        locked_by_amp.setdefault(a_key, []).append((float(f_key), row["locked"], row["branch"]))
    extremes11 = set()
    for a_key, cases_k in locked_by_amp.items():
        one_one = sorted(f_k for f_k, l_k, b_k in cases_k if l_k and b_k == "1:1")
        if one_one:
            extremes11.add((float(a_key), one_one[-1]))          # UPPER only (corrected)
    match12_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match12["details"]}
    if match21.get("method") == "geometric_midpoint":
        # consistent 1:2 interval: only the bound-setting cases determine F2_1, no loss-only scan
        match21_set = {(float(a), float(f))
                       for key in ("lower", "upper")
                       for a, f in match21["binding_cases"][key]}
    else:
        match21_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                       if not d["excluded"]}
    nonres_set = {(float(a), 24.0) for a in AMPLITUDES}
    calib_f01 = {(float(AMPLITUDES[1]), ext.F_P_CALIB)}
    calib_s = set()                                              # the growth route: no red ring
    inert12 = {(float(a), float(f)) for a, f in match12.get("inert", [])}
    inert21 = ({(float(a), float(f)) for a, f in match21.get("inert", [])}
               if match21.get("method") != "geometric_midpoint" else set())
    degenerate_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                      if d["excluded"]}
    ringed = extremes11 | match12_set | match21_set | nonres_set | calib_s | calib_f01
    decisive = extremes11 | (match12_set - inert12) | (match21_set - inert21)
    ident_sets = {
        "extremes11": extremes11, "match12": match12_set, "match21": match21_set - degenerate_set,
        "nonres": nonres_set, "calib_s": calib_s, "calib_f01": calib_f01,
        "degenerate": degenerate_set, "loss_only_12": inert12, "loss_only_21": inert21,
        "inert": ringed - decisive,
        "validation": {(float(a), float(f)) for a in AMPLITUDES
                       for f in np.arange(3, 30, 1.0)},
    }
    cfd_f_p_cases_map = [np.array(sorted(f_k for (a_k, f_k) in locking if a_k == a_str),
                                  dtype=float) for a_str in AMPLITUDES]
    cfd_sync_cases_map = [np.array([locking[(a_str, float(f_k))]["locked"] for f_k in f_list],
                                   dtype=bool)
                          for a_str, f_list in zip(AMPLITUDES, cfd_f_p_cases_map)]
    for d_map, sv in ((NOPAD, False), (ext.SLIDEV_DIR, True), (ext.SLIDEV_DIR_NOPAD, True)):
        for fname, by_step in (("identification_map", False),
                               ("identification_map_by_step", True)):
            ext.plot_arnold_identification_map(
                ident_sets, cfd_f_p_cases_map, cfd_sync_cases_map, amplitudes_deg,
                os.path.join(d_map, fname + ".png"), slidev=sv, by_step=by_step)
            RENDERED.append((os.path.join(d_map, fname + ".png"), "identification map"))

    # ---- the manifest ----
    summary = {"s": s, "tau_settle": tau_settle,
               "outputs": [{"kind": kind, "path": os.path.relpath(path, STUDY)}
                           for path, kind in RENDERED]}
    with open(os.path.join(STUDY, "missing_figures_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{len(RENDERED)} outputs -> {STUDY} in {time.perf_counter() - t0:.1f} s")
    print("manifest: missing_figures_summary.json")


if __name__ == "__main__":
    main()
