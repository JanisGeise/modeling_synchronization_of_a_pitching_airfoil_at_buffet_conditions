r"""Regenerate ONLY the preprint figures affected by the relaxation scale, with the
growth-regime value of $s$ from the interrupted s_growth_study run.  Reuses the deployed
pipeline functions; every output stays inside this study directory."""
import sys, os, json, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "run", "plots",
                     "synchronization_analysis_4_stuart_landau_extended", "s_growth_study")
MODEL_DIR = os.path.join(ROOT, "modeling_synchronization")
POST_DIR = os.path.join(ROOT, "post_processing")
for _d in (POST_DIR, MODEL_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import analyze_synchronization_stuart_landau_extended as ext
from analyze_synchronization_stuart_landau import (AMPLITUDES, F_B, U_INF, CHORD, DT,
    TSTAR_START, TSTAR_END, TSTAR_CFD_END, UNPITCHED_DIR, load_cl, load_locking_table)
import torch

# ---- the study coefficients (the interrupted run's identification) ----
coeffs = {}
with open(os.path.join(STUDY, "identified_coefficients.csv")) as f:
    for row in csv.DictReader(f):
        coeffs[row["symbol"]] = float(row["value"])
s = coeffs["s"]; f1_1 = coeffs["F1_1"]; f1_2 = coeffs["F1_2"]; f2_1 = coeffs["F2_1"]
f0_1 = coeffs["F0_1"]; f0_0 = 0.0
lam = coeffs["lambda"]; omega = coeffs["omega"]; beta = coeffs["beta"]
print("study coefficients: s = %.4g, F1_1 = %.4g, F1_2 = %.4g, F2_1 = %.4g, F0_1 = %.4g"
      % (s, f1_1, f1_2, f2_1, f0_1))

tau_settle = int(np.ceil(6.0 / (2.0 * s * lam) * U_INF / CHORD))
print("re-derived settling discard:", tau_settle, "tau")

t_up, cl_up = load_cl(UNPITCHED_DIR, 300.0)
e_ref_density = float(np.mean(cl_up ** 2))
r_star = float(np.sqrt(lam))

f_p_values = np.arange(ext.F_P_SWEEP_START, ext.F_P_SWEEP_END + 0.0625, 0.125)
t_eval = np.arange(0.0, (TSTAR_END + tau_settle) * CHORD / U_INF, DT)
tau = t_eval * U_INF / CHORD
idx_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_END + tau_settle)
idx_cfd_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_CFD_END + tau_settle)

d = torch.load(ext.CFD_PT, map_location="cpu", weights_only=False)
amplitudes_cfd = {k: {kk: (vv.numpy() if hasattr(vv, "numpy") else vv) for kk, vv in v.items()}
                  for k, v in d.items()}

FIG = os.path.join(STUDY, "zero_padding")
os.makedirs(os.path.join(FIG, "extrapolation"), exist_ok=True)

# redirect the pipeline's output globals into the study directory (the npz caches are
# resolved from run/data/ through the s_growth configuration tag)
ext.SAVE_DIR = STUDY
ext.MODEL_TAG = "s_growth"
ext.FIG_DIR_PADDLED = FIG
ext.FIG_DIR_NOPAD = os.path.join(STUDY, "no_zero_padding")
os.makedirs(ext.FIG_DIR_NOPAD, exist_ok=True)

model_omega, model_r_line, arnold_sync_cfd_len = [], [], []
for a_str in AMPLITUDES:
    amplitude = float(a_str)
    (f_pv, f_cl, f_cl_cfd_len, a_cl, a_cl_cfd_len, delta_cl, cls_ext, cls_cfd,
     f_cl_nopad, a_cl_nopad, f_cl_nopad_cfd, a_cl_nopad_cfd) = ext.sweep_amplitude(
        amplitude, f_p_values, t_eval, idx_window, idx_cfd_window, lam, omega, beta,
        f1_1, f1_2, f0_1, f2_1, f0_0, s, e_ref_density, tau_settle)
    model_omega.append(np.array([c["omega_osc"] / F_B for c in cls_cfd], dtype=float))
    model_r_line.append(np.array([c["r_line"] for c in cls_cfd], dtype=float))
    arnold_sync_cfd_len.append(np.array([c["locked"] for c in cls_cfd], dtype=bool))
    print("sweep done: A_p =", a_str, "deg")
    if a_str == "0.35":
        cfd = amplitudes_cfd[a_str]
        ext.plot_extrapolation_waterfall(
            f_pv, f_cl, a_cl,
            os.path.join(FIG, "extrapolation", "frequency_sweep_extrapolation_A0.350.png"),
            slidev=False, overlay=False, interpolation_arrow=True)
        ext.plot_comparison(
            np.asarray(cfd["f_p"]), np.asarray(cfd["f_cl"]), np.asarray(cfd["a_cl"]),
            f_pv, f_cl_cfd_len, a_cl_cfd_len,
            os.path.join(FIG, "FFTs_vs_pitching_frequency_A0.350_CFD_comparison_no_lines.png"),
            overlay=False, slidev=False)
        print("a035 sweep + extrapolation figures written")

locking_cfd = load_locking_table()
cfd_f_p_cases, cfd_sync_cases, cfd_omega_cases, cfd_r_line_cases = [], [], [], []
for a_str in AMPLITUDES:
    cfd = amplitudes_cfd[a_str]
    f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
    rows = [locking_cfd[(a_str, float(f_p))] for f_p in f_p_cfd]
    cfd_f_p_cases.append(f_p_cfd)
    cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
    cfd_omega_cases.append(np.array([row["omega_osc"] / F_B for row in rows], dtype=float))
    cfd_r_line_cases.append(np.array([row["r_line"] for row in rows], dtype=float))

ext.plot_mean_response_comparison(
    cfd_f_p_cases, cfd_omega_cases, cfd_sync_cases, f_p_values, model_omega,
    arnold_sync_cfd_len, [float(a) for a in AMPLITUDES],
    os.path.join(FIG, "herrmann_mean_frequency_response_comparison.png"),
    r"$f_{c_L} \, / \, f_b \quad [-]$", "Stuart-Landau (extended)",
    reference_lines=True, slidev=False)
ext.plot_mean_response_comparison(
    cfd_f_p_cases, cfd_r_line_cases, cfd_sync_cases, f_p_values, model_r_line,
    arnold_sync_cfd_len, [float(a) for a in AMPLITUDES],
    os.path.join(FIG, "herrmann_mean_amplitude_response_comparison.png"),
    r"$r_{c_L} \quad [-]$", "Stuart-Landau (extended)", slidev=False)

summary = {"s": s, "f1_1": f1_1, "f1_2": f1_2, "f2_1": f2_1, "f0_1": f0_1,
           "tau_settle": tau_settle,
           "figures": ["herrmann_mean_frequency_response_comparison",
                       "herrmann_mean_amplitude_response_comparison",
                       "FFTs_vs_pitching_frequency_A0.350_CFD_comparison_no_lines",
                       "extrapolation/frequency_sweep_extrapolation_A0.350"]}
with open(os.path.join(STUDY, "preprint_figures_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("preprint figures regenerated in", FIG)
