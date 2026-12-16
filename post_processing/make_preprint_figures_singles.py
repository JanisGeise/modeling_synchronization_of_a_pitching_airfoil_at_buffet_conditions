r"""Generate the remaining preprint-affected figures of the s-growth study: the two
single-case FFT comparisons (f_p/f_b = 0.27 low-frequency fbpm2fp variant and
f_p/f_b = 1.70 high frequency) and the A0.875 model/URANS sweep comparison (v2 color
floor).  All model-side content is computed from THIS directory's
``identified_coefficients.csv`` (the growth-regime s) and
``run/data/spectra_model_s_growth_A0.875_scaled.npz``;
every output stays inside this study directory.  The deployed plots and the preprint
are never touched."""
import os
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "run", "plots",
                     "synchronization_analysis_4_stuart_landau_extended",
                     "s_growth_study")
MODEL_DIR = os.path.join(ROOT, "modeling_synchronization")
POST_DIR = os.path.join(ROOT, "post_processing")
for _d in (POST_DIR, MODEL_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import analyze_synchronization_stuart_landau_extended as ext

# redirect every output directory into the study BEFORE importing the plot modules:
# the generator scripts bind their output paths to ext.FIG_DIR_* / ext.SAVE_DIR at import
# time, and base.load_identified_coefficients() reads ext.SAVE_DIR at call time.
ext.SAVE_DIR = STUDY
ext.MODEL_TAG = "s_growth"
ext.FIG_DIR_PADDLED = os.path.join(STUDY, "zero_padding")
ext.FIG_DIR_NOPAD = os.path.join(STUDY, "no_zero_padding")
ext.SLIDEV_DIR = os.path.join(ext.FIG_DIR_PADDLED, "slidev")
ext.SLIDEV_DIR_NOPAD = os.path.join(ext.FIG_DIR_NOPAD, "slidev")
for d in (ext.FIG_DIR_PADDLED, ext.FIG_DIR_NOPAD, ext.SLIDEV_DIR, ext.SLIDEV_DIR_NOPAD):
    os.makedirs(d, exist_ok=True)

# now the plot modules (output paths bind to the redirected directories)
import plot_fft_comparison_extended_no_padding as base            # noqa: E402
import plot_fft_comparison_extended_no_padding_fbpm2fp as low     # noqa: E402
import plot_fft_comparison_extended_no_padding_fp1p70 as high     # noqa: E402
import plot_fft_comparison_a0875_v2 as sweep0875                  # noqa: E402

coeffs = base.load_identified_coefficients()
print("study coefficients: s = %.4g 1/s, F0_1 = %.4g, tau_settle = %d tau"
      % (coeffs["s"], coeffs["F0_1"], int(coeffs["tau_settle"])))

# 1) A0.875 model/URANS sweep comparison (v2 color-scale floor) from the study npz
sweep0875.main()
print("A0.875 sweep comparison done")

# 2) single-case low-frequency comparison (f_p/f_b = 0.27, fbpm2fp marker convention)
low.main()

# 3) single-case high-frequency comparison (f_p/f_b = 1.70)
high.main()

# 4) the analytic Arnold wedges (the slopes are s-independent: the width identification
#    reproduces F1_1/F1_2/F2_1 identically and beta = 0, so the wedges match the deployed
#    figure; regenerated here so the study figure set is complete)
f1_1 = coeffs["F1_1"]; f1_2 = coeffs["F1_2"]; f2_1 = coeffs["F2_1"]
beta = coeffs["beta"]; r_star = float(np.sqrt(coeffs["lambda"]))
slopes = {"1:1": f1_1 * np.sqrt(1.0 + beta ** 2) / (4.0 * np.pi * r_star),
          "2:1": f1_2 * np.sqrt(1.0 + beta ** 2) / (8.0 * np.pi * r_star),
          "1:2": f2_1 * np.sqrt(1.0 + beta ** 2) / (2.0 * np.pi)}
print("analytic tongue slopes [Hz/deg]: "
      + ", ".join(f"{k} = {v:.3g}" for k, v in slopes.items()))

locking_cfd = ext.load_locking_table()
cfd_f_p_cases, cfd_sync_cases = [], []
for a_str in ext.AMPLITUDES:
    cfd = ext.pt.load(ext.CFD_PT, weights_only=False)[a_str]
    f_p_cfd = np.asarray(cfd["f_p"], dtype=float)
    rows = [locking_cfd[(a_str, float(f_p))] for f_p in f_p_cfd]
    cfd_f_p_cases.append(f_p_cfd)
    cfd_sync_cases.append(np.array([row["locked"] for row in rows], dtype=bool))
ext.plot_arnold_tongue_analytic(
    cfd_f_p_cases, cfd_sync_cases, [float(a) for a in ext.AMPLITUDES], slopes,
    os.path.join(ext.FIG_DIR_PADDLED, "Arnold_tongue_analytic.png"), slidev=False)
print("Arnold analytic wedges done")

summary_path = os.path.join(STUDY, "preprint_figures_summary.json")
with open(summary_path) as f:
    summary = json.load(f)
new_entries = [
    "FFTs_vs_pitching_frequency_A0.875_CFD_comparison_no_lines_v2",
    "no_zero_padding/FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp0.27_A0.350_fbpm2fp",
    "no_zero_padding/FFT_comparison_extended_vs_CFD_no_padding_unscaled_fp1.70_A0.350",
    "Arnold_tongue_analytic",
]
for entry in new_entries:
    if entry not in summary["figures"]:
        summary["figures"].append(entry)
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print("summary updated:", summary_path)
print("all remaining study figures generated inside", STUDY)
