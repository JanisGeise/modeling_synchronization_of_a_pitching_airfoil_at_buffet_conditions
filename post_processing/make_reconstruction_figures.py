r"""Generate the time-domain companions of the s-growth study's two single-case FFT
comparisons (``slReconstruction_pitching_*``): the raw URANS lift record of the catalogue
cases f_p/f_b = 0.27 and 1.70 (A_p = 0.35 deg) with the extended Stuart-Landau prediction
overlaid, in the style of the unforced rung-1 figure ``slReconstruction``.  All model-side
content is computed from THIS directory's ``identified_coefficients.csv`` (the growth-regime
s); every output stays inside this study directory (``no_zero_padding/`` paper PNG + PDF and
``slidev_no_zero_padding/`` slidev PNG).  The deployed plots and the preprint are never
touched.

Run from the project root:

    pitching_venv/bin/python post_processing/make_reconstruction_figures.py
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "run", "plots",
                     "synchronization_analysis_4_stuart_landau_extended",
                     "s_growth_study")
MODEL_DIR = os.path.join(ROOT, "modeling_synchronization")
POST_DIR = os.path.join(ROOT, "post_processing")
for _d in (POST_DIR, MODEL_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import analyze_synchronization_stuart_landau_extended as ext  # noqa: E402

# redirect every output directory into the study BEFORE importing the generator: the script
# reads ext.SAVE_DIR / ext.FIG_DIR_NOPAD / ext.SLIDEV_DIR_NOPAD at call time
ext.SAVE_DIR = STUDY
ext.MODEL_TAG = "s_growth"
ext.FIG_DIR_PADDLED = os.path.join(STUDY, "zero_padding")
ext.FIG_DIR_NOPAD = os.path.join(STUDY, "no_zero_padding")
ext.SLIDEV_DIR = os.path.join(ext.FIG_DIR_PADDLED, "slidev")
ext.SLIDEV_DIR_NOPAD = os.path.join(ext.FIG_DIR_NOPAD, "slidev")
for d in (ext.FIG_DIR_PADDLED, ext.FIG_DIR_NOPAD, ext.SLIDEV_DIR, ext.SLIDEV_DIR_NOPAD):
    os.makedirs(d, exist_ok=True)

import plot_sl_reconstruction_pitching as rec  # noqa: E402

rec.main()

summary_path = os.path.join(STUDY, "preprint_figures_summary.json")
with open(summary_path) as f:
    summary = json.load(f)
new_entries = [
    "no_zero_padding/slReconstruction_pitching_fp0.27_A0.350_fbpm2fp",
    "no_zero_padding/slReconstruction_pitching_fp1.70_A0.350",
]
for entry in new_entries:
    if entry not in summary["figures"]:
        summary["figures"].append(entry)
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print("summary updated:", summary_path)
print("reconstruction figures generated inside", STUDY)
