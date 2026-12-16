r"""The fitting plot for the growth-route scenario: regenerate the identification map with
- the orange rings = the UPPER 1:1 tongue-boundary cases only (the corrected convention),
- NO red ring: under the growth route $s$ is identified from the unforced start-up, so no
  forced case identifies it (the 14 Hz case becomes the balance cross-check instead),
- the blue rings from the 2:1 fallback classification match and the green rings from the two
  bound-setting cases of the consistent 1:2 interval, re-run with the growth value of $s$.
Overwrites ONLY the identification map files in this study directory."""
import sys, os, glob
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
ext.MODEL_TAG = "s_growth"
from analyze_synchronization_stuart_landau import AMPLITUDES, F_P_CALIB, load_locking_table

# the legend loses the red-ring entry: one column fewer than the deployed map
import inspect
_src = inspect.getsource(ext.plot_arnold_identification_map)
assert 'ncols=5' in _src
exec(compile(_src.replace('ncols=5', 'ncols=4'), '<s_growth_map_ncols4>', 'exec'), ext.__dict__)

# ---- the study coefficients ----
s = 888.1793; f1_1 = 11.43201; f0_0 = 0.0
lam = 9.928784e-03; omega = 92.42908; beta = 0.0
tau_settle = int(np.ceil(6.0 / (2.0 * s * lam) * U_INF / CHORD)) if False else 83
print("tau_settle:", tau_settle)

# ---- the matches re-run with the growth value of s ----
locking = load_locking_table()
f1_2, match12 = ext.fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, s, tau_settle)
f2_1, match21 = ext.fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, s, tau_settle)
print("match minima with the growth s: F1_2 = %.4g, F2_1 = %.4g" % (f1_2, f2_1))

# ---- the identification sets (the pipeline's construction, two changes) ----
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
calib_f01 = {(float(AMPLITUDES[1]), F_P_CALIB)}
calib_s = set()                                              # the growth route: no red ring
inert12 = {(float(a), float(f)) for a, f in match12.get("inert", [])}
inert21 = ({(float(a), float(f)) for a, f in match21.get("inert", [])}
           if match21.get("method") != "geometric_midpoint" else set())
degenerate_set = {(float(d["amplitude"]), float(d["f_p"])) for d in match21["details"]
                  if d["excluded"]}
ringed = extremes11 | match12_set | match21_set | nonres_set | calib_s | calib_f01
decisive = (extremes11 | (match12_set - inert12) | (match21_set - inert21))
ident_sets = {
    "extremes11": extremes11,
    "match12": match12_set,
    "match21": match21_set - degenerate_set,
    "nonres": nonres_set,
    "calib_s": calib_s,
    "calib_f01": calib_f01,
    "degenerate": degenerate_set,
    "loss_only_12": inert12,
    "loss_only_21": inert21,
    "inert": ringed - decisive,
    "validation": {(float(a), float(f)) for a in AMPLITUDES
                   for f in np.arange(3, 30, 1.0)},
}
print("orange rings (upper only):", sorted(extremes11))

# ---- the base layer from the locking table (the pipeline's construction) ----
cfd_f_p_cases = [np.array(sorted(f_k for (a_k, f_k) in locking if a_k == a_str), dtype=float)
                 for a_str in AMPLITUDES]
cfd_sync_cases = [np.array([locking[(a_str, float(f_k))]["locked"] for f_k in f_list], dtype=bool)
                  for a_str, f_list in zip(AMPLITUDES, cfd_f_p_cases)]
amplitudes_deg = [float(a) for a in AMPLITUDES]

# ---- the maps: overwrite the re-run's files in this directory ----
for fname, by_step in (("identification_map_by_step", True), ("identification_map", False)):
    for suffix in (".png", ".pdf"):
        ext.plot_arnold_identification_map(
            ident_sets, cfd_f_p_cases, cfd_sync_cases, amplitudes_deg,
            os.path.join(STUDY, "zero_padding", fname + suffix), slidev=False, by_step=by_step)
        print("wrote", fname + suffix)
