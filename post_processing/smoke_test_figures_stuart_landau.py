"""Synthetic-shape smoke test for the extended Stuart-Landau figure code (pre re-run de-risk).

Builds arrays at the NEW sweep shapes (313 f_p cases x 8 amplitudes, padded 1363 bins,
no-padding 1000 bins) and calls every figure function exactly as main() does, in both the
paper and the slidev variant. Any shape/signature/style bug surfaces here in seconds instead
of ~2 h into the 4.5 h run.
"""
import sys
from os.path import dirname, abspath, join as _join
MODEL_DIR = _join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import numpy as np
from os import makedirs
from os.path import join
import matplotlib
matplotlib.use("Agg")

import analyze_synchronization_stuart_landau as sl
import analyze_synchronization_stuart_landau_extended as ext

OUT = "/tmp/opencode/smoke_figs"
makedirs(join(OUT, "paper"), exist_ok=True)
makedirs(join(OUT, "slidev"), exist_ok=True)

# --- synthesized frequency axes at the production bin counts (the cache npz are deleted) ---
F_B = sl.F_B
f_cl_pad = np.linspace(0.0, 2.05 * F_B, 1363)                  # shared padded axis (1363 bins)
f_cl_nop = np.linspace(0.0, 2.05 * F_B, 1000)                  # shared no-padding axis (1000 bins)

rng = np.random.default_rng(42)
N_FP = 313
f_p_values = 1.0 + 0.125 * np.arange(N_FP)                     # f_p in [1, 40] Hz
cfd_range = (f_p_values >= 3.0) & (f_p_values <= 29.0)
assert int(cfd_range.sum()) == 209

def spectra(n_cases, n_bins, lo, hi):
    return 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), size=(n_cases, n_bins))

AMPS = ["0.175", "0.35", "0.525", "0.7", "0.875"]              # the 5 CFD amplitudes in deg
SWEEP = AMPS + ["1.05", "1.225", "1.4"]                        # + 3 extrapolated
amps_deg = [float(a) for a in AMPS]
sweep_deg = [float(a) for a in SWEEP]

# model sweep products (8 x grids)
a_pad = spectra(N_FP, f_cl_pad.size, 1e-9, 1e-5)
a_nop = spectra(N_FP, f_cl_nop.size, 4e-9, 4e-5)
a_pad_cfd = spectra(N_FP, f_cl_nop.size, 1e-9, 1e-5)           # CFD-length window: 1000 bins
delta_cl_model = rng.uniform(0.005, 0.25, size=(len(SWEEP), N_FP))
arnold_f_p = [f_p_values.copy() for _ in SWEEP]
arnold_ext = [rng.random(N_FP) < 0.35 for _ in SWEEP]
arnold_cfd = [rng.random(N_FP) < 0.3 for _ in SWEEP]
model_omega = [rng.uniform(0.4, 2.3, size=N_FP) for _ in SWEEP]
model_r = [rng.uniform(0.005, 0.15, size=N_FP) for _ in SWEEP]

# CFD products (5 x 27)
N_CFD = 27
f_p_cfd = 3.0 + np.arange(N_CFD, dtype=float)
cfd_f_p_cases = [f_p_cfd.copy() for _ in AMPS]
cfd_sync_cases = [rng.random(N_CFD) < 0.4 for _ in AMPS]
cfd_omega_cases = [rng.uniform(0.4, 2.3, size=N_CFD) for _ in AMPS]
cfd_r_cases = [rng.uniform(0.005, 0.15, size=N_CFD) for _ in AMPS]
delta_cl_cfd = rng.uniform(0.005, 0.2, size=(len(AMPS), N_CFD))
f_cfd_nop = f_cl_nop.copy()
a_cfd_nop = spectra(N_CFD, f_cl_nop.size, 4e-9, 4e-5)
a_cfd_pad = spectra(N_CFD, f_cl_pad.size, 1e-9, 1e-5)
f_cfd_pad = f_cl_pad.copy()

slopes = {"1:1": 9.13, "2:1": 2.13, "1:2": 2.23}

n_figs = 0
def run(fn, *args, **kwargs):
    global n_figs
    fn(*args, **kwargs)
    n_figs += 1

for slidev in (False, True):
    tag = "slidev" if slidev else "paper"
    fig_dir = join(OUT, tag)

    # per-amplitude waterfalls + comparisons (padded and no-padding), as in the sweep loop
    run(sl.plot_waterfall, f_p_values, f_cl_pad, a_pad,
        join(fig_dir, "wf_pad.png"), slidev=slidev)
    run(sl.plot_waterfall, f_p_values, f_cl_pad, a_pad,
        join(fig_dir, "wf_pad_no_lines.png"), overlay=False, slidev=slidev)
    run(sl.plot_comparison, f_p_cfd, f_cfd_pad, a_cfd_pad, f_p_values, f_cl_nop, a_pad_cfd,
        join(fig_dir, "cmp_pad.png"), slidev=slidev)
    run(sl.plot_waterfall, f_p_values, f_cl_nop, a_nop,
        join(fig_dir, "wf_nop.png"), slidev=slidev, norm_limits=(4e-9, 4e-6))
    run(sl.plot_comparison, f_p_cfd, f_cfd_nop, a_cfd_nop, f_p_values, f_cl_nop, a_nop,
        join(fig_dir, "cmp_nop.png"), slidev=slidev, norm_limits=(4e-9, 4e-6))

    # the extrapolation demonstration figure (LogNorm path), padded and no-padding
    run(ext.plot_extrapolation_waterfall, f_p_values, f_cl_pad, a_pad,
        join(fig_dir, "extrap_pad.png"), slidev=slidev)
    run(ext.plot_extrapolation_waterfall, f_p_values, f_cl_nop, a_nop,
        join(fig_dir, "extrap_nop.png"), slidev=slidev)

    # response surfaces: the standalone model surface on the FULL grid (8 amplitudes), the
    # comparison on the CFD-matched sub-range (5 amplitudes, 209 model columns)
    run(sl.plot_response_surface, delta_cl_model, f_p_values, sweep_deg,
        join(fig_dir, "rs_model.png"), "Stuart-Landau (extended)", slidev=slidev)
    run(sl.plot_response_surface_comparison, delta_cl_cfd, f_p_cfd,
        delta_cl_model[:5, cfd_range], f_p_values[cfd_range], amps_deg, amps_deg,
        join(fig_dir, "rs_cmp.png"), slidev=slidev)

    # Arnold figures: the model map over all 8 amplitudes (ylim 0.45), the comparison at the
    # 5 CFD amplitudes, the analytic tongue overlay
    run(sl.plot_arnold_tongue, arnold_f_p, arnold_ext, sweep_deg,
        join(fig_dir, "arnold_model.png"), slidev=slidev, ylim=0.45)
    run(sl.plot_arnold_tongue_comparison, cfd_f_p_cases, cfd_sync_cases,
        arnold_f_p[:5], arnold_cfd[:5], amps_deg,
        join(fig_dir, "arnold_cmp.png"), slidev=slidev)
    run(ext.plot_arnold_tongue_analytic, cfd_f_p_cases, cfd_sync_cases, amps_deg, slopes,
        join(fig_dir, "arnold_analytic.png"), slidev=slidev)

    # Herrmann mean-response comparisons: 5 CFD panels against the 8-row model lists
    for ref in (True, False):
        suffix = "" if ref else "_no_lines"
        run(ext.plot_mean_response_comparison, cfd_f_p_cases, cfd_omega_cases, cfd_sync_cases,
            f_p_values, model_omega, arnold_cfd, amps_deg,
            join(fig_dir, f"mean_freq{suffix}.png"),
            r"$f_{c_L} \, / \, f_b \quad [-]$", "Stuart-Landau (extended)",
            reference_lines=ref, slidev=slidev)
    run(ext.plot_mean_response_comparison, cfd_f_p_cases, cfd_r_cases, cfd_sync_cases,
        f_p_values, model_r, arnold_cfd, amps_deg,
        join(fig_dir, "mean_amp.png"), r"$r_{c_L} \quad [-]$",
        "Stuart-Landau (extended)", slidev=slidev)

print(f"smoke test passed: {n_figs} figures rendered without error")
