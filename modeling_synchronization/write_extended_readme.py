r"""
The catalogue readme writer of the extended Stuart-Landau analysis: renders the markdown
documentation of a configuration catalogue from the persisted identification report (the
machine-readable product of ``stuart_landau_model_extended.py``).

The readme is written to
``<output-root>/synchronization_analysis_4_stuart_landau_extended/<configuration>/readme.md``
from ``<data-root>/model_derived/stuart_landau_extended/<configuration>/identification_report.json``.
Run it after the producer's full run (not ``--fits-only``: the readme's counts, runtime and
phase wall times refer to the complete catalogue run). The figures themselves are rendered by
the post-processing plotters from the persisted products.

The prose that depends on the relaxation-scale route (the configuration paragraph, the
identification of ``s``) is conditional on the configuration (``s_from_unforced`` or
``s_from_resonant_balance``).

Interface: ``--output-root`` and ``--data-root`` with the environment fallbacks
``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``, ``--configuration``
(s_from_unforced | s_from_resonant_balance) and ``--dry-run`` (``DRY_RUN=1`` compatibility).
A redirected run refuses to write anywhere under the deployed trees.
"""
import logging
import sys

import numpy as np

from argparse import ArgumentParser, Namespace
from json import load
from os import environ, makedirs
from os.path import abspath, basename, dirname, exists, join

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
POST_DIR = join(ROOT, "post_processing")
# priority: the model-side utils (data loaders) must resolve before the plotting-side
# loaders-only utils, so the model directory comes first; the shared interface helpers live
# in the plotting directory and resolve by their unique name
for path in (MODEL_DIR, POST_DIR, ROOT):
    if path not in sys.path:
        sys.path.append(path)

from script_interface import (COEFF_CSV_SUBPATHS, DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT,
                              check_output_guard, resolve_root)
from constants import (ALPHA0_DEG, CALIB_CASE, CHORD, NONRES_FREQS, RES_CASE,
                       SETTLE_RELAXATION_TIMES, S_FROM_RESONANT_BALANCE, S_FROM_UNFORCED,
                       SUB_FREQS_12, SUB_FREQS_21, TAU_FIT_UNPITCHED, TSTAR_CFD_END, TSTAR_END,
                       TSTAR_START, U_INF)

logger = logging.getLogger(__name__)

CATALOGUE_SUBDIR = "synchronization_analysis_4_stuart_landau_extended"

# the route-conditional prose blocks (see the module docstring for the provenance)
ROUTE_TEXTS = {
    S_FROM_UNFORCED: {
        "config_paragraph":
            "This configuration directory (`s_from_unforced/`) holds the catalogue run with the\n"
            "growth-regime value of $s$ (identified from the unforced start-up growth envelope,\n"
            "the Herrmann-style route); the sibling `../s_from_resonant_balance/` is the parallel\n"
            "configuration with the resonant-balance value of $s$, with the same internal layout\n"
            "and with its caches in `run/data/model_derived/spectra_model/` under the\n"
            "`spectra_model_s_from_resonant_balance_*` names.",
        "s_intro":
            "The growth transient identifies the radial relaxation scale $s$ (the Herrmann-style\n"
            "route): the start-up envelope of the unpitched record contains a clean logistic\n"
            "growth from which $s$ is regressed with $\\lambda$ held at the identified value (the\n"
            "closed-form fit of the unforced model). The resonant-balance calibration from the\n"
            "bounded near-resonant response is the complementary configuration\n"
            "`s_from_resonant_balance`.",
        "s_step":
            "2. **$s$ from the unforced start-up growth envelope** (the unpitched record,\n"
            "   $t \\in [0.06, 0.60]$ s): the closed-form logistic fit of\n"
            "   $r(t) = \\sqrt{\\lambda / (1 + \\exp(-2 s \\lambda (t - t_0)))}$ with $\\lambda$\n"
            "   held at the identified value; the RMS-envelope variant is adopted and the\n"
            "   peak-envelope variant bounds the uncertainty.",
        "s_relation":
            "- their $\\sigma_r$ is identified from the growth transient of the unforced data -\n"
            "  here the same route is followed (step 2: the logistic growth-envelope regression\n"
            "  of the unforced model); the resonant-balance calibration from the bounded\n"
            "  near-resonant response is the complementary configuration;",
    },
    S_FROM_RESONANT_BALANCE: {
        "config_paragraph":
            "This configuration directory (`s_from_resonant_balance/`) holds the catalogue run with the\n"
            "resonant-balance value of $s$; the sibling `../s_from_unforced/` is the parallel configuration\n"
            "with the growth-regime $s$, with the same internal layout and with its caches in\n"
            "`run/data/model_derived/spectra_model/` under the `spectra_model_s_from_unforced_*`\n"
            "names.",
        "s_intro":
            "The growth transient cannot identify the radial relaxation (the initial transient is\n"
            "the shock formation, not a small-amplitude Hopf growth), so the radial relaxation scale $s$ is\n"
            "identified from the bounded near-resonant response.",
        "s_step":
            "2. **$s$ from the bounded near-resonant response** (case __RES_CASE__, $\\tau > __TAU_FORCED__$):\n"
            "   with $F^1_1$ fixed by the tongue widths; the radial\n"
            "   balance at the resonance reads $a_\\mathrm{res}\\, s\\, |\\lambda - a_\\mathrm{res}^2| =\n"
            "   \\varepsilon F^1_1/2$ (the resonant Fourier component of the real pitching signal has\n"
            "   magnitude $\\varepsilon/2$).",
        "s_relation":
            "- their $\\sigma_r$ is identified from the growth transient of the unforced data, which is\n"
            "  infeasible here (shock-formation transient, quasi-steady identification); the radial relaxation\n"
            "  scale $s$ takes its role and is identified from the bounded near-resonant response (step 2);",
    },
}

# the catalogue-variant prose blocks (the padding variants rendered for each configuration)
VARIANT_TEXTS = {
    S_FROM_UNFORCED: {
        "variants_paragraph":
            "The figures are written to the subdirectories `zero_padding/` (4x zero-padded, the catalogue\n"
            "convention) and `no_zero_padding/` (raw resolution, sharp peaks - including the Arnold figures,\n"
            "which are padding-independent and duplicated for a parallel structure), each with its own\n"
            "`slidev/` subdirectory; the tables and this readme stay in the directory itself, while the model\n"
            "spectra caches live in `run/data/model_derived/spectra_model/` under the\n"
            "`spectra_model_s_from_unforced_A<amp>_scaled_zero_padding.npz` names (`..._scaled_no_zero_padding.npz`\n"
            "for the raw-resolution variant).",
        "extrapolation_paths":
            "`zero_padding/extrapolation/` and\n"
            "  `no_zero_padding/extrapolation/frequency_sweep_extrapolation_A{amp}.png`, one per amplitude,\n"
            "  + slidev",
        "stores_section":
            "- `run/data/model_derived/spectra_model/spectra_model_s_from_unforced_A<amp>_scaled_zero_padding.npz`\n"
            "  and `run/data/model_derived/spectra_model/spectra_model_s_from_unforced_A<amp>_scaled_no_zero_padding.npz` -\n"
            "  the two per-variant model stores per amplitude: the spectra of the extended and CFD-length\n"
            "  windows, the peak-to-peak amplitudes and the classifications of both windows, together with\n"
            "  the identified parameters (reused on a re-run with identical parameters, validated against the\n"
            "  sweep grid and the settling discard); the padding variants share the same model coefficients\n"
            "  and differ only in the spectral representation (4x zero-padding against raw resolution);\n"
            "- `cl_decimated` inside both variant stores - the decimated extended-window time series per\n"
            "  case (5 kHz, float32), the master intermediate: the spectra, the classification and every\n"
            "  figure are recomputable from it without any re-solve;",
        "persist_paragraph":
            "The model spectra and classifications are persisted to\n"
            "`run/data/model_derived/spectra_model/spectra_model_s_from_unforced_A{amplitude}_scaled_zero_padding.npz`\n"
            "and `..._scaled_no_zero_padding.npz` (together with the identified parameters); on a re-run with\n"
            "identical parameters they are reused instead of re-solved.",
    },
    S_FROM_RESONANT_BALANCE: {
        "variants_paragraph":
            "The figures are written to the subdirectory `zero_padding/` (4x zero-padded, the catalogue\n"
            "convention), with its own `slidev/` subdirectory; the tables and this readme stay in the\n"
            "directory itself. The driven single-case comparisons (`FFT_comparison_*`,\n"
            "`slReconstruction_pitching_*`) live in `no_zero_padding/` with their `slidev/` copies. The\n"
            "model spectra caches live in `run/data/model_derived/spectra_model/` under the\n"
            "`spectra_model_s_from_resonant_balance_A<amp>_scaled_zero_padding.npz` names.",
        "extrapolation_paths":
            "`zero_padding/extrapolation/frequency_sweep_extrapolation_A{amp}.png`, one per amplitude,\n"
            "  + slidev",
        "stores_section":
            "- `run/data/model_derived/spectra_model/spectra_model_s_from_resonant_balance_A<amp>_scaled_zero_padding.npz` -\n"
            "  the model store per amplitude: the spectra of the extended and CFD-length windows, the\n"
            "  peak-to-peak amplitudes and the classifications of both windows, together with the identified\n"
            "  parameters (reused on a re-run with identical parameters, validated against the sweep grid and\n"
            "  the settling discard);\n"
            "- `cl_decimated` inside the store - the decimated extended-window time series per case\n"
            "  (5 kHz, float32), the master intermediate: the spectra, the classification and every figure\n"
            "  are recomputable from it without any re-solve;",
        "persist_paragraph":
            "The model spectra and classifications are persisted to\n"
            "`run/data/model_derived/spectra_model/spectra_model_s_from_resonant_balance_A{amplitude}_scaled_zero_padding.npz`\n"
            "(together with the identified parameters); on a re-run with identical parameters they are\n"
            "reused instead of re-solved.",
    },
}


def fmt_match(match: dict) -> str:
    """
    Format the per-case comparison table of a classification match (the mismatches flagged).

    :param match: match report of ``fit_f1_2`` or ``fit_f2_1``
    :type match: dict
    :return: the markdown table
    :rtype: str
    """
    rows = ["| $A_p$ [deg] | $f_p$ [Hz] | CFD branch | model branch |",
            "|---|---|---|---|"]
    mismatches = 0
    for d in match["details"]:
        flag = "" if (not d["excluded"] and d["cfd"] == d["model"]
                      and d["cfd"] in ("quasi", "1:1", "2:1", "1:2", "other")) else " **"
        if flag:
            mismatches += 1
        if d["excluded"] or d["cfd"] != d["model"]:
            rows.append(f"| {d['amplitude']:.3f} | {d['f_p']:.0f} | {d['cfd']} | "
                        f"{d['model']} |{flag}")
    rows.insert(2, f"\n(residual mismatches at the identified coefficient: {mismatches}; "
                   f"** marks them, excluded = degenerate case)\n")
    return "\n".join(rows)


def fmt_match_desc(match: dict, symbol: str, value: float, sub_freqs: list[float]) -> str:
    """
    Method-conditional identification prose shared by the 2:1 and 1:2 sections.

    :param match: match report of ``fit_f1_2`` or ``fit_f2_1``
    :type match: dict
    :param symbol: the LaTeX symbol of the identified coefficient
    :type symbol: str
    :param value: the identified coefficient value in [1/(s deg)]
    :type value: float
    :param sub_freqs: the sub-grid pitching frequencies of the match in [Hz]
    :type sub_freqs: list[float]
    :return: the markdown prose
    :rtype: str
    """
    interval = f"[{match['lower']:.2f}, {match['upper']:.2f}]"
    subs = ", ".join(f"{f_p:g}" for f_p in sub_freqs)
    if match.get("method") == "geometric_midpoint":
        return (f"The constraints are consistent and give the admissible interval {interval} "
                f"1/(s deg), so the geometric midpoint identifies the coefficient directly, "
                f"${symbol}$ = {value:.4e} 1/(s deg), without a candidate scan. The model is "
                f"still evaluated once at that coefficient over the sub-grid "
                f"$f_p \\in [{subs}]$ Hz (5 kHz evaluation, degenerate cases excluded); the "
                f"per-case comparison below is a consistency check only and its loss does "
                f"not enter the identification.")
    losses = ", ".join(f"{loss:g}" for loss in match["losses"])
    return (f"The bounds do not define a consistent interval, so the upper end is replaced by "
            f"a placeholder box around the lower bound, {interval} 1/(s deg), and the "
            f"coefficient is refined by a classification match: the model is classified over "
            f"the sub-grid $f_p \\in [{subs}]$ Hz for nine log-spaced candidates (5 kHz "
            f"evaluation, degenerate cases excluded) and compared case by case with the "
            f"deployed CFD classification. The candidate with the minimal mismatch count is "
            f"selected; exact ties are broken by the candidate closest to the geometric "
            f"midpoint of the box (the loss is a step function with plateaus). Candidate "
            f"losses: [{losses}]; ${symbol}$ = {value:.4e} 1/(s deg).")


def write_readme(runtime: float, n_cases: int, lam: float, omega: float, beta: float,
                 f1_1: float, widths11: list[dict], f1_2: float, match12: dict, f2_1: float,
                 match21: dict, f0_1: float, f0_0: float, nonres: list[dict], relax: float,
                 a_b0: float, fit_rmse: float, timing: dict, counts: list[dict],
                 tau_settle: int, configuration: str, out_dir: str) -> None:
    r"""
    Write the readme of the extended-model analysis (model documentation, the model extensions,
    the identification procedures with the measured intervals and tables, the relation to
    Herrmann et al. 2020 and the measured runtime) to the extended catalogue directory in the
    plots tree.

    :param runtime: measured total wall time of the identification, the sweep and the plots in [s]
    :type runtime: float
    :param n_cases: number of computed (amplitude, frequency) cases
    :type n_cases: int
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: fitted circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified magnitude of the first-harmonic direct drive :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param widths11: per-amplitude 1:1 tongue-width table of ``fit_f1_1``
    :type widths11: list[dict]
    :param f1_2: identified magnitude of the second-harmonic direct drive :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param match12: match report of ``fit_f1_2``
    :type match12: dict
    :param f2_1: identified magnitude of the conjugate coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param match21: match report of ``fit_f2_1``
    :type match21: dict
    :param f0_1: identified magnitude of the sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f0_0: nonresonant correction used in the model :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param nonres: nonresonant diagnostic rows of ``measure_nonresonant``
    :type nonres: list[dict]
    :param relax: identified radial relaxation scale :math:`s`
    :type relax: float
    :param a_b0: physical buffet-line amplitude of the unpitched reference in [-]
    :type a_b0: float
    :param fit_rmse: RMSE of the unforced reconstruction on the quasi-steady window in [-]
    :type fit_rmse: float
    :param timing: wall-time breakdown of the phases ("unforced", "nonresonant", "widths",
                   "relaxation", "match_12", "match_21", "sidebands", "sweep", "plots") in [s]
    :type timing: dict
    :param counts: per-amplitude locked-case counts (model extended window, model CFD-length
                   window, CFD deployed classification)
    :type counts: list[dict]
    :param tau_settle: settling discard in :math:`\tau` (the window shift)
    :type tau_settle: int
    :param configuration: the configuration name (selects the route-conditional prose)
    :type configuration: str
    :param out_dir: the catalogue output directory
    :type out_dir: str
    :return: None
    :rtype: None
    """
    route = ROUTE_TEXTS[configuration]
    variant = VARIANT_TEXTS[configuration]
    coefficients_filename = basename(COEFF_CSV_SUBPATHS[configuration])
    # derived quantities and pre-formatted tables for the documentation
    t_start = (TSTAR_START + tau_settle) * CHORD / U_INF
    t_end = (TSTAR_END + tau_settle) * CHORD / U_INF
    t_window = t_end - t_start
    delta_f = 1.0 / t_window
    r_star = np.sqrt(lam)
    f_lc = omega / (2.0 * np.pi)
    k1_up = f1_1 * np.sqrt(1.0 + beta**2) / (4.0 * np.pi * r_star)
    k2 = f1_2 * np.sqrt(1.0 + beta**2) / (8.0 * np.pi * r_star)
    k3 = f2_1 * np.sqrt(1.0 + beta**2) / (2.0 * np.pi)

    widths_table = ["| $A_p$ [deg] | half-width (span/2) [Hz] | half-width (upper edge) [Hz] | slope [Hz/deg] |",
                    "|---|---|---|---|"]
    for row in widths11:
        widths_table.append(f"| {row['amplitude']:.3f} | {row['half_width_span']:.2f} | "
                            f"{row['half_width_upper']:.2f} | {row['upper_slope']:.2f} |")
    widths_table = "\n".join(widths_table)

    nonres_table = ["| $A_p$ [deg] | $r_0'/r_0$ (mean over far-detuned cases) | std | n |",
                    "|---|---|---|---|"]
    for row in nonres:
        nonres_table.append(f"| {row['amplitude']:.3f} | {row['radius_ratio_mean']:.3f} | "
                            f"{row['radius_ratio_std']:.3f} | {row['n_cases']} |")
    nonres_table = "\n".join(nonres_table)

    readme = rf"""# Synchronization analysis - extended Stuart-Landau model (Herrmann et al. 2020)

Synthetic $c_L$ spectra and synchronization maps from the **extended** forced Stuart-Landau model
of Herrmann, Oswald, Semaan & Brunton (2020, *Modeling synchronization in forced turbulent
oscillator flows*, Commun. Phys. 3:195): nonharmonic forcing with per-harmonic couplings, the
conjugate/parametric coupling and the nonresonant correction are included, and the model cases
are classified with the deployed frequency-locking criterion of `urans_locking_classification`.
__CONFIG_PARAGRAPH__

__VARIANTS_PARAGRAPH__

Runtime of the catalogue run: __TOTAL_RUNTIME__ s for __N_CASES__ cases, $\approx$
__MEAN_RUNTIME__ s per case (the readme is written by
`modeling_synchronization/write_extended_readme.py`). Phase wall times: unforced fit
__T_UNFORCED__ s, nonresonant diagnostic __T_NONRES__ s, tongue-width identification
__T_WIDTHS__ s, relaxation calibration __T_RELAX__ s, 2:1 classification match __T_MATCH12__ s,
1:2 constraint interval __T_MATCH21__ s, sideband calibration __T_SIDEB__ s, sweep and
classification __T_SWEEP__ s, plots and tables __T_PLOTS__ s. The identification intermediates
and tables are persisted under
`run/data/model_derived/stuart_landau_extended/{configuration}/`, the coefficients CSV under
`run/data/model_derived/identified_coefficients/`, and the model spectra stores under
`run/data/model_derived/spectra_model/` (see the file list below).

## Governing equation

$$\dot z = \left(s(\lambda - |z|^2) + i[\omega + s\beta(|z|^2-\lambda)]\right) z
  + \varepsilon F^0_0 z + \varepsilon \sin(\omega_p t)\left(F^0_1 z + F^1_1 + F^2_1 \bar z\right)
  + \varepsilon \sin(2 \omega_p t)\, F^1_2, \qquad c_L(t) = \bar c_L + \operatorname{{Re}} z(t)$$

with $\varepsilon = A_p$ the pitching amplitude and $\omega_p = 2 \pi f_p$; this is Herrmann et
al.'s Eq. (4) (their Eq. (2) with the ansatz $g = \varepsilon \sum_m (\hat F^0_m A + \hat F^1_m +
\hat F^2_m \bar A) e^{{i m \omega_f t}}$, their Eq. (3)) truncated after the second harmonic and
written for the real sinusoidal pitching drive ($\sin(m \omega_p t)$ instead of the rotating
$e^{{i m \omega_f t}}$; all coefficients real, phases zero - the spectra constrain magnitudes
only). The terms and their roles:

- $F^1_1$ (direct drive, 1st harmonic, hierarchy level 2): forced response at $f_p$, 1:1 tongue
  around $f_p \approx f_b$;
- $F^1_2$ (direct drive, 2nd harmonic - the **nonharmonic-forcing extension**, hierarchy of their
  Eq. (3)): response at $2 f_p$ and the **2:1 superharmonic tongue** around $f_p \approx f_b/2$,
  a superharmonic response;
- $F^0_1 z$ (quadratic interaction, hierarchy level 3, "quadratic interactions are the fundamental
  mechanism for energy transfer in fluid flows"): sum and difference sidebands $f_b \pm f_p$;
- $F^2_1 \bar z$ (conjugate/parametric coupling, third term of their Eq. (4)): parametric pumping
  at $\omega_p$, **1:2 subharmonic tongue** (response at $f_p/2$) around $f_p \approx 2 f_b$ - the
  CFD classification shows this tongue at $f_p = 28$ Hz for $A_p/\alpha_0 \geq 0.20$, so the term
  is *identified from the data*;
- $F^0_0 z$ (constant parametric term): nonresonant modification of the limit cycle (their Eq. (12));
- higher harmonics ($m \geq 3$) and $F^0_m$ ($m \geq 2$) are set to zero: no resolvable $3{{:}}1$
  or higher tongue in the CFD classification, and the $F^0_m$ terms with $m \geq 1$ average out of
  the long-term response (their averaging analysis) - $F^0_1$ is retained for the sidebands only.

## Identification on real CFD data

The unforced parameters are identified from the unpitched simulation
`URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh`, $\tau > __TAU_UNPITCHED_FIT__$:
$\lambda = r_*^2$ from the mean envelope, $\omega$ from the total phase accumulation, the
isochronous case $\beta = 0$; reconstruction RMSE __FIT_RMSE__. The fit window starts later
than the catalogue convention ($\tau > 300$): the unpitched settling tail still present at
$\tau = 143$ biases $\lambda$ low (~1.5 %) and contaminates the phase-accumulation frequency
(~0.24 Hz). __S_INTRO__

**Settling-transient handling of the model windows.** The model starts on the *unforced* limit
cycle with the drive switching on at $t = 0$, so its state must first relax onto the driven
quasiperiodic state (amplitude time constant $1/(2 s \lambda)$ = __RELAX_TIME__ s at the
identified $s$). The analysis windows therefore open __TAU_SETTLE__ $\tau$ (= 6 amplitude
relaxation times) after the drive-on: the residual transient at the window start is below
0.05 %, matching the fully settled CFD windows (which discard their own transient, $\tau < 150$).
Without this discard the buffet line splits into satellites spaced at the relaxation rate
(~0.33 Hz) and the apparent peak positions wobble - the model transient is spectrally *visible*
(deterministic clean signal) where the CFD transient is masked by the turbulent floor. The
model record lengths match the URANS record lengths.

1. **$F^1_1$ from the 1:1 tongue widths** (their Eqs. (7)/(17) inverted): the locked cases of the
   1:1 branch of the deployed CFD classification (`spectral.csv` in
   `model_derived/locking_table/`) give the tongue
   half-widths $\Delta f_1(A_p)$; the coefficient follows from the regression through the origin
   of the half-widths against $\varepsilon = A_p$:

   $$\Delta f_1 = \frac{{\varepsilon |F^1_1| \sqrt{{1 + \beta^2}}}}{{4 \pi r_0'}}
     \quad \Rightarrow \quad F^1_1 = \frac{{4 \pi r_0' k_1}}{{\sqrt{{1 + \beta^2}}}}, \qquad r_0' = r_* = \sqrt{{\lambda}},$$
   (the factor 2 relative to Herrmann et al.'s Eq. (7) accounts for the real-sine
   forcing: the resonant Fourier component of $\varepsilon\sin(\omega_p t)$ has
   magnitude $\varepsilon/2$).

   using the **upper edge** of the tongue (uncontaminated; the lower edge merges with the 2:1
   tongue at $f_p \approx f_b/2$, where the deployed classification counts the merged region as
   1:1 whenever the forced line dominates, which inflates the span). Slope $k_1$ =
   __K1_UP__ Hz/deg (upper edge) vs __K1_SPAN__ Hz/deg (span/2):

   __WIDTHS11_TABLE__

__S_STEP__

3. **$F^1_2$ from the 2:1 tongue** (their Eq. (17) with $n = 2$): the constraint interval of the
   symmetric-tongue slope comes from the locked/unlocked non-degenerate 2:1 cases below the center
   $f_b/2$. __MATCH12_DESC__

   __MATCH12_TABLE__

4. **$F^2_1$ from the 1:2 tongue** (their Eq. (21) with $n = 1$): the constraint interval around
   the center $2 f_b$ is computed from the non-degenerate 1:2 cases below the center (the
   degenerate case $f_p = 29$ Hz, $f_p/2$ within $1/T$ of $f_b$, is excluded on both sides).
   __MATCH21_DESC__

   __MATCH21_TABLE__

5. **$F^0_1$ from the sidebands** (case __CALIB_CASE__, $\tau > __TAU_FORCED__$): with all
   tongue-driving coefficients fixed, the sideband coupling is calibrated on the sum and
   difference sideband amplitudes ($f_b \pm f_p$) of the calibration case (Nelder-Mead on the
   squared log-ratios). The direct-drive response $a_p$ is
   deliberately NOT part of the loss: it is set by $F^1_1$, which is identified from the tongue
   widths (see the finite-record caveat below).

6. **$F^0_0$ diagnostic** (their Eq. (12)): the modified limit-cycle radius $r_0'$ is measured
   from the buffet-line amplitude of the far-detuned CFD cases ($f_p$ = __NONRES__ Hz, high side -
   the forced line and its skirt lie outside the $\pm 0.4$ Hz window around $f_b$), referenced to
   the unpitched line amplitude __A_B0__:

   __NONRES_TABLE__

   The radius modification is not a constant per unit amplitude (it grows nonlinearly with
   $\varepsilon$, consistent with the energy redistribution into the sideband families rather than
   with a linear correction of the radial growth), so the model is run with $F^0_0$ = __F0_0__
   and this diagnostic is documented instead. The corresponding frequency shift is within the
   measurement scatter of the line positions.

| symbol | identified value | meaning |
|---|---|---|
| $\lambda$ | __LAMBDA__ | squared limit-cycle radius; amplitude $\sqrt{{\lambda}}$ = __LC_AMPLITUDE__ |
| $\omega$ | __OMEGA__ rad/s (limit cycle at $f_{{LC}}$ = __F_LC__ Hz, cf. $f_b$ = 14.67493 Hz) | circular frequency parameter |
| $\beta$ | 0 (isochronous) | dimensionless ratio $-l_i/l_r$; the chirp diagnostic shows no significant amplitude dependence |
| $F^1_1$ | __F1_1__ 1/(s deg) | direct drive, 1st harmonic (1:1 tongue, response at $f_p$) |
| $F^1_2$ | __F1_2__ 1/(s deg) | direct drive, 2nd harmonic (2:1 tongue, response at $2 f_p$) |
| $F^2_1$ | __F2_1__ 1/(s deg) | conjugate/parametric coupling (1:2 tongue, response at $f_p/2$) |
| $F^0_1$ | __F0_1__ 1/(s deg) | quadratic sideband coupling (sidebands $f_b \pm f_p$) |
| $F^0_0$ | __F0_0__ (fixed) | fixed to zero in this run; the diagnostic shows an amplitude-dependent radius effect and does not fit a coefficient |
| $s$ | __RELAX__ | radial relaxation scale; amplitude relaxation time $1/(2 s \lambda)$ = __RELAX_TIME__ s |

Tongue slopes of the identified model (half-width per unit pitching amplitude, analytic):
1:1 $k_1$ = __K1_UP__ Hz/deg, 2:1 $k_2 = |F^1_2| \sqrt{{1+\beta^2}}/(8 \pi r_*)$ = __K2__ Hz/deg,
1:2 $k_3 = |F^2_1| \sqrt{{1+\beta^2}}/(2 \pi)$ = __K3__ Hz/deg.

Locked-case counts of the classification (deployed criterion; the model counts are pure
predictions of the identified model):

__COUNTS_TABLE__

## Relation to Herrmann et al. (2020)

- code variables: $\lambda=r_0^2=\sigma_r/l_r$, $s=l_r$,
  $\omega=\omega_0=\sigma_i-l_i\lambda$, and $\beta=-l_i/l_r$; hence
  $\dot\theta=\omega+s\beta(r^2-\lambda)$ and $\sqrt{{1+\beta^2}}=\sqrt{{1+(l_i/l_r)^2}}$;
- model: their Eq. (4) truncated after the second harmonic, written for the real sinusoidal
  pitching drive with $F^0_m = 0$ ($m \geq 2$) and real coefficients (see the governing equation);
- their Eq. (7)/(17): $\Delta_1 = \varepsilon |F^1_n| \sqrt{{1 + (l_i/l_r)^2}} / (n r_0')$ - the
  $n{{:}}1$ lock-on half-width in the forcing frequency, used to identify $F^1_1$ (step 1) and to
  bound $F^1_2$ (step 3); with $\beta = 0$ and $l_r = 1$ (normalized coefficients) the slope
  relations above result;
- their Eq. (8)/(21): $\Delta_2 = 2 \varepsilon |F^2_n| \sqrt{{1 + (l_i/l_r)^2}} / n$ - the
  $n{{:}}2$ subharmonic lock-on half-width, used to identify $F^2_1$ (step 4);
- their Eq. (12): $r_0'^2 = r_0^2 + \varepsilon \hat F^0_0 / l_r$ and
  $\omega_0' = \omega_0 - \varepsilon \hat F^0_0 l_i / l_r$ - the nonresonant modification of the
  limit cycle, diagnosed in step 6;
__S_RELATION__
- their identification uses the widths of the lock-on regions (their Fig. 4 procedure) - here the
  same feature-based idea is applied to the deployed frequency-locking classification of the CFD
  sweep; a consistent constraint interval is reduced to its geometric midpoint, and a
  classification match decides only when the interval is contradictory or open (1 Hz grid
  quantization).

## Model dynamics

- outside the tongues the motion is quasiperiodic: peaks at $f_b$ and $f_p$ plus the mixing
  products $f_p \pm f_b$ (sidebands, from $F^0_1$);
- inside the 1:1 tongue: single peak at $f_p$, buffet peak suppressed;
- inside the 2:1 tongue ($f_p \approx f_b/2$): response locked at $2 f_p$ (the CFD
  branch observed at $f_p = 6, 7$ Hz for $A_p/\alpha_0 \geq 0.15$);
- inside the 1:2 tongue ($f_p \approx 2 f_b$): subharmonic response at $f_p/2$ (the CFD
  branch observed at $f_p = 28$ Hz for $A_p/\alpha_0 \geq 0.20$);
- the forced response stays bounded near the resonances (the limit cycle saturates the growth);
- near the tongue edges the pull-in transient slows down (critical slowing down) and can exceed
  the record length, so the spectra there show beats instead of fully locked lines.

## Numerical setup and post-processing

- integration: `scipy.integrate.solve_ivp` (DOP853, rtol = 1e-8, atol = 1e-10) of the real 2D
  system, from $t = 0$ on a uniform grid with $\Delta t = 10^{{-6}}$ s (tongue classification
  checks and fallback matches at $2 \times 10^{{-4}}$ s, admitted by the criterion band), initial
  condition on the limit cycle $z(0) = \sqrt{{\lambda}}$;
- quasi-steady window: the standalone waterfall evaluates $\tau = t U_\infty / c \in
  (__TAU_START__, __TAU_END__]$ ($t \in (__T_START_S__, __T_END_S__]$ s, $T$ = __T_WINDOW_S__ s,
  $\Delta f \approx __DELTA_F__$ Hz); the side-by-side comparisons use the settled CFD-length
  window $(__TAU_START__, __TAU_CFD_END__]$ for the model against $[150, 678]$ for the CFD (same
  record length; the model window is shifted by the settling discard __TAU_SETTLE__ $\tau$);
- frequency grid: __N_CASES__ model cases (8 amplitudes x 313 pitching frequencies, 1 - 40 Hz in
  0.125 Hz steps) against the 27 CFD cases (1 Hz steps) per amplitude;
- spectra: `utils.compute_fft` (Welch periodogram, boxcar, 4x zero-padding), scaled with the fixed
  unpitched reference energy - the shared spectrum pipeline of the model modules
  (`utils.compute_spectrum`);
- classification: `utils.classify_locking` - the frequency-locking criterion of Herrmann et al.
  (2020) as deployed in `urans_locking_classification` (band $[0.5, 1.8] f_b$, forced-family
  isolation, dominant-peak branch, phase-drift test, degeneracy flag); the CFD panel of every
  comparison is loaded from the deployed criterion table (`spectral.csv` in
  `model_derived/locking_table/`, 64 of 135 cases locked), so
  both sides of every comparison use one and the same criterion;
- waterfalls and response surfaces: the catalogue layout of `post_processing/plot_frequency_sweep.py`
  (paper + slidev variants, `_no_lines` versions);
- mean frequency response (`mean_frequency_response_comparison.png`, plus a `_no_lines`
  variant without the rational reference lines, as for the waterfalls): $f_{{c_L}}/f_b$
  over $f_p/f_b$, one panel per amplitude - the CFD markers (locked/unlocked) against the model
  line (their Fig. 5c,d);
- mean amplitude response (`mean_amplitude_response_comparison.png`): the dominant-band
  line amplitude $r_{{c_L}}$ over $f_p/f_b$ - the resonance curves (their Fig. 5a,b);
- analytic Arnold tongues (`Arnold_tongue_analytic_CFD.png`): the lock-on regions of the identified
  model (wedges $f_p = (f_0' \pm k \varepsilon)/n$ with the slopes above) overlaid with the locked
  CFD cases (their Fig. 5e,f), without in-figure tongue labels (the wedges are identified in the
  captions);
- extrapolation demonstration (__EXTRAPOLATION_PATHS__):
  the model waterfall over the EXTENDED sweep grid $f_p \in [1, 40]$ Hz with the
  CFD-identified range $[3, 29]$ Hz marked (blue) vs the extrapolated regions (orange) -
  demonstrates the 1:2 tongue completion around $2 f_b = 29.35$ Hz (the upper flank the CFD
  sweep never reached) and the low-frequency behavior; the comparison waterfalls use the same
  extended grid for the model panel, so the model contour fills the same visual range as the
  CFD panel (removing the pcolormesh cell-width artifact at the domain edge);
- single-spectrum comparison (`FFT_comparison_fp0.27_A0.350.{{png,pdf}}` in `no_zero_padding/`):
  the raw (unscaled) spectra WITHOUT zero-padding ($\Delta f = 1/T$) of one URANS case and the
  extended model at $f_p / f_b = 0.27$ ($A_p = 0.35$ deg, $f_p = 4$ Hz), plotted in the
  `results_fft_low_frequency` style of `analyze_forces.ipynb` (Strouhal number abscissa,
  logarithmic with the 1-2-5 ticks $0.01 \ldots 0.4$ and the limits $Sr \in [0.01, 0.4]$,
  PSD ordinate logarithmic in $[10^{{-8}}, 2 \times 10^{{-2}}]$, the default color cycle, the
  notebook case label $f_p / f_b = 0.27$, red triadic markers - filled $\times$ for $n f_p$,
  open circle/diamond/square for $n f_b$, $n f_b \pm f_p$ and $f_b - 2 f_p$ - at the local
  maxima of both spectra, labeled once) - rendered by
  `post_processing/plot_fft_spectrum.py`; note that the raw peak heights
  depend on the line width, so positions and relative content are comparable, not the absolute
  peak levels;
- tables: `locking_table_model.csv` (model classification, CFD-length window, same column
  dictionary as the deployed CFD table) under
  `run/data/model_derived/stuart_landau_extended/{configuration}/` and the coefficients CSV
  under `run/data/model_derived/identified_coefficients/`.

## Expected vs. observed pattern and caveats

- the model reproduces the 1:1 tongue with linearly scaling width and adds the 2:1 tongue and the
  1:2 tongue from the identified $F^1_2$ and $F^2_1$ - directly comparable against the deployed
  CFD classification in the Arnold tongue diagrams;
- **finite-record width bias**: the width-based $F^1_1$ = __F1_1__ 1/(s deg); with only ~32
  $f_b$ cycles per record the pull-in transient (critical slowing down) keeps the measured
  tongue narrower than the asymptotic one, while the far-detuned response amplitude is a bounded
  steady-state feature - the width-based identification and an amplitude-based calibration
  bracket the true coefficient; the width-based value is the record-matched one (model and CFD
  are evaluated on the same record length), so the model reproduces the *measured* CFD tongue;
  an amplitude-based calibration would reproduce the far-detuned response amplitude. The model
  $a_p(f_p)$ away from the calibration case is therefore expected to undershoot the CFD level;
- the (0.35 deg, $f_p = 7$ Hz) CFD case is classified drift-fail (dominant line at $f_b$, 4.6 %
  above $2 f_p$) while the linear tongue width would include it at larger amplitudes - the
  classification match resolves this tension in favor of the locked cases at larger amplitudes
  (see the match tables above);
- the merged 1:1/2:1 region at $f_p \approx 0.5 f_b$: the deployed CFD classification counts the
  merged region as 1:1 whenever the forced line dominates, while the model (symmetric tongues)
  classifies the same cases 2:1 there - both locked, branch mismatch (weight 0.5 in the match);
- the far-detuned buffet-line amplitude decreases with amplitude (down to $\approx 0.6 r_*$ at
  $A_p = 0.875$ deg) - not representable by a constant $F^0_0$ (diagnostic above); the model
  therefore overpredicts the far-detuned buffet line at the largest amplitudes;
- no 3:1 or higher tongues are implemented (no resolvable CFD evidence on this grid; the $f_p = 5$
  Hz CFD cases sit at the triadic coincidence $3 f_p \approx f_b$ and are classified "other");
- **red crosses inside the analytic 2:1 wedge** (`Arnold_tongue_analytic_CFD.png`): the wedges are the
  asymptotic lock-on regions (infinite averaging), while the CFD records hold ~32 $f_b$ cycles -
  near the wedge edge the pull-in transient (critical slowing down) exceeds the record, so a
  solution that exists is not established (or verifiable) within the measurement. The three
  crosses inside the 2:1 wedge ($A_p = 0.175/0.35$ deg at $f_p = 7$-$8$ Hz, wedge margins
  11-55 %) are such pull-in cases; from $A_p = 0.525$ deg the margins exceed the record and the
  cases lock (the onset row is where record length and tongue width cross over). Above the wedge
  center the 1:1 and 2:1 tongues overlap and the direct forced line at $f_p$ wins the dominance
  contest, so locked cases there are labeled 1:1 (blue, different branch). The model pulls in
  faster than the turbulent CFD (deterministic dynamics, on-limit-cycle initial condition) and
  classifies the near-edge cases as locked - the residual mismatches of
  `classification_match_12.csv`.

## Intermediate data files

- `run/data/model_derived/identified_coefficients/{coefficients_filename}` - the identified
  coefficients (symbol, value, unit, meaning, identification);
- `run/data/model_derived/stuart_landau_extended/{configuration}/tongue_widths_cfd.csv` - the
  measured 1:1 tongue half-widths per amplitude (identification data of $F^1_1$, from the
  deployed CFD classification);
- `run/data/model_derived/stuart_landau_extended/{configuration}/classification_match_12.csv` /
  `classification_match_21.csv` - the full reports of the 2:1 and 1:2 identifications: constraint
  interval, candidate rows with losses (nine log-spaced scan rows for a contradictory or open
  interval, the single geometric-midpoint row for a consistent interval), and the per-case
  comparison at the identified coefficient;
- `run/data/model_derived/stuart_landau_extended/{configuration}/nonresonant_diagnostic.csv` -
  the $F^0_0$ diagnostic: per-case physical buffet-line amplitude, radius ratio $r_0'/r_0$ and
  parabolic line position of the far-detuned cases, plus the per-amplitude summary;
- `run/data/model_derived/stuart_landau_extended/{configuration}/identification_report.json` -
  the complete machine-readable log of the identification (parameters, intervals, candidate
  losses, match comparisons, counts, timings);
- `run/data/model_derived/stuart_landau_extended/{configuration}/locking_table_model.csv` - the
  model classification of every case (CFD-length window, same column dictionary as the deployed
  CFD table);
- `run/data/model_derived/stuart_landau_extended/{configuration}/identification/identification_data.json`
  - the identification case sets of the step map;
- `run/data/model_derived/stuart_landau_extended/{configuration}/integration/driven_trajectory_A0.350_f{{4,25}}.npz`
  - the 1 MHz driven single-case trajectories of the two comparison cases;
- `run/data/model_derived/stuart_landau_extended/{configuration}/sweep_response_intermediates.npz`
  - the model response curves per amplitude (consumed by the mean-response renderers);
__STORES_SECTION__
- `--fits-only` (CLI flag) runs the identifications only and writes the
  coefficient outputs, skipping the sweep and the figures (smoke test).

## How to run

```
pitching_venv/bin/python modeling_synchronization/stuart_landau_model_extended.py --configuration {configuration}
pitching_venv/bin/python modeling_synchronization/write_extended_readme.py --configuration {configuration}
```

__PERSIST_PARAGRAPH__ The CFD cache and the unpitched forces are read from the local
copies in `run/data/` (so the analyses run without the external drive mounted), and the
criterion table is read from `model_derived/locking_table/spectral.csv`.
"""
    readme = readme.replace("__TOTAL_RUNTIME__", f"{runtime:.1f}")
    readme = readme.replace("__MEAN_RUNTIME__", f"{runtime / n_cases:.2f}")
    readme = readme.replace("__N_CASES__", str(n_cases))
    readme = readme.replace("__T_START_S__", f"{t_start:.4f}")
    readme = readme.replace("__T_END_S__", f"{t_end:.4f}")
    readme = readme.replace("__TAU_START__", f"{TSTAR_START + tau_settle:.0f}")
    readme = readme.replace("__TAU_CFD_END__", f"{TSTAR_CFD_END + tau_settle:.0f}")
    readme = readme.replace("__TAU_END__", f"{TSTAR_END + tau_settle:.0f}")
    readme = readme.replace("__TAU_SETTLE__", f"{tau_settle:d}")
    readme = readme.replace("__TAU_UNPITCHED_FIT__", f"{TAU_FIT_UNPITCHED:.0f}")
    readme = readme.replace("__T_WINDOW_S__", f"{t_window:.4f}")
    readme = readme.replace("__DELTA_F__", f"{delta_f:.4f}")
    readme = readme.replace("__TAU_FORCED__", f"{TAU_FIT_UNPITCHED:.0f}")
    readme = readme.replace("__CALIB_CASE__", CALIB_CASE)
    readme = readme.replace("__RES_CASE__", RES_CASE)
    readme = readme.replace("__LAMBDA__", f"{lam:.4e}")
    readme = readme.replace("__LC_AMPLITUDE__", f"{r_star:.4f}")
    readme = readme.replace("__OMEGA__", f"{omega:.4f}")
    readme = readme.replace("__F_LC__", f"{f_lc:.4f}")
    readme = readme.replace("__K1_UP__", f"{k1_up:.2f}")
    k1_span = float(sum(w["amplitude"] * w["half_width_span"] for w in widths11)
                    / sum(w["amplitude"]**2 for w in widths11))
    readme = readme.replace("__K1_SPAN__", f"{k1_span:.2f}")
    readme = readme.replace("__WIDTHS11_TABLE__", widths_table)
    readme = readme.replace("__F1_1__", f"{f1_1:.4e}")
    readme = readme.replace("__F1_2__", f"{f1_2:.4e}")
    readme = readme.replace("__INTERVAL12__", f"[{match12['lower']:.2f}, {match12['upper']:.2f}]")
    readme = readme.replace("__F2_1__", f"{f2_1:.4e}")
    readme = readme.replace("__INTERVAL21__", f"[{match21['lower']:.2f}, {match21['upper']:.2f}]")
    readme = readme.replace("__F0_1__", f"{f0_1:.4e}")
    readme = readme.replace("__F0_0__", f"{f0_0:.1f}")
    readme = readme.replace("__K2__", f"{k2:.2f}")
    readme = readme.replace("__K3__", f"{k3:.2f}")
    readme = readme.replace("__NONRES__", ", ".join(f"{v:.0f}" for v in NONRES_FREQS))
    readme = readme.replace("__A_B0__", f"{a_b0:.4f}")
    readme = readme.replace("__NONRES_TABLE__", nonres_table)
    readme = readme.replace("__CONFIG_PARAGRAPH__", route["config_paragraph"])
    readme = readme.replace("__S_INTRO__", route["s_intro"])
    readme = readme.replace("__S_STEP__", route["s_step"])
    readme = readme.replace("__S_RELATION__", route["s_relation"])
    readme = readme.replace("__VARIANTS_PARAGRAPH__", variant["variants_paragraph"])
    readme = readme.replace("__EXTRAPOLATION_PATHS__", variant["extrapolation_paths"])
    readme = readme.replace("__STORES_SECTION__", variant["stores_section"])
    readme = readme.replace("__PERSIST_PARAGRAPH__", variant["persist_paragraph"])
    readme = readme.replace("__MATCH12_DESC__",
                            fmt_match_desc(match12, "F^1_2", f1_2, SUB_FREQS_12))
    readme = readme.replace("__MATCH21_DESC__",
                            fmt_match_desc(match21, "F^2_1", f2_1, SUB_FREQS_21))
    readme = readme.replace("__MATCH12_TABLE__", fmt_match(match12))
    readme = readme.replace("__MATCH21_TABLE__", fmt_match(match21))
    readme = readme.replace("__RELAX__", f"{relax:.4e}")
    readme = readme.replace("__RELAX_TIME__", f"{1.0 / (2.0 * relax * lam):.4f}")
    readme = readme.replace("__FIT_RMSE__", f"{fit_rmse:.3e}")

    timing_map = {"unforced": "__T_UNFORCED__", "nonresonant": "__T_NONRES__", "widths": "__T_WIDTHS__",
                  "relaxation": "__T_RELAX__", "match_12": "__T_MATCH12__", "match_21": "__T_MATCH21__",
                  "sidebands": "__T_SIDEB__", "sweep": "__T_SWEEP__", "plots": "__T_PLOTS__"}
    for phase, placeholder in timing_map.items():
        readme = readme.replace(placeholder, f"{timing.get(phase, 0.0):.1f}")

    counts_table = ["| $A_p/\\alpha_0$ | model, extended window | model, CFD-length window | CFD (deployed) |",
                    "|---|---|---|---|"]
    for row in counts:
        counts_table.append(f"| {row['amplitude'] / ALPHA0_DEG:.2f} | {row['model_ext']} | "
                            f"{row['model_cfd']} | {row['cfd']} |")
    readme = readme.replace("__COUNTS_TABLE__", "\n".join(counts_table))

    with open(join(out_dir, "readme.md"), "w") as f_out:
        f_out.write(readme)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the configuration, the optional roots and the dry-run flag
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Write the extended-model catalogue readme from the "
                                        "persisted identification report.")
    parser.add_argument("--configuration", choices=(S_FROM_UNFORCED, S_FROM_RESONANT_BALANCE),
                        default=S_FROM_UNFORCED,
                        help="the configuration catalogue to document (default: s_from_unforced)")
    parser.add_argument("--output-root", default=None,
                        help="plots root of the extended catalogue (default: the deployed "
                             "run/plots; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root with the model-derived products (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned file without reading, "
                             "computing or writing anything")
    return parser.parse_args()


def main() -> None:
    """
    Resolve the roots, read the persisted identification report and write the catalogue readme,
    or log the plan in the dry run.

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
    logger.info("configuration: %s", args.configuration)

    out_dir = join(output_root, CATALOGUE_SUBDIR, args.configuration)
    report_path = join(data_root, "model_derived", "stuart_landau_extended", args.configuration,
                       "identification_report.json")

    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        if not exists(report_path):
            logger.error("the identification report %s does not exist (run the producer's "
                         "full pipeline first)", report_path)
            raise SystemExit(1)
        logger.info("would write %s", join(out_dir, "readme.md"))
        return

    with open(report_path) as f_in:
        report = load(f_in)
    if "counts" not in report or "n_cases" not in report:
        logger.error("the identification report %s is a fits-only run (no counts and no "
                     "n_cases); run the producer's full pipeline first", report_path)
        raise SystemExit(1)
    coefficients = {row["symbol"]: float(row["value"]) for row in report["coefficients"]}
    unforced = report["unforced"]
    runtime = float(sum(report["timing_s"].values()))
    makedirs(out_dir, exist_ok=True)
    write_readme(runtime, report["n_cases"], unforced["lam"], unforced["omega"],
                 unforced["beta"], coefficients["F1_1"], report["tongue_widths_11"],
                 coefficients["F1_2"], report["match_12"], coefficients["F2_1"],
                 report["match_21"], coefficients["F0_1"], coefficients["F0_0"],
                 report["nonresonant"]["summary"], coefficients["s"], unforced["a_b0"],
                 unforced["fit_rmse"], report["timing_s"], report["counts"],
                 report["tau_settle"], args.configuration, out_dir)
    logger.info("saved %s", join(out_dir, "readme.md"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)-8s %(message)s")
    main()
