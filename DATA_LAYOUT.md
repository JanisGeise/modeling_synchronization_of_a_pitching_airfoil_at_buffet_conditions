# The data tree layout

This document describes the structure of the data tree, the provenance of every product and
the producer chain that creates them. Every script accepts `--data-root`, so the structure
below is the content of the data root.

## The read-only inputs

| path | content |
|---|---|
| `all_cl_and_ffts_scaled_zero_padding.pt` | the CFD master cache: the raw `cl_inter` lift series and the 4x zero-padded spectra of the 135 URANS sweep cases, keyed by amplitude. Produced once by `analyze_synchronization.ipynb` from the simulation records. |
| `all_cl_and_ffts_no_zero_padding.pt` | the same cases' spectra without zero padding (raw resolution) |
| `all_cl_and_ffts_scaled_no_zero_padding.pt` | the energy-scaled no-padding spectra |
| `URANS_2D_Ma0.73_Re3e6/URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh/postProcessing/forces/` | the unpitched simulation's force records (the input of the unforced identification) |

## The model caches (the data root)

The sweep caches of every model stage live at the data root under
`spectra_model_<tag>_...npz`, where `<tag>` is the configuration name of the producing
model. The current pipeline writes the tags `s_from_unforced` and
`s_from_resonant_balance`; earlier campaign stages used other tags (for example
`single_harmonic` for the linear-ODE stage, `s_growth` and `resonant_balance` for the
pre-refactoring extended runs):

| family | content |
|---|---|
| `spectra_model_<tag>_A<amp>_scaled.npz` | the root cache of one amplitude: the extended-window and CFD-length spectra, the peak-to-peak amplitudes, the classifications of both windows, the full parameter set and the 5 kHz `cl_decimated` master series (everything is recomputable from it without a re-solve) |
| `spectra_model_<tag>_padding_A<amp>_scaled.npz` | the per-variant re-plot cache (the response curves of both windows) |
| `spectra_model_<tag>_padding_A<amp>_no_zero_padding.npz` | the raw-resolution (no zero-padding) re-plot cache |

The caches are the resume mechanism: a re-run with identical parameters reuses them
(validated against the parameter set and the frequency grid), so an interrupted sweep
continues at the next amplitude.

## The model-derived intermediates (`model_derived/`)

One subdirectory per producer, the products named after the producing script:

```
model_derived/
├── locking_table/
│   ├── spectral.csv            the 19-column spectral-peak criterion table
│   │                           (criterion_spectral.py; auto-computed by the extended
│   │                           producer when missing; deterministic)
│   └── hilbert.csv             the complementary Hilbert criterion table
│                               (criterion_hilbert.py; NOT auto-created - created when
│                               the Hilbert study is run)
├── stuart_landau_unforced/     the unforced model's self-describing products
│   │                           (stuart_landau_model_unforced.py; also created by the
│   │                           extended producer's identification step)
│   ├── unforced_identification.json   the fit, the machine isochrony check, the growth
│   │                                  route (lambda_used / lambda_source recorded)
│   └── unforced_growth_fit.npz        the growth-envelope fit data
├── identified_coefficients/    the fitted-parameters CSVs (the machine-readable source
│   │                           of truth; the consumers read the coefficients from here)
│   ├── s_from_unforced.csv     the growth-route configuration
│   └── s_from_resonant_balance.csv   the complementary configuration
├── linear_ODE/                 the linear-ODE stage's cache
├── spectra_model/              the per-amplitude extended-model sweep caches (2026-12-17:
│   │                           moved from the flat data root; exactly two stores per
│   │                           amplitude, named like the all_cl_and_ffts_*_zero_padding.pt
│   │                           master caches; default writes the zero-padding store only,
│   │                           --variants no_zero_padding | both adds the raw-resolution one)
│   ├── spectra_model_<tag>_A<amp>_scaled_zero_padding.npz       the extended-window and CFD-length spectra, the peak-to-peak amplitudes, the classifications of both windows, the full parameter set, tau_settle and the 5 kHz cl_decimated master series
│   └── spectra_model_<tag>_A<amp>_scaled_no_zero_padding.npz    the raw-resolution spectra, the full parameter set, tau_settle and cl_decimated
│   │                           (analyze_synchronization_ode.py)
│   └── spectra_model_linear_ode_A0.350_scaled.npz   the spectra, the classifications and
│                                                   the single-case trajectory
└── stuart_landau_extended/     the extended model's products, one directory per
    │                           configuration
    ├── s_from_unforced/
    │   ├── identification_report.json        the complete machine-readable log of the
    │   │                                     identification (parameters, intervals,
    │   │                                     candidate losses, match comparisons, timings)
    │   ├── identification/
    │   │   └── identification_data.json      the case sets of the identification map
    │   │                                     (consumed by plot_identification_map.py)
    │   ├── integration/
    │   │   ├── driven_trajectory_A0.350_f4.npz    the 1 MHz driven master series of the
    │   │   │                                      f_p/f_b = 0.27 comparison case
    │   │   └── driven_trajectory_A0.350_f25.npz   the same for f_p/f_b = 1.70
    │   │                                     (consumed by plot_fft_spectrum.py and
    │   │                                      plot_sl_reconstruction_pitching.py)
    │   ├── locking_table_model.csv           the model classification of every sweep case
    │   ├── tongue_widths_cfd.csv             the 1:1 tongue widths (the F1_1 data)
    │   ├── classification_match_12.csv       the 2:1 identification report
    │   ├── classification_match_21.csv       the 1:2 identification report
    │   ├── nonresonant_diagnostic.csv        the F0_0 diagnostic
    │   └── sweep_response_intermediates.npz  the model response curves per amplitude
    │                                         (consumed by the mean-response and
    │                                          comparison renderers)
    └── s_from_resonant_balance/              the same layout for the second configuration
```

## Provenance chain

1. `criterion_spectral.py` (or the extended producer, automatically) classifies the 135
   URANS cases -> `model_derived/locking_table/spectral.csv`.
2. `stuart_landau_model_unforced.py` (or the extended producer, automatically) identifies
   the unforced parameters and the growth-route `s` ->
   `model_derived/stuart_landau_unforced/`.
3. `stuart_landau_model_extended.py` runs the extended identification (the tongue widths,
   the two classification matches, the sideband calibration, the two-pass relaxation
   calibration for the resonant-balance route), persists the coefficients CSV and the
   driven trajectories, and integrates the sweep over all amplitudes and frequencies ->
   the model caches and the per-configuration tables, reports and intermediates.
4. The plotting scripts in `post_processing/` read the persisted products and render the
   catalogue; they never integrate, solve or classify.
5. `criterion_hilbert.py` and the `run_sensitivity_*.py` studies re-run parts of the chain
   with alternative criteria or thresholds; they write their packages into their catalogue
   subdirectories.

The Hilbert criterion table is deliberately not created by the extended pipeline: it is a
study input, regenerated by `criterion_hilbert.py` when a Hilbert study is run.

## The model-derived intermediates (2026-12-17 layout, run_tmp)

Everything the model produces lives under `<data-root>/model_derived/`; the sweep caches are
no longer flat at the data root. This section supersedes the flat locations above for every
product written after 2026-12-17 (the deployed `run/data` keeps the historical flat
old-tag caches read-only).

| path | content |
|---|---|
| `model_derived/locking_table/spectral.csv` | the deployed 19-column spectral-peak locking table (producer of `criterion_spectral.py`, pipeline-consumed) |
| `model_derived/locking_table/hilbert.csv` | the complementary Hilbert table (study input) |
| `model_derived/identified_coefficients/<configuration>.csv` | the fitted parameters: `lambda, omega, beta, F1_1, F1_2, F2_1, F0_1, F0_0, s, tau_settle` |
| `model_derived/stuart_landau_unforced/` | the unforced fit products (`unforced_identification.json`, `unforced_growth_fit.npz`) |
| `model_derived/stuart_landau_extended/<configuration>/identification/identification_data.json` | the identification case sets, match reports and early CFD cases (the identification-map renderer reads them) |
| `model_derived/stuart_landau_extended/<configuration>/integration/driven_trajectory_A<amp>_f<fp>.npz` | the single-case 1 MHz `cl` trajectory (`stuart_landau_single_case.py` writes arbitrary cases here) |
| `model_derived/stuart_landau_extended/<configuration>/identification_report.json` | the full-run report (identification + sweep counts + timing); written by full runs only |
| `model_derived/stuart_landau_extended/<configuration>/` tables + `sweep_response_intermediates.npz` | the locking CSV, tongue widths, match CSVs, nonresonant CSV and the response intermediates; full runs only |
| `model_derived/spectra_model/spectra_model_<tag>_A<amp>_scaled_zero_padding.npz` | the zero-padding store of one amplitude: the extended-window and CFD-length spectra, the peak-to-peak amplitudes, the classifications of both windows, the full parameter set, `tau_settle` and the 5 kHz `cl_decimated` master series |
| `model_derived/spectra_model/spectra_model_<tag>_A<amp>_scaled_no_zero_padding.npz` | the raw-resolution store: spectra, parameter set, `tau_settle`, `cl_decimated` |

Exactly two stores exist per amplitude (the `all_cl_and_ffts_*_zero_padding.pt` naming
convention). By default only the `zero_padding` store is created; `--variants
no_zero_padding | both` (testing) creates the other one. The resume check is per store: a
store is reused when its parameters and the `f_p` grid match; a missing requested store
means the amplitude re-integrates. Both stores carry `cl_decimated`, so the
band-sensitivity runner reads the zero-padding store. `run_sensitivity_band.py`,
`plot_frequency_sweep.py` and `plot_mean_response.py` resolve the stores via
`script_interface.model_cache_path`/`model_cache_listing` (model-derived home preferred,
flat legacy names as fallback).
