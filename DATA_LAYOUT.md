# The data tree layout

This document describes the structure of the data tree, the provenance of every product and
the producer chain that creates them. Every script accepts `--data-root`, so the structure
below is the content of the data root.

## The read-only inputs

| path | content |
|---|---|
| `all_cl_and_ffts_scaled_zero_padding.pt` | the CFD master cache: the raw `cl_inter` lift series and the 4x zero-padded spectra of the 135 URANS sweep cases, keyed by amplitude. Produced once by `analyze_synchronization.ipynb` from the simulation records. |
| `all_cl_and_ffts_scaled_no_zero_padding.pt` | the same cases' energy-scaled spectra without zero padding (raw resolution) |
| `oat15.dat` | the airfoil surface coordinates (the surface-data input of the force post-processing) |
| `URANS_2D_Ma0.73_Re3e6/URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh/postProcessing/forces/` | the unpitched simulation's force records (the input of the unforced identification) |

## The model-derived intermediates (`model_derived/`)

One subdirectory per producer, the products named after the producing script:

```
model_derived/
├── locking_table/
│   ├── spectral.csv            the 19-column spectral-peak criterion table
│   │                           (criterion_spectral.py; auto-computed by the extended
│   │                           producer when missing; deterministic)
│   └── hilbert.csv             the complementary Hilbert criterion table
│                               (criterion_hilbert.py; study input)
├── stuart_landau_unforced/     the unforced model's products
│   │                           (stuart_landau_model_unforced.py; also created by the
│   │                           extended producer's identification step)
│   ├── unforced_identification.json   the fit, the machine isochrony check, the growth
│   │                                  route (lambda_used / lambda_source recorded)
│   └── unforced_growth_fit.npz        the growth-envelope fit data
├── identified_coefficients/    the fitted-parameters CSVs (the machine-readable source
│   │                           of truth; the consumers read the coefficients from here)
│   ├── s_from_unforced.csv     the growth-route configuration
│   └── resonant_balance.csv    the resonant-balance configuration
├── linear_ODE/                 the linear-ODE stage's cache
│   └── spectra_model_linear_ode_A0.350_scaled.npz
│                               the spectra, the classifications and the single-case
│                               trajectory
├── spectra_model/              the per-amplitude extended-model sweep stores: exactly
│   │                           two stores per amplitude and configuration, named like
│   │                           the all_cl_and_ffts_*_zero_padding.pt master caches
│   ├── spectra_model_<tag>_A<amp>_scaled_zero_padding.npz
│   │                           the zero-padding store: the extended-window and CFD-length
│   │                           spectra, the peak-to-peak amplitudes, the classifications
│   │                           of both windows, the full parameter set, tau_settle and the
│   │                           5 kHz cl_decimated master series
│   └── spectra_model_<tag>_A<amp>_scaled_no_zero_padding.npz
│                               the raw-resolution store: spectra, parameter set,
│                               tau_settle and cl_decimated
└── stuart_landau_extended/     the extended model's products, one directory per
    │                           configuration (s_from_unforced, s_from_resonant_balance)
    ├── <configuration>/
    │   ├── identification_report.json        the complete machine-readable log of the
    │   │                                     identification (parameters, intervals,
    │   │                                     candidate losses, match comparisons, sweep
    │   │                                     counts, timings)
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
```

The sweep stores are the resume mechanism: a re-run with identical parameters reuses them
(validated per store against the parameter set, `tau_settle` and the frequency grid), so an
interrupted sweep continues at the next amplitude. Both padding variants share the same model
coefficients; only the spectral representation differs (4x zero padding, factor 1 for the raw
resolution). The configuration tag `<tag>` is the configuration name, `s_from_unforced` or
`s_from_resonant_balance`. By default the producer writes the zero-padding store;
`--variants no_zero_padding | both` adds the raw-resolution store. The band-sensitivity runner
reads the zero-padding store of `s_from_resonant_balance`. Consumers resolve the stores
through `script_interface.model_cache_path` / `model_cache_listing`.

## Provenance chain

1. `criterion_spectral.py` (or the extended producer, automatically) classifies the 135
   URANS cases -> `model_derived/locking_table/spectral.csv`.
2. `stuart_landau_model_unforced.py` (or the extended producer, automatically) identifies
   the unforced parameters and the growth-route `s` ->
   `model_derived/stuart_landau_unforced/`.
3. `stuart_landau_model_extended.py --configuration <configuration>` runs the extended
   identification (the tongue widths, the two classification matches, the sideband
   calibration, the two-pass relaxation calibration), persists the coefficients CSV and the
   driven trajectories, and integrates the sweep over all amplitudes and frequencies ->
   the model stores and the per-configuration tables, reports and intermediates. The
   `s_from_unforced` configuration identifies `s` from the unforced start-up growth
   envelope; `s_from_resonant_balance` identifies `s` from the bounded near-resonant response.
4. The plotting scripts in `post_processing/` read the persisted products and render the
   catalogue; they never integrate, solve or classify. They select the padding variant via
   `--variants zero_padding|no_zero_padding|both` and skip a figure whose input data is
   absent.
5. `criterion_hilbert.py` and the `run_sensitivity_*.py` runners recompute parts of the
   chain with alternative criteria, bands or thresholds; they write their packages into
   their catalogue subdirectories under `<output-root>/synchronization_analysis_4_stuart_landau_extended/<configuration>/`
   or `<output-root>/urans_locking_classification/`.

The Hilbert criterion table is deliberately not created by the extended pipeline: it is a
study input, regenerated by `criterion_hilbert.py` when a Hilbert study is run.
