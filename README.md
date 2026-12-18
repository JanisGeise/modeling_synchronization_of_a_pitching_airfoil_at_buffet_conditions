![for2895_logo.png](for2895_logo.png)

# Synchronization analysis and modeling of an airfoil with a prescribed pitching motion at buffet conditions

When a forced oscillation is imposed on an airfoil exhibiting transonic shock buffet, synchronization of the buffet frequency to the forcing can occur. This so-called lock-in occurs when the forcing frequency is close to the buffet frequency or its harmonics and can significantly alter the limit-cycle oscillation (LCO) amplitude. However, synchronization can also occur for subharmonic forcing frequencies. Moreover, triadic interactions between the forcing and the buffet amplitude arise. Since low forcing frequencies require long time series, previous studies have primarily focused on lock-in regions near the buffet frequency and its harmonics. Structural vibrations can also occur below the buffet frequency, so subharmonic lock-in regions and triadic interactions at low forcing frequencies can be relevant as well.

We therefore conduct unsteady Reynolds-averaged Navier–Stokes (URANS) simulations of transonic shock buffet on the ONERA OAT15A airfoil with a prescribed pitching motion, focusing primarily on low forcing frequencies. We investigate the influence of the pitching motion over a range of forcing frequencies and amplitudes and demonstrate the significance of triadic interactions below the buffet frequency. An extended Stuart–Landau model is then fitted to the simulation data to obtain a reduced-order model (ROM). Its predictive capability is assessed against simulations at forcing conditions excluded from the model fitting. We demonstrate that the model captures the synchronization behavior and nonlinear interactions induced by the pitching motion on unseen forcing frequencies.

## Introduction

This code repository accompanies the article **TODO**. For referencing, please use:

**TODO**


For a pitching amplitude of $A_p = 0.35^\circ$, the figure compares the lift-coefficient spectra of the URANS simulations (top) and the extended Stuart–Landau model (bottom) over the pitching-frequency sweep. Both show the buffet ridge at $f/f_b = 1$ and the diagonal 1:1 synchronization ridge $f_{c_L} = f_p$.
The model reproduces the lcok-in regions as well ass triadic interactions between forcing and buffet.

![FFTs_vs_pitching_frequency_A0.350_CFD_comparison_no_lines.png](FFTs_vs_pitching_frequency_A0.350_CFD_comparison_no_lines.png)

The complete simulation setup to reproduce the results can be found in the [buffet_oat15](https://github.com/AndreWeiner/buffet_oat15) repository.

- **Case:** ONERA OAT15A, $Ma = 0.73$, $Re = 3\times 10^6$, $\alpha_0 = 3.5^\circ$ with prescribed sinusoidal pitching $\alpha(t)=\alpha_0 + A_p\sin(2\pi f_p t)$.
- **Data:** URANS pitching sweep ($A_p/\alpha_0 \in \{0.05,0.10,0.15,0.20,0.25\}$, $f_p/f_b \in [0.2, 2.0]$, 1 Hz steps) plus the unpitched reference.
- **Synchronization analysis:** spectral frequency-locking classification (forced-family isolation / phase-drift check) → Arnold-tongue/lock-in map (1:1, 2:1, 1:2).
- **Modeling:** extended Stuart–Landau reduced-order model (feature-based identification of the coefficients) reproducing the lock-in tongues, mean response, and spectra, following [Herrmann et al. (2020)](https://doi.org/10.1038/s42005-020-00466-3).

## Repository structure

| path | content |
|:-----|:--------|
| `modeling_synchronization/` | identification and model scripts: the single-harmonic and extended Stuart–Landau models, the linear oscillator, the reference implementations of Herrmann et al., and the study runners |
| `post_processing/` | figure renderers (one script per figure type, e.g. `plot_arnold_tongue.py`, `plot_fft_spectrum.py`), analysis notebooks, and animation scripts |
| `constants.py` | shared constants (operating point, grids, paths, configuration identifiers) used by both script directories |
| `run/data/` | the URANS records consumed by all scripts (not part of the repository) |
| `run/data/model_derived/` | the model-derived intermediates: the locking tables, the fitted-coefficients CSVs, the unforced-fit products, the linear-ODE and extended-model products per configuration, and the per-amplitude sweep stores under `model_derived/spectra_model/` (two npz per amplitude and configuration: zero-padded and raw-resolution spectra) |
| `run/plots/` | generated figures and reports, one readme per catalogue/study directory (not part of the repository) |

It is expected that the `.pt` files containing the spectra and $c_L$ of the simulations are located in `run/data/`.
These data files can be produced by executing the `analyze_synchronization.ipynb` in `post_processing`.

The detailed structure of the data tree, the provenance of every product and the producer
chain are documented in [DATA_LAYOUT.md](DATA_LAYOUT.md).

## Installation

It is recommended to create a virtual environment:

    # clone the repository
    git clone https://github.com/JanisGeise/modeling_synchronization_of_a_pitching_airfoil_at_buffet_conditions.git

    # create a virtual environment inside the repository
    python3.12 -m venv pitching_venv

    # activate the environment and install all dependencies
    source pitching_venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

## Usage

All scripts and notebooks expect the data to be stored in `run/data`, relative to the repository root. The figure renderers in `post_processing/` share a common interface and write to `run/plots/` by default; a redirected output root (`--output-root`) is refused to write anywhere under the deployed tree, and `--dry-run` logs the plan without reading or writing anything. A script is executed as

    # start the virtual environment
    source pitching_venv/bin/activate

    # example: render the Arnold tongue from the persisted products
    cd post_processing/
    python3 plot_arnold_tongue.py

The extended model is produced by `modeling_synchronization/stuart_landau_model_extended.py`
with `--configuration s_from_unforced` or `--configuration s_from_resonant_balance`. The
plotters accept `--variants zero_padding|no_zero_padding|both` (default `both`, with missing
variant inputs skipped per figure). `stuart_landau_single_case.py` evaluates one selected
(amplitude, frequency) case, and the `run_sensitivity_*` runners write the criterion and
threshold sensitivity studies into the corresponding catalogue subdirectories. Every generated
catalogue/study directory carries a `readme.md` describing its figures and files.

## References

- L. Jacquin, P. Molton, S. Deck, B. Maury, and D. Soulevant. *Experimental Study of Shock Oscillation over a Transonic Supercritical Profile*, AIAA Journal Vol. 47, No. 9, September 2009, https://arc.aiaa.org/doi/10.2514/1.30190
- B. Herrmann, P. Oswald, R. Semaan, and S. L. Brunton. *Modeling synchronization in forced turbulent oscillator flows*, Communications Physics 3, 159 (2020), https://doi.org/10.1038/s42005-020-00466-3

## Acknowledgement

This repository was created as part of the research program
[FOR 2895 - Unsteady flow interaction phenomena at high speed stall conditions](https://www.for2895.uni-stuttgart.de/),
financed by the German Research Foundation (DFG).

## License

This project is [GPLv3](https://en.wikipedia.org/wiki/GNU_General_Public_License)-licensed, for more information it is referred to the [LICENSE](LICENSE) file.
