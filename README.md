# Synchronization analysis and modeling of transonic shock buffet undergoing a prescribed pitching motion

Numerical analysis and reduced-order modeling for a pitching ONERA OAT15A at transonic buffet conditions (the simulation setup is in the [buffet_oat15](https://github.com/AndreWeiner/buffet_oat15) repository).

- **Case:** ONERA OAT15A, $Ma = 0.73$, $Re = 3\times 10^6$, $\alpha_0 = 3.5^\circ$ with prescribed sinusoidal pitching $\alpha(t)=\alpha_0 + A_p\sin(2\pi f_p t)$.
- **Data:** URANS pitching sweep ($A_p/\alpha_0 \in \{0.05,0.10,0.15,0.20,0.25\}$, $f_p/f_b \in [0.2, 2.0]$, 1 Hz steps) plus the unpitched reference.
- **Synchronization analysis:** spectral frequency-locking classification (forced-family isolation / phase-drift check) → Arnold-tongue/lock-in map (1:1, 2:1, 1:2).
- **Modeling:** extended Stuart–Landau reduced-order model (feature-based identification of the coefficients) reproducing the lock-in tongues, mean response, and spectra, following [Herrmann et al. (2020)](https://doi.org/10.1038/s42005-020-00466-3).
- **Contents (to be added):** post-processing/identification scripts, notebooks, and generated figures/reports under `run/plots/URANS_pitching/`.

The scripts and documentation will be added soon.

Note that all scripts and notebooks expect the data to be stored in `run/data`, relative to the repository root.
