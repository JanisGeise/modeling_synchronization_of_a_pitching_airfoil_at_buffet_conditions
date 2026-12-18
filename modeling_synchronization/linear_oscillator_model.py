"""
    Implements the linear forced-oscillator model of the buffet lift response with pitching:
    an undamped harmonic oscillator at the natural buffet frequency whose right-hand side is
    the prescribed pitching motion, i.e. the buffet oscillation is the free oscillation set
    by the initial condition and the pitching enters as the external excitation.

    The oscillator is solved for a set of pitching frequencies at a fixed pitching amplitude
    (A_p = 0.35 deg, mirroring the pitching mesh-motion parameter study), the quasi-steady part
    of each c_L signal
    is Fourier-transformed with the identical pipeline as ``analyze_synchronization.ipynb``
    (Welch periodogram, 4x zero-padding, energy scaling) and plotted as a waterfall
    (pcolormesh) of the spectra versus the pitching frequency.

    .. note:: The forcing strength is a plain constant (``FORCING = 1000.0``). It only rescales
              the amplitude of the forced response at :math:`f_p`; the spectral pattern (which
              peaks appear where) is invariant under :math:`F`. Since the model is linear, the
              spectra contain exactly the two peaks at :math:`f_b` and :math:`f_p` - no
              sidebands, no lock-in, no suppression of the buffet peak.

    The plots and the readme (model documentation incl. the measured runtime) are written to
    ``<output-root>/synchronization_analysis_2_linear_ode`` and the model spectra cache to
    ``<data-root>/model_derived/linear_ODE/``. Interface: ``--output-root`` and ``--data-root``
    with the environment fallbacks ``PITCHING_OUTPUT_ROOT`` and ``PITCHING_DATA_ROOT``,
    ``--dry-run``, and the deployed-write guard for redirected roots.
"""
import logging
import time
import sys

import numpy as np
import matplotlib.pyplot as plt

from argparse import ArgumentParser, Namespace
from os import environ, makedirs
from matplotlib.colors import LogNorm
from scipy.integrate import solve_ivp
from os.path import abspath, dirname, join, exists

from utils import compute_fft

# the shared constants live at the repository root (one level above this script directory)
_ROOT = dirname(dirname(abspath(__file__)))
_MODEL_DIR = dirname(abspath(__file__))
_POST_DIR = join(_ROOT, "post_processing")
for _path in (_MODEL_DIR, _POST_DIR, _ROOT):
    if _path not in sys.path:
        sys.path.append(_path)

from constants import CASE_F_P, LINEAR_ODE_CACHE_NAME, TAU_END, TAU_START
from script_interface import (DEFAULT_DATA_ROOT, DEPLOYED_PLOTS_ROOT, check_output_guard,
                              resolve_root)

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "synchronization_analysis_2_linear_ode"

# validation @ Ma = 0.73 (as in analyze_synchronization.ipynb)
U_INF = 242.16629  # m/s
ALPHA0 = 3.5  # deg
CHORD = 1  # m

# natural buffet frequency of the unpitched URANS simulation (quasi-steady window)
F_B = 14.675  # Hz
# c_L fluctuation amplitude of the unpitched simulation (c_L in [0.76, 1.04])
A_B = 0.14
# phase of the free (buffet) oscillation, does not influence the spectra
PHI_B = 0.0

# plain forcing constant: only rescales the f_p line, the spectral pattern (peak positions) is invariant;
# F = 1000 makes the forced response visible against the buffet oscillation (a_p up to ~4 near the
# resonance vs. A_B = 0.14, i.e. the energy normalization couples the two lines near f_p = f_b)
FORCING = 1000.0

# pitching amplitude (0.35 deg) and pitching frequency grid
AMPLITUDE = 0.35  # deg
F_P_START = 3.0  # Hz
F_P_END = 29.0  # Hz
F_P_STEP = 0.125  # Hz

# head margin (in tau) of the persisted single-case trajectory before and after the
# 32-cycle window: the display phase alignment of the c_L vs t renderer searches shifts of
# up to half a buffet period (about 8.3 tau) in both directions, so the margins keep the
# shifted interpolation inside the persisted range (no clamping)
HEAD_MARGIN_TAU = 20.0

# quasi-steady analysis window in the nondimensional time tau = t * u_inf / chord
# (start follows the convention of run_fft_forces.py; the end extends the CFD record (678) by a
# factor of 5 to smooth the leakage structure - the peak width 2/T = 0.18 Hz then stays larger
# than the f_p grid spacing 0.125 Hz, so the waterfall remains continuous)
TSTAR_START = 143.0
TSTAR_END = 2818.0

# uniform sampling and FFT settings, identical to analyze_synchronization.ipynb
DT = 1e-6  # s
ZERO_PADDING = 4
N_FREQ = 1000

# use latex fonts (as in the other post-processing scripts)
plt.style.use("default")
plt.rcParams.update({"text.usetex": True, "pdf.fonttype": 42, "figure.dpi": 360})


def analytic_solution(t: np.ndarray, omega_b: float, f_p: float, amplitude: float) -> np.ndarray:
    r"""
    Closed-form solution of the undamped oscillator for the initial condition
    :math:`c_L(0) = A_B`, :math:`\dot c_L(0) = 0` (i.e. ``PHI_B = 0``):

    :math:`c_L(t) = A_B \cos(\omega_b t) - \frac{K \omega_p}{\omega_b} \sin(\omega_b t)
    + K \sin(\omega_p t)` with :math:`K = F A_p / (\omega_b^2 - \omega_p^2)`.

    .. note:: For ``PHI_B != 0`` the phase of the free solution has to be adjusted; only
              ``PHI_B = 0`` is used here.

    :param t: time instants :math:`t` in [s]
    :type t: np.ndarray
    :param omega_b: circular buffet frequency :math:`\omega_b = 2 \pi f_b` in [rad/s]
    :type omega_b: float
    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param amplitude: pitching amplitude :math:`A_p` in [deg]
    :type amplitude: float
    :return: analytic solution :math:`c_L(t)`
    :rtype: np.ndarray
    """
    omega_p = 2.0 * np.pi * f_p
    k = FORCING * amplitude / (omega_b**2 - omega_p**2)
    return A_B * np.cos(omega_b * t) - k * omega_p / omega_b * np.sin(omega_b * t) + k * np.sin(omega_p * t)


def rhs(t: float, state: np.ndarray, omega_b: float, f_p: float, amplitude: float) -> list[float]:
    r"""
    Right-hand side of the undamped oscillator
    :math:`\ddot c_L + \omega_b^2 c_L = F \Delta\alpha_p(t)` in first-order form
    :math:`y = [c_L, \dot c_L]`, with the pitching motion
    :math:`\Delta\alpha_p(t) = A_p \sin(2 \pi f_p t)`.

    :param t: time instant :math:`t` in [s]
    :type t: float
    :param state: state vector :math:`[c_L, \dot c_L]`
    :type state: np.ndarray
    :param omega_b: circular buffet frequency :math:`\omega_b` in [rad/s]
    :type omega_b: float
    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param amplitude: pitching amplitude :math:`A_p` in [deg]
    :type amplitude: float
    :return: time derivative of the state vector
    :rtype: list[float]
    """
    return [state[1], FORCING * amplitude * np.sin(2.0 * np.pi * f_p * t) - omega_b**2 * state[0]]


def solve_case(f_p: float, t_eval: np.ndarray, omega_b: float) -> np.ndarray:
    r"""
    Integrate the undamped oscillator for one pitching frequency and verify the numerical
    solution against the closed-form expression.

    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param t_eval: time instants to evaluate the solution at (starting at :math:`t = 0`) in [s]
    :type t_eval: np.ndarray
    :param omega_b: circular buffet frequency :math:`\omega_b` in [rad/s]
    :type omega_b: float
    :return: :math:`c_L(t)` at the evaluation instants
    :rtype: np.ndarray
    """
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [A_B * np.cos(PHI_B), -A_B * omega_b * np.sin(PHI_B)],
                    t_eval=t_eval, args=(omega_b, f_p, AMPLITUDE), method="DOP853", rtol=1e-10, atol=1e-12)
    assert sol.success, f"Integration failed for f_p = {f_p} Hz: {sol.message}"
    # copy the solution, since the view would keep the full solver buffer alive
    cl = sol.y[0].copy()

    # verify against the closed-form solution to catch tolerance issues, especially near the resonance
    cl_exact = analytic_solution(t_eval, omega_b, f_p, AMPLITUDE)
    err = np.max(np.abs(cl - cl_exact)) / np.max(np.abs(cl_exact))
    assert err < 1e-6, f"ODE solution deviates by {err:.2e} (rel.) from the analytic solution for f_p = {f_p} Hz"

    return cl


def compute_spectrum(cl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the energy-scaled FFT of one c_L signal with the identical pipeline as
    ``analyze_synchronization.ipynb``: Welch periodogram (boxcar window, nperseg = N),
    4x zero-padding, scaled with the energy of the signal.

    :param cl: quasi-steady c_L values at equidistant instants
    :type cl: np.ndarray
    :return: frequencies in [Hz] and energy-scaled amplitudes (first ``N_FREQ`` bins)
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    f_cl, a_cl = compute_fft(cl, DT, zero_padding=ZERO_PADDING)

    # scale wrt the energy of the signal (as in the notebook); the slices are copied, since numpy
    # views would keep the full-length FFT buffers of every case alive (memory leak over the sweep).
    # the bin count adapts to the record length, so the spectra always cover the waterfall range
    a_cl /= ((cl - cl.mean())**2).sum()
    n_bins = max(N_FREQ, int(np.ceil(2.1 * F_B * 4.0 * len(cl) * DT)) + 1)
    return f_cl[:n_bins].copy(), a_cl[:n_bins].copy()


def plot_waterfall(f_p_values: np.ndarray, f_cl: np.ndarray, a_cl: np.ndarray, save_path: str,
                   overlay: bool = True) -> None:
    r"""
    Plot the waterfall (pcolormesh) of the energy-scaled spectra versus the pitching frequency
    with the overlay lines of ``analyze_synchronization_slidev.ipynb``: :math:`f_{c_L} = f_b`
    (white, dotted), the harmonics :math:`f_{c_L} = n f_p` (red, dashed), the sum and difference
    sidebands :math:`f_{c_L} = f_p \pm f_b` (orange, dash-dotted) and the difference sidebands
    around the harmonics of :math:`f_b`, :math:`f_{c_L} = -f_p + n f_b` (yellow, dashed).

    :param f_p_values: pitching frequencies of the sweep in [Hz]
    :type f_p_values: np.ndarray
    :param f_cl: frequencies of the spectra in [Hz], shape (N_frequencies_cl,) or (N_frequencies_pitching, N_frequencies_cl)
    :type f_cl: np.ndarray
    :param a_cl: energy-scaled amplitudes of the spectra, shape (N_frequencies_pitching, N_frequencies_cl)
    :type a_cl: np.ndarray
    :param save_path: path to save the figure to
    :type save_path: str
    :param overlay: draw the overlay lines and the legend
    :type overlay: bool
    :return: None
    :rtype: None
    """
    fig, ax = plt.subplots(figsize=(6, 3))

    # expand the pitching frequencies and the (identical) FFT frequencies to match the dimensions of the
    # amplitudes (N_frequencies_pitching, N_frequencies_cl)
    freqs_p = np.repeat(f_p_values[:, None], a_cl.shape[1], axis=1) / F_B
    freqs_cl = np.tile(f_cl, (a_cl.shape[0], 1)) / F_B

    # color range as in the notebook (CFD spectra): with F = 1000 the f_p line spans ~1e-8 (far
    # detuned) up to ~8e-4 (near the resonance, clipped at the top color), while the f_b line sits
    # at ~1e-6 except near f_p = f_b, where the forced response dominates the energy normalization
    ax.pcolormesh(freqs_p, freqs_cl, a_cl, norm=LogNorm(vmin=1e-9, vmax=1e-6))

    if overlay:
        # mark f_cl = f_b
        ax.axhline(y=1, color="white", linestyle=":", label="$f_{c_L} = f_b$")

        # harmonics of the pitching frequency (n:1 lock-in tongues)
        ax.plot([0, 2], [0, 2], color="red", linestyle="--")
        ax.plot([0, 2], [0, 4], color="red", linestyle="--")
        ax.plot([0, 2], [0, 8], color="red", linestyle="--")
        ax.plot([0, 2], [0, 6], color="red", linestyle="--", label=r"$f_{c_L} = n f_p$")
        ax.plot([0, 2], [0, 10], color="red", linestyle="--")

        # sidebands: sum and difference triads of the pitching and buffet frequency
        ax.plot([0, 2], [1, 3], color="orange", linestyle="-.", label=r"$f_{c_L} = f_p \pm f_b$")
        ax.plot([0, 2], [-1, 1], color="orange", linestyle="-.")

        # difference sidebands (mirror of the sidebands around the harmonics of f_b)
        ax.plot([0, 2], [1, -1], color="yellow", linestyle="--", label=r"$f_{c_L} = -f_p + n f_b$")
        ax.plot([0, 2], [2, 0], color="yellow", linestyle="--")

        fig.legend(loc="upper center", ncols=4)
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    ax.set_ylim(0, 2)
    ax.set_xlim(0.2, 2.02)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86 if overlay else 0.94)
    plt.savefig(save_path)
    plt.savefig(save_path.replace(".png", ".pdf"))
    plt.close(fig)


def write_readme(runtime: float, n_cases: int, out_dir: str) -> None:
    """
    Write the readme of the analysis (model documentation, post-processing equations,
    expected pattern and the measured runtime) to the output directory.

    :param runtime: measured total wall time of the sweep, the plot and this readme in [s]
    :type runtime: float
    :param n_cases: number of computed (amplitude, frequency) cases
    :type n_cases: int
    :param out_dir: the directory the readme is written to
    :type out_dir: str
    :return: None
    :rtype: None
    """
    # derived quantities for the documentation
    t_start = TSTAR_START * CHORD / U_INF
    t_end = TSTAR_END * CHORD / U_INF
    t_window = t_end - t_start
    delta_f = 1.0 / t_window

    readme = r"""# Synchronization analysis - linear forced-oscillator model (ODE)

Synthetic $c_L$ spectra from a single ODE instead of URANS pitching simulations: an undamped
harmonic oscillator at the natural buffet frequency, driven by the prescribed pitching motion
on the right-hand side. The pitching amplitude and frequency grid mirror the mesh-motion
parameter study; only the amplitude
$A_p = 0.35\,$deg is evaluated here.

Runtime: __TOTAL_RUNTIME__ s for __N_CASES__ cases, $\approx$ __MEAN_RUNTIME__ s per case
(the readme is written by `modeling_synchronization/linear_oscillator_model.py`).

## Governing equation

$$\ddot{c}_L + \omega_b^2\, c_L = F\,\Delta\alpha_p(t), \qquad \Delta\alpha_p(t) = A_p \sin(2 \pi f_p t)$$

- the free oscillation of the undamped oscillator is the buffet oscillation of the unpitched
  URANS simulation, set by the initial condition $c_L(0) = A_B$, $\dot c_L(0) = 0$ (i.e.
  $\varphi_B = 0$);
- the pitching motion enters only through the right-hand side, corresponding to the
  `oscillatingRotatingMotion` of the mesh-motion setup (rotation about the quarter-chord
  $(0.25, 0, 0)$, amplitude in $[^\circ]$, $\omega_p = 2 \pi f_p$).

## Model parameters

| symbol | value | meaning / source |
|---|---|---|
| $f_b$ | 14.675 Hz | natural buffet frequency of the unpitched URANS simulation |
| $A_B$ | 0.14 | $c_L$ fluctuation amplitude of the unpitched simulation ($c_L \in [0.76, 1.04]$) |
| $\varphi_B$ | 0 | phase of the free oscillation (does not influence the spectra) |
| $F$ | 1000.0 | plain forcing constant - only rescales the $f_p$ line, the spectral pattern (peak positions) is invariant; chosen such that the forced response is visible against the buffet oscillation |
| $A_p$ | 0.35 deg | pitching amplitude |
| $f_p$ | 3 - 29 Hz, $\Delta f_p$ = 0.125 Hz | __N_CASES__ cases; the exact resonance $f_p = f_b = 14.675$ Hz is off the grid (nearest: 14.625, 14.75 Hz) |

> **Note:** The alternative quasi-static choice $F = \omega_b^2\, \mathrm{d}c_L/\mathrm{d}\alpha$
> is not usable here: integrating the experimental Jacquin cp distributions at
> $\alpha = 2.5^\circ$ and $3.5^\circ$ (`validation_exp_data`) gives $c_l(2.5^\circ) \approx 0.919$
> and $c_l(3.5^\circ) \approx 0.894$, i.e. a near-zero, slightly negative quasi-static slope
> (transonic nonlinearity near buffet onset). Since $F$ only scales the amplitude of the forced
> response, a plain constant is sufficient for the pattern analysis; $F = 1000$ is chosen so that
> the forced response is visible on the color scale (see below).

## Analytic solution

For $t = 0$ with $c_L(0) = A_B$, $\dot c_L(0) = 0$ the exact solution is the superposition of the
free (buffet) oscillation and the forced response

$$c_L(t) = \underbrace{A_B \cos(\omega_b t + \varphi_B)}_{\text{free (buffet)}} + \underbrace{K \sin(\omega_p t)}_{\text{forced}}, \qquad K = \frac{F A_p}{\omega_b^2 - \omega_p^2},$$

corrected by $-\frac{K \omega_p}{\omega_b} \sin(\omega_b t)$ so that $\dot c_L(0) = 0$ holds for
$\varphi_B = 0$. At the resonance $\omega_p \to \omega_b$ the forced response approaches the
secular solution $c_{L,p} \to -\frac{F A_p}{2 \omega_b}\, t \cos(\omega_b t)$ (unbounded linear
growth), which is why $f_p = f_b$ is kept off the frequency grid.

## Consequences of linearity

By superposition, the spectrum of $c_L(t)$ contains **exactly two peaks**:

- the horizontal line $f_{c_L} = f_b$ with a constant amplitude for all $f_p$ (the free
  oscillation never decays - there is no damping), and
- the diagonal line $f_{c_L} = f_p$ with an amplitude $\propto |\omega_b^2 - \omega_p^2|^{-1}$
  (the classical resonance growth towards $f_p \to f_b$).

A linear system creates no new frequencies: no sidebands $f_{c_L} = f_p \pm f_b$, no frequency
entrainment, no suppression (amplitude death) of the buffet peak. The synchronization
phenomenology of the CFD waterfall plots (lock-in tongues, sidebands, suppression of $f_b$ near
$f_p \approx f_b$) is therefore nonlinear and **cannot** emerge in this model.

> **Note:** Near the resonance the forced response ($a_p$ up to $\approx 4$ for $F = 1000$)
> dominates the signal energy, so the energy scaling of the FFT dims the $f_b$ line there
> ($\approx (A_B/a_p)^2 \Delta t \approx 10^{-9}$ instead of $\approx 10^{-6}$). This is a
> normalization artifact of the resonance blow-up, not a suppression of the buffet oscillation -
> the absolute amplitude of the free oscillation stays $A_B$.

## Numerical setup and post-processing

- integration: `scipy.integrate.solve_ivp` (DOP853, rtol = 1e-10, atol = 1e-12) from $t = 0$
  on a uniform grid with $\Delta t = 10^{-6}$ s (as the CFD pipeline `interpolate_uniform`);
  each solution is asserted against the closed-form solution above (relative error < 1e-6);
- quasi-steady window: only $\tau = t\, U_\infty / c \in (143, 2818]$ is transformed, i.e.
  $t \in (__T_START_S__, __T_END_S__]\,\mathrm{s}$, record length $T = __T_WINDOW_S__\,\mathrm{s}$
  $\rightarrow$ frequency resolution $\Delta f = 1/T \approx __DELTA_F__\,\mathrm{Hz}$; the
  window start follows the quasi-steady convention of `run_fft_forces.py` ($t \approx 0.59$ s),
  the end extends the CFD record ($\tau = 678$) by a factor of 5 so that the peak width
  $2/T \approx 0.18$ Hz stays larger than the $f_p$ grid spacing (0.125 Hz) and the leakage
  structure becomes finer - the waterfall image stays continuous. Since the ODE signal is
  exactly stationary, the record length is freely extendable at negligible cost (the $f_p$ grid
  spacing has to scale with $1/T$ to keep the image continuous);
- FFT: `utils.compute_fft` (Welch periodogram, boxcar window, nperseg = N, nfft = 4N
  zero-padding), scaled amplitudes $a_k \leftarrow a_k / \sum_i (c_{L,i} - \bar c_L)^2$; the bin
  count adapts to the record length so that the spectra cover the waterfall range (up to
  $2.1\,f_b$) - identical processing to `analyze_synchronization.ipynb`;
- waterfall: `pcolormesh` with `LogNorm(vmin = 1e-9, vmax = 1e-6)` and the overlay lines of
  `analyze_synchronization_slidev.ipynb`: $f_{c_L} = f_b$ (white, dotted), $f_{c_L} = n f_p$
  (red, dashed), $f_{c_L} = f_p \pm f_b$ (orange, dash-dotted) and $f_{c_L} = -f_p + n f_b$
  (yellow, dashed).

On this scale a coherent sinusoid of amplitude $a$ lands at $\approx (a/A_B)^2 \Delta t$: the
$f_b$ line at $\approx 10^{-6}$ (top of the color scale) and, with $F = 1000$, the $f_p$ line at
$\approx 10^{-8}$ far from the resonance up to $\approx 8 \times 10^{-4}$ near it (clipped at the
top color) - its brightness gradient towards $f_p/f_b = 1$ visualizes the resonance-growth
envelope $\propto |\omega_b^2 - \omega_p^2|^{-1}$. Changing ``FORCING`` rescales only the $f_p$
line (and, near the resonance, the energy normalization, see note above).

## Expected vs. observed pattern

Expected for this linear model: two straight lines only (horizontal $f_b$
line at constant amplitude, diagonal $f_p$ line with the resonance-growth envelope), beats in
the time domain for $f_p \approx f_b$, no sidebands, no lock-in tongue, no suppression of the
buffet peak. Any such feature in the CFD plots is therefore a genuinely nonlinear effect.

## Files

- `FFTs_vs_pitching_frequency_A0.350.{png,pdf}` - the spectral waterfall with overlay lines;
- `FFTs_vs_pitching_frequency_A0.350_no_lines.{png,pdf}` - the same waterfall without overlay
  lines;
- `linearOdeClVsT.{png,pdf}` - the $c_L(t)$ comparison of the $f_p/f_b = 0.27$ case against
  URANS, rendered by `post_processing/plot_cl_vs_t.py` from the persisted single-case
  trajectory;
- `linearOdeSpectrum.{png,pdf}` - the peak-normalized spectrum of the $f_p/f_b = 0.27$ case
  against URANS, rendered by `post_processing/plot_fft_spectrum.py`;
- `slidev/` - transparent dark-theme PNG copies of the four figures;
- `readme.md` - this documentation.

## How to run

```
./pitching_venv/bin/python modeling_synchronization/linear_oscillator_model.py
./pitching_venv/bin/python post_processing/plot_cl_vs_t.py
./pitching_venv/bin/python post_processing/plot_fft_spectrum.py
```

The model spectra and the single-case trajectory are persisted to
`run/data/model_derived/linear_ODE/spectra_model_linear_ode_A0.350_scaled.npz`; on a re-run
with an identical configuration the spectra are reused instead of re-solved. All scripts
accept `--data-root` and `--output-root` (or `PITCHING_DATA_ROOT` / `PITCHING_OUTPUT_ROOT`)
and the deployed-write guard for redirected roots.
"""
    readme = readme.replace("__TOTAL_RUNTIME__", f"{runtime:.1f}")
    readme = readme.replace("__MEAN_RUNTIME__", f"{runtime / n_cases:.2f}")
    readme = readme.replace("__N_CASES__", str(n_cases))
    readme = readme.replace("__T_START_S__", f"{t_start:.4f}")
    readme = readme.replace("__T_END_S__", f"{t_end:.4f}")
    readme = readme.replace("__T_WINDOW_S__", f"{t_window:.4f}")
    readme = readme.replace("__DELTA_F__", f"{delta_f:.4f}")

    with open(join(out_dir, "readme.md"), "w") as f_out:
        f_out.write(readme)


def parse_args() -> Namespace:
    """
    Parse the command line interface.

    :return: the parsed arguments with the optional roots
    :rtype: Namespace
    """
    parser = ArgumentParser(description="Linear forced-oscillator synchronization analysis.")
    parser.add_argument("--output-root", default=None,
                        help="plots root for the analysis output (default: the deployed "
                             "run/plots; environment fallback PITCHING_OUTPUT_ROOT)")
    parser.add_argument("--data-root", default=None,
                        help="data root for the model-derived products (default: the deployed "
                             "run/data; environment fallback PITCHING_DATA_ROOT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log the resolved roots and the planned files without writing")
    return parser.parse_args()


def main() -> None:
    """
    Sweep the pitching frequencies, compute the energy-scaled spectra, plot the FFT waterfall
    and write the readme with the model documentation and the measured runtime.

    :return: None
    :rtype: None
    """
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s")
    args = parse_args()
    output_root, output_redirected = resolve_root(args.output_root, "PITCHING_OUTPUT_ROOT",
                                                  DEPLOYED_PLOTS_ROOT)
    data_root, _ = resolve_root(args.data_root, "PITCHING_DATA_ROOT", DEFAULT_DATA_ROOT)
    dry_run = args.dry_run or environ.get("DRY_RUN") == "1"
    check_output_guard(output_root, output_redirected)
    save_dir = join(output_root, OUTPUT_SUBDIR)
    npz_path = join(data_root, LINEAR_ODE_CACHE_NAME)
    logger.info("output root: %s", output_root)
    logger.info("data root:   %s", data_root)
    if dry_run:
        logger.info("dry run: nothing is read, computed or written")
        logger.info("would write %s", join(save_dir, "readme.md"))
        return

    t0 = time.perf_counter()
    makedirs(save_dir, exist_ok=True)
    makedirs(dirname(npz_path), exist_ok=True)

    omega_b = 2.0 * np.pi * F_B
    f_p_values = np.arange(F_P_START, F_P_END + F_P_STEP / 2, F_P_STEP)

    # the exact resonance f_p = f_b has to stay off the grid (secular growth, singular closed form)
    assert np.all(np.abs(f_p_values - F_B) > 1e-9), "the exact resonance f_p = f_b must stay off the frequency grid"

    # evaluate on the full grid from t = 0 (initial condition), the quasi-steady window is sliced afterwards
    t_eval = np.arange(0.0, TSTAR_END * CHORD / U_INF, DT)
    idx_window = t_eval * U_INF / CHORD > TSTAR_START

    # resume: reuse the persisted spectra if they were computed with the same configuration
    config = np.array([AMPLITUDE, FORCING, F_P_START, F_P_END, F_P_STEP, TSTAR_START, TSTAR_END, N_FREQ])
    f_cl, a_cl = None, None
    if exists(npz_path):
        try:
            cached = np.load(npz_path)
            if np.allclose(cached["config"], config, rtol=1e-9):
                f_p_values = cached["f_p"]
                f_cl = cached["f_cl"]
                a_cl = cached["a_cl"]
                print(f"reused the persisted spectra of {npz_path} (identical configuration)")
        except (KeyError, ValueError):
            print(f"{npz_path} exists but has an incompatible format -> re-solving")

    if f_cl is None:
        a_cl_list = []
        for i, f_p in enumerate(f_p_values):
            cl_window = solve_case(f_p, t_eval, omega_b)[idx_window]
            _f, _a = compute_spectrum(cl_window)
            if f_cl is None:
                f_cl = _f
            a_cl_list.append(_a)
            if (i + 1) % 10 == 0:
                print(f"  computed {i + 1}/{len(f_p_values)} spectra ({time.perf_counter() - t0:.1f} s)")
        a_cl = np.stack(a_cl_list)

        # persist the model spectra (with the configuration) before plotting, so a failure in the
        # plotting or a re-run does not lose the sweep
        np.savez(npz_path, f_p=f_p_values, f_cl=f_cl, a_cl=a_cl, config=config)

    plot_waterfall(f_p_values, f_cl, a_cl, join(save_dir, f"FFTs_vs_pitching_frequency_A{AMPLITUDE:.3f}.png"))
    plot_waterfall(f_p_values, f_cl, a_cl,
                   join(save_dir, f"FFTs_vs_pitching_frequency_A{AMPLITUDE:.3f}_no_lines.png"), overlay=False)

    # the single-case trajectory for the time-domain c_L vs t comparison (the f_p/f_b = 0.27
    # case): the closed-form solution around the 32-cycle URANS window with head and tail
    # margins for the display phase alignment, persisted alongside the spectra without
    # invalidating them (the analytic evaluation is cheap and the sweep asserts the
    # integrator against this closed form)
    if exists(npz_path):
        npz_data = dict(np.load(npz_path))
    else:
        npz_data = {"f_p": f_p_values, "f_cl": f_cl, "a_cl": a_cl, "config": config}
    if "t_case" not in npz_data:
        tau_grid = t_eval * U_INF / CHORD
        idx_case = ((tau_grid >= TAU_START - HEAD_MARGIN_TAU)
                    & (tau_grid <= TAU_END + HEAD_MARGIN_TAU))
        t_case = t_eval[idx_case]
        cl_case = analytic_solution(t_case, omega_b, CASE_F_P, AMPLITUDE)
        npz_data["t_case"] = t_case.astype(np.float32)
        npz_data["cl_case"] = cl_case.astype(np.float32)
        npz_data["case_f_p"] = np.float32(CASE_F_P)
        npz_data["a_b"] = np.float32(A_B)
        np.savez(npz_path, **npz_data)
        print(f"persisted the single-case trajectory (f_p = {CASE_F_P} Hz) to {npz_path}")

    runtime = time.perf_counter() - t0
    write_readme(runtime, len(f_p_values), save_dir)
    logger.info("Done in %.1f s -> %s", runtime, save_dir)


if __name__ == "__main__":
    main()
