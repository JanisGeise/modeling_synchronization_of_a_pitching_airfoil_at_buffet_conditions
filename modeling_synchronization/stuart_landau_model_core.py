r"""
    The solver core of the extended Stuart-Landau model: the right-hand side of the extended
    (forced) oscillator, the case solver and the unpitched reference amplitude (the catalogue
    pipeline). The module is the dependency root of the model family: the identification, the
    integration and the producer import the solvers from here.

    The extended-model-specific constants stay in the consumer modules; the shared physical
    constants come from ``constants.py``. ``F_B`` keeps the documented campaign value
    (14.67493 Hz) locally: the classification baselines require it (the constants.py
    discrepancy is an open owner decision).
"""
import numpy as np
from scipy.integrate import solve_ivp

from constants import CHORD, DT, F_B, TAU_FIT_UNPITCHED, U_INF, ZERO_PADDING
from utils import compute_fft


def rhs(t: float, state: np.ndarray, lam: float, omega: float, beta: float, f1_1: float,
        f1_2: float, f0_1: float, f2_1: float, f0_0: float, f_p: float, relax: float,
        amplitude: float) -> list[float]:
    r"""
    Right-hand side of the extended (forced) Stuart-Landau oscillator
    :math:`\dot z = \left(s(\lambda - |z|^2) + i[\omega + s\beta(|z|^2-\lambda)]\right) z + g(z, t)` with
    the forcing function of Herrmann et al. (2020, Eq. (4)), adapted to the real (sinusoidal)
    pitching drive and truncated after the second harmonic:

    $$g = \varepsilon F^0_0 z + \varepsilon \sin(\omega_p t)\left(F^0_1 z + F^1_1 + F^2_1 \bar z\right) + \varepsilon \sin(2 \omega_p t) F^1_2$$

    - :math:`F^1_1` (direct drive, first harmonic) produces the forced response at :math:`f_p`
      and the 1:1 lock-on tongue around :math:`f_p \approx f_b`;
    - :math:`F^1_2` (direct drive, second harmonic, the nonharmonic-forcing extension) produces
      the response at :math:`2 f_p` and the 2:1 superharmonic tongue around
      :math:`f_p \approx f_b / 2`;
    - :math:`F^0_1 z` (quadratic interaction, hierarchy level 3) multiplies the limit cycle with
      the real driving and generates the sum and difference sidebands :math:`f_b \pm f_p`;
    - :math:`F^2_1 \bar z` (conjugate/parametric coupling) acts as parametric pumping at
      :math:`\omega_p` and produces the 1:2 subharmonic tongue (response at :math:`f_p/2`) around
      :math:`f_p \approx 2 f_b`;
    - :math:`F^0_0 z` (constant parametric term) modifies the limit-cycle radius and frequency of
      the nonresonant response (their Eq. (12));
    - the :math:`F^0_m` terms with :math:`m \geq 2` and the higher harmonics
      :math:`F^1_m, F^2_1 (m \geq 2)` are set to zero (no resolvable 3:1 or higher tongues in the
      CFD classification; the :math:`F^0_m` terms average out of the long-term response).

    All coefficients are real (phases zero). The combinations :math:`F^0_1 + F^2_1` and
    :math:`F^0_1 - F^2_1` act on the real and imaginary parts of :math:`z`. The radial relaxation
    is scaled by ``relax``: the scaling :math:`(\lambda, l) \rightarrow s(\lambda, l)` leaves the
    limit cycle (amplitude :math:`\sqrt{\lambda}`, frequency) and the far-detuned response
    untouched, but shortens the amplitude relaxation time and thereby bounds the resonant
    response.

    :param t: time instant :math:`t` in [s]
    :type t: float
    :param state: state vector :math:`[\operatorname{Re} z, \operatorname{Im} z]`
    :type state: np.ndarray
    :param lam: squared unforced limit-cycle radius :math:`\lambda=r_*^2` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio :math:`\beta=-l_i/l_r` in [-]
    :type beta: float
    :param f1_1: direct drive, first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: direct drive, second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_1: quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f2_1: conjugate/parametric coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param amplitude: pitching amplitude :math:`\varepsilon = A_p` in [deg]
    :type amplitude: float
    :return: time derivative of the state vector
    :rtype: list[float]
    """
    x, y = state
    r2 = x**2 + y**2
    phase = 2.0 * np.pi * f_p * t
    drive1 = amplitude * np.sin(phase)
    drive2 = amplitude * np.sin(2.0 * phase)
    radial = relax * (lam - r2)
    angular = omega + relax * beta * (r2 - lam)
    return [radial * x - angular * y
            + (f1_1 + (f0_1 + f2_1) * x) * drive1 + f1_2 * drive2 + f0_0 * amplitude * x,
            radial * y + angular * x
            + (f0_1 - f2_1) * y * drive1 + f0_0 * amplitude * y]


def solve_case(f_p: float, t_eval: np.ndarray, lam: float, omega: float, beta: float,
               f1_1: float, f1_2: float, f0_1: float, f2_1: float, f0_0: float, relax: float,
               amplitude: float) -> np.ndarray:
    r"""
    Integrate the extended (forced) Stuart-Landau oscillator for one pitching frequency, starting
    on the limit cycle :math:`z(0) = \sqrt{\lambda}`.

    :param f_p: pitching frequency :math:`f_p` in [Hz]
    :type f_p: float
    :param t_eval: time instants to evaluate the solution at (starting at :math:`t = 0`) in [s]
    :type t_eval: np.ndarray
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: direct drive, first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: direct drive, second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_1: quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f2_1: conjugate/parametric coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :param amplitude: pitching amplitude :math:`\varepsilon = A_p` in [deg]
    :type amplitude: float
    :return: :math:`c_L(t) = \operatorname{Re} z(t)` at the evaluation instants (mean-subtracted)
    :rtype: np.ndarray
    """
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [np.sqrt(lam), 0.0], t_eval=t_eval,
                    args=(lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0, f_p, relax, amplitude),
                    method="DOP853", rtol=1e-8, atol=1e-10)
    assert sol.success, f"Integration failed for f_p = {f_p} Hz: {sol.message}"
    # copy the solution, since the view would keep the full solver buffer alive
    return sol.y[0].copy()


def unforced_reference_amplitude(t: np.ndarray, cl: np.ndarray,
                                 tau_start: float = TAU_FIT_UNPITCHED) -> float:
    r"""
    Physical amplitude of the buffet line of the unpitched simulation (quasi-steady window),
    computed with the catalogue pipeline (energy-scaled spectrum converted back to physical
    units). This is the reference of the nonresonant diagnostic: for a fixed limit-cycle
    waveform, the spectral line amplitude at :math:`f_b` is proportional to the limit-cycle
    radius, so the ratio of the forced far-detuned line amplitude to this reference measures the
    modified limit-cycle radius :math:`r_0'` of Herrmann et al. (2020, Eq. (12)).

    :param t: equidistant time instants in [s]
    :type t: np.ndarray
    :param cl: mean-subtracted :math:`c_L` fluctuation
    :type cl: np.ndarray
    :return: physical peak amplitude of the buffet line at :math:`f_b` in [-]
    :rtype: float
    """
    tau = t * U_INF / CHORD
    x = cl[tau > tau_start]
    f_cl, a_cl = compute_fft(x, DT, zero_padding=ZERO_PADDING)
    msk = np.abs(f_cl - F_B) < 0.4
    # compute_fft returns the raw (not energy-scaled) amplitudes of the catalogue pipeline; the
    # physical amplitude follows the same conversion as the stored CFD spectra,
    # a_phys = sqrt(2 (a_raw / E) E / T) = sqrt(2 a_raw / T)
    t_window = float(len(x) * DT)
    return float(np.sqrt(2.0 * a_cl[msk].max() / t_window))

if __name__ == "__main__":
    pass
