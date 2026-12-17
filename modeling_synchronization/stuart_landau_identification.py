r"""
    The identification machinery of the extended Stuart-Landau model: the nonresonant
    diagnostic, the tongue-width regression, the classification-loss machinery, the constraint
    intervals, the classification matches, the sideband calibration and the relaxation-scale
    calibration. The module imports the solvers from ``stuart_landau_model_core.py``; the
    producer orchestrates the fits and persists the results.

    The module keeps the documented campaign value ``F_B = 14.67493`` Hz locally (the
    classification baselines require it; the constants.py discrepancy is an open owner
    decision). The temporary import of ``compute_spectrum`` from the single-harmonic module
    is re-wired when rung 3 goes untracked.
"""
import numpy as np
import torch as pt
from scipy.optimize import minimize
from scipy.signal import detrend
from stuart_landau_model_core import solve_case
from utils import classify_locking
from analyze_synchronization_stuart_landau import compute_spectrum  # the temporary: re-wired at the rung-3 untracking
from constants import (CALIB_AMPLITUDE, CALIB_CASE, CHORD, CFD_KEY, DT, DT_MATCH,
                       F1_2_INITIAL, F2_1_INITIAL, F0_1_INITIAL, F_B, NONRES_FREQS,
                       RES_CASE, SETTLE_RELAXATION_TIMES, SUB_FREQS_12, SUB_FREQS_21,
                       TAU_FIT_UNPITCHED, TSTAR_CFD_END, TSTAR_END, TSTAR_START,
                       U_INF, URANS_AMPLITUDES as AMPLITUDES)


def measure_nonresonant(a_b0: float, cfd_pt: str) -> list[dict]:
    r"""
    Nonresonant diagnostic for the constant parametric coefficient :math:`F^0_0` (Herrmann et al.
    2020, Eq. (12)): far from all lock-on regions, the modified limit-cycle radius follows from
    the buffet-line amplitude of the CFD spectra,

    $$r_0'^2 = r_0^2 + \varepsilon F^0_0 / l_r \quad \Rightarrow \quad
      F^0_0 = l_r \left(r_0'^2 - r_0^2\right) / \varepsilon, \qquad l_r = s,$$

    and the modified limit-cycle frequency from the position shift of the buffet line,
    :math:`\Delta\omega_{LC} = \varepsilon \operatorname{Im} F^0_0` (plus the negligible
    :math:`\beta`-coupling). The diagnostic uses the high-side far-detuned cases
    :math:`f_p \in` ``NONRES_FREQS`` (the forced line and its leakage skirt lie outside the
    :math:`\pm 0.4` Hz window around :math:`f_b`, and the cases are outside the 1:1 and 1:2
    tongues for all amplitudes). The measured radius modification is **not** a constant per unit
    amplitude (it grows nonlinearly with :math:`\varepsilon`, consistent with the energy
    redistribution into the sideband families rather than with a linear correction of the radial
    growth), so the model is run with :math:`F^0_0 = 0` and the diagnostic is documented in the
    readme.

    :param a_b0: physical buffet-line amplitude of the unpitched reference in [-]
    :type a_b0: float
    :return: one diagnostic row per amplitude (amplitude, mean and standard deviation of the
             radius ratio :math:`r_0'/r_0` over the far-detuned cases) and the per-case rows
             (amplitude, pitching frequency, physical buffet-line amplitude, radius ratio and the
             parabolic line position)
    :rtype: tuple[list[dict], list[dict]]
    """
    cfd = pt.load(cfd_pt, weights_only=False)
    rows, per_case = [], []
    for a_str in AMPLITUDES:
        data = cfd[a_str]
        f_p_arr = np.asarray(data["f_p"])
        order = np.argsort(f_p_arr)
        ratios = []
        for i in order:
            if float(f_p_arr[i]) not in NONRES_FREQS:
                continue
            f_cl = np.asarray(data["f_cl"])[i]
            a_cl = np.asarray(data["a_cl"])[i]
            cl_w = np.asarray(data["cl_inter"])[i]
            msk = np.abs(f_cl - F_B) < 0.4
            energy = float(((cl_w - cl_w.mean())**2).sum())
            t_window = float(len(cl_w) * DT)
            j = np.where(msk)[0][int(np.argmax(a_cl[msk]))]
            if 0 < j < len(a_cl) - 1:
                y0, y1, y2 = np.log(a_cl[j - 1] + 1e-300), np.log(a_cl[j] + 1e-300), np.log(a_cl[j + 1] + 1e-300)
                den = y0 - 2.0 * y1 + y2
                d_pos = 0.5 * (y0 - y2) / den if den != 0.0 else 0.0
                f_pos = float(f_cl[j] + np.clip(d_pos, -0.5, 0.5) * (f_cl[1] - f_cl[0]))
            else:
                f_pos = float(f_cl[j])
            a_phys = float(np.sqrt(2.0 * a_cl[msk].max() * energy / t_window))
            ratios.append(a_phys / a_b0)
            per_case.append({"amplitude": float(a_str), "f_p": float(f_p_arr[i]),
                             "a_b_phys": a_phys, "radius_ratio": a_phys / a_b0, "f_b_line": f_pos})
        rows.append({"amplitude": float(a_str), "radius_ratio_mean": float(np.mean(ratios)),
                     "radius_ratio_std": float(np.std(ratios)), "n_cases": len(ratios)})
    return rows, per_case


def fit_f1_1(locking: dict, lam: float, beta: float) -> tuple[float, list[dict]]:
    r"""
    Identify the direct-drive magnitude of the first harmonic, :math:`F^1_1`, from the widths of
    the 1:1 lock-on region of the deployed CFD classification (Herrmann et al. 2020, Eq. (7)
    inverted). Their Eq. (17) relates the half-width of the :math:`n{:}1` lock-on region (in the
    pitching frequency, at the center :math:`f_0'/n`) to the coefficient per unit forcing
    amplitude:

    $$\Delta f_n = \frac{\varepsilon\, |F^1_n| \sqrt{1 + \beta^2}}{2 \pi n^2 r_0'}
       \quad \Rightarrow \quad |F^1_n| = \frac{2 \pi n^2 r_0'\, \Delta f_n}{\varepsilon \sqrt{1+\beta^2}},$$

    with :math:`r_0' \approx r_* = \sqrt{\lambda}` (``F^0_0`` is fixed to zero; the diagnostic
    shows an amplitude-dependent radius change that one constant cannot represent, see
    ``measure_nonresonant``). The half-widths are measured
    from the locked cases of the 1:1 branch of ``herrmann_locking_table.csv`` as (i) half the span
    of the locked cases and (ii) the distance of the upper locked edge from :math:`f_b` - the
    upper edge is uncontaminated (no competing tongue above the 1:1 tongue), while the lower edge
    merges with the 2:1 tongue at :math:`f_p \approx f_b/2` (the deployed classification counts
    the merged region as 1:1 whenever the forced line dominates, which inflates the span). The
    coefficient is the slope of a regression through the origin of the half-widths against
    :math:`\varepsilon = A_p`; the upper-edge regression is used, the span regression is reported
    for comparison.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: fitted squared limit-cycle radius :math:`\lambda` in [-] (:math:`r_0' = \sqrt{\lambda}`)
    :type lam: float
    :param beta: fitted dimensionless non-isochronicity ratio :math:`\beta=-l_i/l_r` in [-]
    :type beta: float
    :return: identified magnitude :math:`|F^1_1|` in [1/(s deg)] and the per-amplitude width table
    :rtype: tuple[float, list[dict]]
    """
    r_star = np.sqrt(lam)
    eps_list, span_list, up_list = [], [], []
    for a_str in AMPLITUDES:
        locked = sorted(f_p for (a, f_p), row in locking.items()
                        if a == a_str and row["locked"] and row["branch"] == "1:1")
        if len(locked) < 2:
            continue
        eps_list.append(float(a_str))
        span_list.append(0.5 * (locked[-1] - locked[0]))
        up_list.append(locked[-1] - F_B)
    eps = np.asarray(eps_list)
    span = np.asarray(span_list)
    up = np.asarray(up_list)
    k_span = float(eps @ span / (eps @ eps))  # Hz/deg, regression through the origin
    k_up = float(eps @ up / (eps @ eps))
    f1_1 = 4.0 * np.pi * r_star * k_up / np.sqrt(1.0 + beta**2)
    widths = [{"amplitude": e, "half_width_span": s, "half_width_upper": u,
               "upper_slope": u / e} for e, s, u in zip(eps_list, span_list, up_list)]
    print(f"  1:1 tongue widths (Hz): span {np.round(span, 2)}, upper edge {np.round(up, 2)}; "
          f"slopes k_span = {k_span:.2f}, k_up = {k_up:.2f} Hz/deg")
    return f1_1, widths


def classification_loss(f1_2: float, f2_1: float, sub_freqs: list[float], locking: dict,
                        lam: float, omega: float, beta: float, f1_1: float, f0_1: float,
                        f0_0: float, relax: float, tau_settle: float = 0.0) -> tuple[float, list[dict]]:
    r"""
    Mismatch between the extended model and the deployed CFD classification over a sub-grid of the
    1 Hz CFD frequency grid.

    For every amplitude and every frequency of ``sub_freqs`` the model is integrated over a
    window of the CFD record length and classified with the identical frequency-locking
    criterion:

    - window: the integration runs from :math:`t = 0` to ``TSTAR_CFD_END + tau_settle`` in
      convective units, evaluated directly at the 5 kHz decimation rate ``DT_MATCH``. The
      criterion band :math:`[0.5, 1.8]\,f_b` lies far below the Nyquist rate of that grid, so the
      decimated signal classifies exactly like the full-rate one,
    - settling: the window is cut to ``TSTAR_START <= tau <= TSTAR_CFD_END`` after shifting both
      limits by ``tau_settle``. The model starts on the unforced limit cycle at :math:`t = 0` with
      the drive switching on there, while the CFD record has already discarded its own transient,
      so the offset is what makes the two windows comparable. The window length is unchanged,
    - preprocessing: a linear detrend of the window, the same detrend as in the CFD pipeline,
    - verdict: ``utils.classify_locking`` on the detrended window, compared with the CFD verdict of
      the same (amplitude, frequency) case.

    The loss is a *count of verdict differences*, not a distance:

    - weight :math:`1` when locked/unlocked differs, i.e. the model places the case inside or
      outside a tongue where the CFD does not,
    - weight :math:`0.5` when both are locked but on different branches, for example the model
      locking a case 2:1 where the CFD counts the merged region 1:1,
    - excluded when either side flags ``near_degenerate`` (:math:`k f_p` within :math:`1/T` of
      :math:`f_b`), since the criterion cannot decide these. Excluded cases are recorded with
      ``excluded = True`` and contribute nothing.

    Two consequences matter for the callers. First, every case carries equal weight regardless of
    how far the model sits from the CFD edge, so the loss is a step function of the candidate. Its
    value is always a multiple of :math:`0.5` and whole ranges of candidates reproduce exactly the
    same number. That is why the fallback scan of ``fit_f1_2`` and ``fit_f2_1`` breaks exact ties
    at the geometric midpoint instead of taking the first minimum, and why the per-case rows are
    returned and scanned by ``_inert_cases``. Second, the caller varies one candidate at a time and
    passes the other as zero (plus ``f0_1 = 0``), and the sub-grids do not contain the other
    tongue's centre. The 2:1 window covers :math:`5` to :math:`10` Hz around :math:`f_b/2`, the
    1:2 window :math:`25` to :math:`29` Hz around :math:`2 f_b`, so a zeroed coefficient cannot
    act inside the window and the loss isolates the tongue under test.

    :param f1_2: candidate direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)],
                 zero in the 1:2 check
    :type f1_2: float
    :param f2_1: candidate conjugate coupling :math:`F^2_1` in [1/(s deg)], zero in the
                 2:1 check
    :type f2_1: float
    :param sub_freqs: pitching frequencies of the sub-grid in [Hz]
    :type sub_freqs: list[float]
    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f0_1: quadratic sideband coupling :math:`F^0_1` in [1/(s deg)]
    :type f0_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: classification loss (sum over all amplitudes and sub-frequencies, a multiple of
             :math:`0.5`) and one comparison row per case with the amplitude, the pitching
             frequency, the CFD branch, the model branch and the exclusion flag
    :rtype: tuple[float, list[dict]]
    """
    # model record: CFD length plus the settling discard, evaluated directly at the decimated rate
    # (the criterion band is far below the 5 kHz Nyquist rate, so no full-rate integration needed)
    t_eval = np.arange(0.0, (TSTAR_CFD_END + tau_settle) * CHORD / U_INF, DT_MATCH)
    tau = t_eval * U_INF / CHORD
    # the offset by tau_settle only moves the window past the model's own transient, its length
    # must stay equal to the CFD record length for the classifier to see the same frequency
    # resolution (1/T) as on the CFD side
    idx_window = (tau > TSTAR_START + tau_settle) & (tau <= TSTAR_CFD_END + tau_settle)
    t_window = float(idx_window.sum() * DT_MATCH)
    loss, details = 0.0, []
    for a_str in AMPLITUDES:
        amplitude = float(a_str)
        for f_p in sub_freqs:
            row = locking[(a_str, float(f_p))]
            cl = solve_case(f_p, t_eval, lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0,
                            relax, amplitude)
            # same preprocessing as the CFD spectra: linear detrend, then the deployed criterion
            x = detrend(cl[idx_window], type="linear")
            res = classify_locking(x, 1.0 / DT_MATCH, t_window, float(f_p), F_B)
            # a case the criterion cannot decide on either side carries no information, it is
            # recorded for the inert scan but adds nothing to the loss
            if row["near_degenerate"] or res["near_degenerate"]:
                details.append({"amplitude": amplitude, "f_p": float(f_p), "cfd": row["branch"],
                                "model": res["branch"], "excluded": True})
                continue
            # discrete mismatch, a locked/unlocked difference counts 1, a branch difference among
            # commonly locked cases 0.5, so every loss is a multiple of 0.5 (step function with
            # plateaus, the callers break the ties at the interval midpoint)
            mismatch = 0.0
            if row["locked"] != res["locked"]:
                mismatch = 1.0
            elif row["locked"] and row["branch"] != res["branch"]:
                mismatch = 0.5
            loss += mismatch
            details.append({"amplitude": amplitude, "f_p": float(f_p), "cfd": row["branch"],
                            "model": res["branch"], "excluded": False})
    return float(loss), details


def _inert_cases(details_per_candidate: list[list[dict]]) -> list[list[float]]:
    r"""
    The scan cases that respond identically to every candidate of a classification match.

    A scan case moves the selected coefficient only if at least two candidates classify it
    differently. Cases whose (cfd, model, excluded) verdict is the same for every candidate
    contribute the same mismatch to every loss and cancel, so they are evaluated but not
    discriminating.

    :param details_per_candidate: the per-case comparison rows of every candidate
    :type details_per_candidate: list[list[dict]]
    :return: sorted ``[amplitude, f_p]`` pairs of the non-discriminating cases
    :rtype: list[list[float]]
    """
    per_case = []
    for details in details_per_candidate:
        per_case.append({(round(row["amplitude"], 3), float(row["f_p"])):
                         (row["cfd"], row["model"], row["excluded"]) for row in details})
    common = set(per_case[0]).intersection(*per_case[1:])
    inert = [key for key in common if len({rows[key] for rows in per_case}) == 1]
    return [[amp, f_p] for amp, f_p in sorted(inert)]


def _tongue_interval(locking: dict, branch: str, center: float, width_factor: float,
                     r_star: float) -> tuple[float, float]:
    r"""
    Constraint interval of a tongue-driving coefficient from the deployed CFD classification.

    The tongue is assumed symmetric, with the half-width in the pitching frequency
    :math:`\Delta f(\varepsilon) = \varepsilon\, k` around the center ``center`` (in Hz). The
    slope :math:`k` is the coefficient divided by ``width_factor``, :math:`k = |F| /
    \text{width\_factor}`. Each CFD case below the center therefore yields one bound on the
    *coefficient*: a locked case requires
    :math:`|F| \geq \text{width\_factor}\,(\text{center} - f_p)/\varepsilon`, an unlocked case
    requires :math:`|F| < \text{width\_factor}\,(\text{center} - f_p)/\varepsilon`. The local
    variable ``slope`` holds this coefficient value, not the slope. The amplitude enters only as
    :math:`1/\varepsilon`, which is why the bounds of the five amplitudes scale inversely with
    :math:`A_p` (a doubling of :math:`A_p` halves every bound). Cases flagged ``near_degenerate``
    (within :math:`1/T` of a rational line) are skipped, since the criterion cannot decide them.

    Only the lower side of the tongue constrains the interval: above the center the
    classification is contaminated by the neighbouring tongue (at :math:`f_p \approx f_b/2` the
    1:1 and 2:1 tongues merge, at :math:`f_p \approx 2 f_b` the grid ends), so the upper side is
    not used.

    The coefficient follows from the half-width relation of Herrmann et al. (2020, Eqs. (17) and
    (21); report Eqs. ``width-n1`` and ``width-12``), inverted with :math:`\beta = 0` (the
    campaign value, so :math:`\sqrt{1+\beta^2} = 1`) and :math:`r_0' \approx r_* = \sqrt{\lambda}`
    (the unforced limit-cycle radius, the only radius estimate available at this step):

    - ``width_factor`` :math:`= 4 \pi n r_*` for the :math:`n{:}1` tongues, i.e.
      :math:`4 \pi r_* = 1.253` for the 1:1 tongue (:math:`n = 1`) and :math:`8 \pi r_* = 2.504`
      for the 2:1 tongue (:math:`n = 2`; the factor carries the coefficient unit per Hz/deg),
    - ``width_factor`` :math:`= 2 \pi` for the parametric 1:2 tongue (:math:`n{:}2` with
      :math:`n = 1`), whose width relation has no :math:`r_*` because the conjugate drive scales
      with the response amplitude, so :math:`r` cancels.

    Two approximations keep this a factor of :math:`O(1)` rather than an exact inversion: the
    radius at the tongue edge is not :math:`r_*` (the drive changes the response amplitude, here
    by up to about :math:`30\,\%`). The model is driven by a real sine whose resonant Fourier
    component is half the physical amplitude; the width factors above carry this factor
    uniformly (Herrmann et al.'s Eqs. (7)/(8) applied with
    :math:`\varepsilon\hat F^{1n} \to A_p \hat F^{1n}/2`), confirmed by the weak-amplitude 1:1
    tongue test of 2026-12-12. The analytic step bounds the coefficient; a consistent interval
    is reduced to its geometric midpoint directly, while an empty or open interval is handled by
    the classification match (see ``fit_f1_2`` and ``fit_f2_1``).

    The two bounds come from cases at different amplitudes, whose verdicts need not be mutually
    consistent, so the interval can be empty (``upper <= lower``) or still open
    (``upper = inf``). Both are legal returns and are handled by the caller, which falls back to
    a placeholder box around the lower bound (see ``fit_f1_2``). For this campaign the 2:1
    interval is empty: the 2:1-locked case at :math:`A_p/\alpha_0 = 0.20`, :math:`f_p = 6` Hz
    demands :math:`|F^{12}| \geq 4.79`, while the unlocked (drift-fail) case at :math:`0.10`,
    :math:`f_p = 7` Hz demands :math:`|F^{12}| < 2.42`. The 1:2 interval is consistent,
    :math:`12.12 \leq |F^{21}| < 16.16`, from the locked case at :math:`A_p = 0.7` deg,
    :math:`f_p = 28` Hz and the unlocked case at :math:`A_p = 0.525` deg, :math:`f_p = 28` Hz.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param branch: branch name of the tongue ("2:1" or "1:2")
    :type branch: str
    :param center: tongue center in the pitching frequency in [Hz]
    :type center: float
    :param width_factor: coefficient per unit tongue slope, :math:`|F| =
                         \text{width\_factor}\, k`; :math:`4 \pi n r_*` for the
                         :math:`n{:}1` tongues (``8*np.pi*r_star`` for the 2:1 tongue) and
                         :math:`2 \pi` for the parametric 1:2 tongue
    :type width_factor: float
    :param r_star: limit-cycle radius :math:`r_* = \sqrt{\lambda}` in [-]
    :type r_star: float
    :return: lower and upper bound of the coefficient in [1/(s deg)], the interval can be empty
             (``upper < lower``) or unbounded (``upper = inf``), see the notes above, and a dict
             with the cases that set the bounds (``{"lower": [[amp_deg, f_p_Hz], ...],
             "upper": ...}``; empty if no case sets that bound)
    :rtype: tuple[float, float, dict]
    """
    lower, upper = 0.0, np.inf
    lower_cases, upper_cases = [], []
    for (a_str, f_p), row in locking.items():
        if row["near_degenerate"] or f_p >= center:
            continue
        slope = width_factor * (center - f_p) / float(a_str)
        if row["locked"] and row["branch"] == branch:
            if slope > lower:
                lower, lower_cases = slope, [[float(a_str), float(f_p)]]
            elif slope == lower:
                lower_cases.append([float(a_str), float(f_p)])
        elif not row["locked"]:
            if slope < upper:
                upper, upper_cases = slope, [[float(a_str), float(f_p)]]
            elif slope == upper:
                upper_cases.append([float(a_str), float(f_p)])
    return float(lower), float(upper), {"lower": lower_cases, "upper": upper_cases}


def fit_f1_2(locking: dict, lam: float, omega: float, beta: float, f1_1: float, f0_0: float,
             relax: float, tau_settle: float = 0.0) -> tuple[float, dict]:
    r"""
    Identify the direct-drive magnitude of the second harmonic, :math:`F^1_2`, which drives the
    2:1 superharmonic lock-on tongue of the CFD (response at :math:`2 f_p \approx f_b`, i.e.
    :math:`f_p \approx f_b/2`), from the deployed classification (Herrmann et al. 2020, Eq. (17)
    with :math:`n = 2`): the constraint interval of the tongue-driving coefficient is computed
    from the locked and unlocked non-degenerate 2:1 cases below the center :math:`f_b/2`.

    A consistent interval (``lower < upper``) identifies the coefficient directly through its
    geometric midpoint, because the coefficient enters the tongue width multiplicatively and no
    further data are available inside the 1 Hz grid cell; the model is still evaluated once at
    that coefficient over the sub-grid as a consistency check, but the loss does not enter the
    identification. When the bounds contradict each other (``upper <= lower``) or are open
    (``upper = inf``), the upper end is replaced by a placeholder box around the lower bound and
    the coefficient is refined by a classification match over the sub-grid around the tongue
    (the 1 Hz CFD grid quantizes the tongue edges, and the merged 1:1/2:1 region above the center
    is decided by line dominance rather than by the tongue boundary, so the match decides inside
    the box). Among the mismatch-minimal candidates the one closest to the constraint midpoint
    is selected, because the loss counts whole cases and is therefore a step function with wide
    plateaus.

    For this campaign the 2:1 bounds contradict each other (see ``_tongue_interval``), so the
    interval is empty and the upper bound is the placeholder :math:`11.40` around the measured
    lower bound :math:`4.79`. The match selects from the minimum-loss plateau at the low end:
    :math:`4.785` at the resonant-balance relaxation (loss :math:`11.0` there, :math:`11.5` at
    :math:`5.333`), and :math:`5.333` at the growth-regime relaxation (where the two lowest
    candidates are tied at loss :math:`10.0` and the geometric-midpoint tie-break favours the
    second candidate).

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: identified magnitude :math:`|F^1_2|` in [1/(s deg)] and the report (interval,
             candidate rows, losses, per-case comparison at the selected coefficient, method flag
             and, for a consistent interval, the cases that set the bounds)
    :rtype: tuple[float, dict]
    """
    r_star = np.sqrt(lam)
    # width factor of the 2:1 wedge, 2*pi*n^2*r_star with n = 2 (beta = 0, r_0' ~ r_star), i.e.
    # 8*pi*r_star = 2.504; it converts "distance below f_b/2" into the coefficient value that puts
    # the case exactly on the analytic tongue edge
    lower, upper, bindings = _tongue_interval(locking, "2:1", F_B / 2.0, 8.0 * np.pi * r_star,
                                              r_star)
    if np.isfinite(upper) and lower < upper:
        # consistent constraints: the geometric midpoint of the admissible interval identifies
        # the coefficient; one model classification records the per-case comparison
        f1_2 = float(np.sqrt(lower * upper))
        loss, details = classification_loss(f1_2, 0.0, SUB_FREQS_12, locking, lam, omega, beta,
                                            f1_1, 0.0, f0_0, relax, tau_settle)
        report = {"lower": lower, "upper": upper, "candidates": [f1_2],
                  "losses": [loss], "details": details, "inert": [],
                  "method": "geometric_midpoint", "binding_cases": bindings}
        print(f"  2:1 interval: constraint interval [{lower:.2f}, {upper:.2f}] -> "
              f"F1_2 = {f1_2:.3f} 1/(s deg) (geometric midpoint)")
        return f1_2, report

    # the interval is empty or open (see _tongue_interval): for this campaign the locked and
    # unlocked 2:1 verdicts contradict each other, so the upper bound is a placeholder that only
    # keeps the candidate box finite around the measured lower bound
    upper = 2.0 * max(lower, F1_2_INITIAL)
    # log-spaced candidates: the coefficient enters the tongue width multiplicatively and the
    # interval spans a factor of about 2.4, so constant relative resolution is what is needed
    candidates = np.geomspace(max(lower, 1e-3), upper, 9)
    losses = []
    per_candidate = []
    for candidate in candidates:
        # full model run on the sub-grid around the tongue, classified with the deployed criterion
        # and compared case by case with the CFD verdicts (the interval only bounds, this decides)
        loss, details = classification_loss(float(candidate), 0.0, SUB_FREQS_12, locking, lam,
                                            omega, beta, f1_1, 0.0, f0_0, relax, tau_settle)
        losses.append(loss)
        per_candidate.append(details)
    losses = np.asarray(losses)
    # the loss counts misclassified cases, so it is a step function and ties are the rule: take the
    # tied candidate closest to the geometric midpoint of the interval. The 1e-9 weight is far
    # below any real loss difference (>= 0.5), so it only breaks exact ties and never overrides
    # the data; a plain argmin would return the smallest candidate instead
    mid = np.sqrt(lower * upper)
    best = int(np.argmin(losses + 1e-9 * np.abs(np.log(candidates / mid))))
    f1_2 = float(candidates[best])
    details = per_candidate[best]
    report = {"lower": lower, "upper": upper, "candidates": candidates.tolist(),
              "losses": losses.tolist(), "details": details,
              "inert": _inert_cases(per_candidate), "method": "classification_match"}
    print(f"  2:1 match: constraint interval [{lower:.2f}, {upper:.2f}], losses "
          f"{np.array2string(losses, precision=1)} -> F1_2 = {f1_2:.3f} 1/(s deg)")
    return f1_2, report


def fit_f2_1(locking: dict, lam: float, omega: float, beta: float, f1_1: float, f1_2: float,
             f0_0: float, relax: float, tau_settle: float = 0.0) -> tuple[float, dict]:
    r"""
    Identify the conjugate/parametric coupling :math:`F^2_1`, which drives the 1:2 subharmonic
    lock-on tongue of the CFD (response at :math:`f_p/2 \approx f_b`, i.e.
    :math:`f_p \approx 2 f_b`), from the deployed classification (Herrmann et al. 2020, Eq. (21)
    with :math:`n = 1`): the constraint interval of the symmetric-tongue slope around the center
    :math:`2 f_b` is computed from the locked and unlocked non-degenerate 1:2 cases below the
    center. Note that the single-harmonic analysis set this coefficient to zero (a large value
    produced a spurious subharmonic lock-on there), while the deployed CFD classification does
    show a 1:2 tongue at :math:`f_p = 28` Hz for :math:`A_p/\alpha_0 \geq 0.20` - the extended
    model thus *predicts* the subharmonic tongue from the same parametric term that had to be
    suppressed in the single-harmonic calibration.

    A consistent interval (``lower < upper``) identifies the coefficient directly through its
    geometric midpoint; the loss does not enter the identification and no candidate scan is
    performed. The model is evaluated once at that coefficient over the sub-grid and the
    per-case comparison is stored in the report as a consistency check. Only for an empty or
    open interval does the function fall back to the placeholder box and the classification
    match of ``fit_f1_2``.

    For this campaign the constraints are consistent and give the admissible interval
    :math:`[12.12, 16.16]`; its geometric midpoint is :math:`13.992`. The bound-setting cases
    are stored in the report (``binding_cases``) so the identification map can mark them without
    inventing a loss-only scan.

    :param locking: deployed CFD classification (``load_locking_table``)
    :type locking: dict
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: identified direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: identified magnitude :math:`|F^2_1|` in [1/(s deg)] and the report (interval,
             candidate rows, losses, per-case comparison at the selected coefficient, method flag
             and, for a consistent interval, the cases that set the bounds)
    :rtype: tuple[float, dict]
    """
    r_star = np.sqrt(lam)
    # width factor of the parametric 1:2 wedge, 2*pi (Herrmann Eq. (8)/(21) inverted with the
    # real-sine Fourier component A_p/2; no r_* because the conjugate drive scales with the
    # response amplitude, so r cancels), cf. _tongue_interval
    lower, upper, bindings = _tongue_interval(locking, "1:2", 2.0 * F_B, 2.0 * np.pi, r_star)
    if np.isfinite(upper) and lower < upper:
        # consistent constraints: the geometric midpoint fixes the coefficient, the single model
        # classification below is a consistency check only (no candidate scan, no loss selection)
        f2_1 = float(np.sqrt(lower * upper))
        loss, details = classification_loss(0.0, f2_1, SUB_FREQS_21, locking, lam, omega, beta,
                                            f1_1, 0.0, f0_0, relax, tau_settle)
        report = {"lower": lower, "upper": upper, "candidates": [f2_1],
                  "losses": [loss], "details": details, "inert": [],
                  "method": "geometric_midpoint", "binding_cases": bindings}
        print(f"  1:2 interval: constraint interval [{lower:.2f}, {upper:.2f}] -> "
              f"F2_1 = {f2_1:.3f} 1/(s deg) (geometric midpoint)")
        return f2_1, report

    # empty or open interval: same candidate box / loss / midpoint tie-break as in fit_f1_2
    upper = 2.0 * max(lower, F2_1_INITIAL)
    candidates = np.geomspace(max(lower, 1e-3), upper, 9)
    losses = []
    per_candidate = []
    for candidate in candidates:
        loss, details = classification_loss(0.0, float(candidate), SUB_FREQS_21, locking, lam,
                                            omega, beta, f1_1, 0.0, f0_0, relax, tau_settle)
        losses.append(loss)
        per_candidate.append(details)
    losses = np.asarray(losses)
    mid = np.sqrt(lower * upper)
    best = int(np.argmin(losses + 1e-9 * np.abs(np.log(candidates / mid))))
    f2_1 = float(candidates[best])
    details = per_candidate[best]
    report = {"lower": lower, "upper": upper, "candidates": candidates.tolist(),
              "losses": losses.tolist(), "details": details,
              "inert": _inert_cases(per_candidate), "method": "classification_match"}
    print(f"  1:2 match: constraint interval [{lower:.2f}, {upper:.2f}], losses "
          f"{np.array2string(losses, precision=1)} -> F2_1 = {f2_1:.3f} 1/(s deg)")
    return f2_1, report

def fit_f0_1(f_p_ref: float, lam: float, omega: float, beta: float, f1_1: float, f1_2: float,
             f2_1: float, f0_0: float, relax: float, tau_settle: float = 0.0,
             cfd_pt: str = "") -> tuple[float, dict]:
    r"""
    Identify the quadratic sideband coupling :math:`F^0_1` from the real CFD spectra of the
    calibration case (feature-based, as in the single-harmonic analysis but with the tongue-driving
    coefficients fixed): with :math:`(\lambda, \omega, \beta, F^1_1, F^1_2, F^2_1, F^0_0, s)` fixed,
    the magnitude :math:`|F^0_1|` is calibrated with a Nelder-Mead search such that the model
    spectrum of the calibration case reproduces the CFD peak amplitudes of the sum sideband
    :math:`a_\mathrm{sum}` (at :math:`f_b + f_p`) and the difference sideband
    :math:`a_\mathrm{diff}` (at :math:`f_b - f_p`). The direct-drive response :math:`a_p` is NOT
    part of the loss: it is set by :math:`F^1_1`, which is identified from the tongue widths (the
    width-based and amplitude-based values of :math:`F^1_1` differ by the finite-record pull-in
    bias, which is documented in the readme). The phases are set to zero, since the spectra
    constrain magnitudes only.

    :param f_p_ref: pitching frequency of the calibration case in [Hz]
    :type f_p_ref: float
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f1_2: identified direct drive of the second harmonic :math:`F^1_2` in [1/(s deg)]
    :type f1_2: float
    :param f2_1: identified conjugate coupling :math:`F^2_1` in [1/(s deg)]
    :type f2_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :param relax: radial relaxation scale :math:`s`
    :type relax: float
    :return: identified magnitude :math:`|F^0_1|` in [1/(s deg)] and the calibration report
             (targets, model peaks of the selected value)
    :rtype: tuple[float, dict]
    """
    # CFD targets: physical sideband peak amplitudes of the calibration case (precomputed spectra)
    cfd = pt.load(cfd_pt, weights_only=False)[CFD_KEY]
    f_p_cfd = np.asarray(cfd["f_p"])
    i_ref = int(np.argmin(np.abs(f_p_cfd - f_p_ref)))
    cl = np.asarray(cfd["cl_inter"][i_ref])
    t_arr = np.asarray(cfd["t_inter"][i_ref])
    energy = float(((cl - cl.mean())**2).sum())
    t_window = float(t_arr[-1] - t_arr[0])
    freqs_cfd, amps_cfd = np.asarray(cfd["f_cl"][i_ref]), np.asarray(cfd["a_cl"][i_ref])

    def phys_peak_cfd(f_target: float, half: float = 0.4) -> float:
        msk = np.abs(freqs_cfd - f_target) < half
        return float(np.sqrt(2.0 * amps_cfd[msk].max() * energy / t_window))

    targets = np.array([phys_peak_cfd(F_B + f_p_ref), phys_peak_cfd(F_B - f_p_ref)])

    # model evaluation on the CFD-length window of the calibration case (full-rate pipeline)
    t_eval = np.arange(0.0, (TSTAR_CFD_END + tau_settle) * CHORD / U_INF, DT)
    idx_window = ((t_eval * U_INF / CHORD > TSTAR_START + tau_settle)
                  & (t_eval * U_INF / CHORD <= TSTAR_CFD_END + tau_settle))

    def model_peaks(f0_1: float) -> np.ndarray:
        cl_model = solve_case(f_p_ref, t_eval, lam, omega, beta, f1_1, f1_2, f0_1, f2_1, f0_0,
                              relax, CALIB_AMPLITUDE)
        cl_model = cl_model[idx_window]
        f_cl_m, a_cl_m = compute_spectrum(cl_model)
        energy_m = float(((cl_model - cl_model.mean())**2).sum())
        t_model = float(len(cl_model) * DT)

        def phys_peak_model(f_target: float, half: float = 0.4) -> float:
            msk = np.abs(f_cl_m - f_target) < half
            if not msk.any():
                return 0.0
            return float(np.sqrt(2.0 * a_cl_m[msk].max() * energy_m / t_model))

        return np.array([phys_peak_model(F_B + f_p_ref), phys_peak_model(F_B - f_p_ref)])

    def loss(theta: np.ndarray) -> float:
        peaks = model_peaks(10.0**float(theta[0]))
        if not np.all(np.isfinite(peaks)):
            return 1e6
        return float(np.sum(np.log(np.maximum(peaks, 1e-12) / np.maximum(targets, 1e-12))**2))

    result = minimize(loss, x0=np.array([np.log10(F0_1_INITIAL)]), method="Nelder-Mead",
                      options={"maxiter": 40, "xatol": 1e-2, "fatol": 1e-4})
    f0_1 = 10.0**float(result.x[0])
    peaks = model_peaks(f0_1)
    print(f"  sideband calibration ({CALIB_CASE}): targets a_sum/a_diff = "
          f"{targets[0]:.3e}/{targets[1]:.3e}, model {peaks[0]:.3e}/{peaks[1]:.3e}, "
          f"loss = {result.fun:.3f} -> F0_1 = {f0_1:.3f} 1/(s deg)")
    return f0_1, {"targets": targets.tolist(), "peaks": peaks.tolist(), "loss": float(result.fun)}


def fit_relax(f_p_res: float, lam: float, omega: float, beta: float, f1_1: float,
              f0_0: float, tau_settle: float = 0.0, cfd_pt: str = "") -> tuple[float, dict]:
    r"""
    Identify the radial relaxation scale :math:`s` from the bounded near-resonance response of the
    real CFD data (as in the single-harmonic analysis, with :math:`F^1_1` already fixed by the
    tongue widths). The unforced identification excludes the growth transient (quasi-steady data
    only; the transient regression of the radial equation is infeasible on this data - the initial
    transient is the shock formation, not a small-amplitude Hopf growth), so the nearly neutral
    value :math:`\lambda` would leave the resonance unbounded. The scale :math:`s` is calibrated
    such that the model reproduces the CFD peak amplitude of the forced response at the
    near-resonant case :math:`f_p \approx f_b`. The scaling
    :math:`(\lambda, l) \rightarrow s (\lambda, l)` leaves the limit cycle and the far-detuned
    response untouched; at the resonance the radial balance of the locked state reads

    $$a_\mathrm{res}\, s\, |\lambda - a_\mathrm{res}^2| = \frac{\varepsilon F^1_1}{2},
      \qquad \varepsilon = A_p,$$

    so :math:`s` follows from the measured bounded response (in Herrmann et al. (2020) the
    corresponding coefficient :math:`\sigma_r` is identified from the growth transient). The
    second-harmonic and parametric contributions are off-resonant at this case (their drives sit
    at :math:`2 f_p \approx 2 f_b` and :math:`\omega_p \approx 2 \omega_0`, far detuned) and are
    set to zero during the calibration.

    :param f_p_res: pitching frequency of the near-resonant calibration case in [Hz]
    :type f_p_res: float
    :param lam: squared limit-cycle radius :math:`\lambda` in [-]
    :type lam: float
    :param omega: circular frequency :math:`\omega` in [rad/s]
    :type omega: float
    :param beta: dimensionless non-isochronicity ratio (:math:`\beta=-l_i/l_r`) in [-]
    :type beta: float
    :param f1_1: identified direct drive of the first harmonic :math:`F^1_1` in [1/(s deg)]
    :type f1_1: float
    :param f0_0: nonresonant correction :math:`F^0_0` in [1/(s deg)]
    :type f0_0: float
    :return: radial relaxation scale :math:`s` and the calibration report (target, model peak)
    :rtype: tuple[float, dict]
    """
    # CFD target: physical peak amplitude of the forced response at the near-resonant case
    cfd = pt.load(cfd_pt, weights_only=False)[CFD_KEY]
    f_p_cfd = np.asarray(cfd["f_p"])
    i_ref = int(np.argmin(np.abs(f_p_cfd - f_p_res)))
    cl = np.asarray(cfd["cl_inter"][i_ref])
    t_arr = np.asarray(cfd["t_inter"][i_ref])
    energy = float(((cl - cl.mean())**2).sum())
    t_window = float(t_arr[-1] - t_arr[0])
    freqs_cfd, amps_cfd = np.asarray(cfd["f_cl"][i_ref]), np.asarray(cfd["a_cl"][i_ref])
    msk = np.abs(freqs_cfd - f_p_res) < 0.4
    target = float(np.sqrt(2.0 * amps_cfd[msk].max() * energy / t_window))

    # model evaluation on the CFD-length window of the near-resonant case
    t_eval = np.arange(0.0, (TSTAR_CFD_END + tau_settle) * CHORD / U_INF, DT)
    idx_window = ((t_eval * U_INF / CHORD > TSTAR_START + tau_settle)
                  & (t_eval * U_INF / CHORD <= TSTAR_CFD_END + tau_settle))

    def loss(theta: np.ndarray) -> float:
        relax = 10.0**float(theta[0])
        cl_model = solve_case(f_p_res, t_eval, lam, omega, beta, f1_1, 0.0, 0.0, 0.0, f0_0,
                              relax, CALIB_AMPLITUDE)
        cl_model = cl_model[idx_window]
        f_cl_m, a_cl_m = compute_spectrum(cl_model)
        energy_m = float(((cl_model - cl_model.mean())**2).sum())
        t_model = float(len(cl_model) * DT)
        msk_m = np.abs(f_cl_m - f_p_res) < 0.4
        if not msk_m.any():
            return 1e6
        model_peak = float(np.sqrt(2.0 * a_cl_m[msk_m].max() * energy_m / t_model))
        return float(np.log(model_peak / target)**2)

    result = minimize(loss, x0=np.array([np.log10(400.0)]), method="Nelder-Mead",
                      options={"maxiter": 40, "xatol": 1e-2, "fatol": 1e-4})
    relax = 10.0**float(result.x[0])
    print(f"  relaxation-scale calibration ({RES_CASE}): target a_res = {target:.3e}, "
          f"loss = {result.fun:.3f} -> s = {relax:.3e} "
          f"(amplitude relaxation 1/(2 s lambda) = {1.0 / (2.0 * relax * lam):.4f} s)")
    return relax, {"target": target, "loss": float(result.fun)}

if __name__ == "__main__":
    pass
