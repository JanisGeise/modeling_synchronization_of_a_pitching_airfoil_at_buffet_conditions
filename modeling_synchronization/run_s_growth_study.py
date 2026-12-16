r"""
The $s$-growth study: re-run the identification and every figure affected by the relaxation
scale with $s$ identified from the **unforced start-up growth transient** (the Herrmann-style
route), for comparison against the deployed resonant-balance value ($s = 603.9$ 1/s).

Background (2026-12-14): the start-up segment of the unforced record contains a clean
logistic growth of the $c_L'$ envelope from ~0.05 to the limit-cycle amplitude
$r_\star = 0.0996$.  A Herrmann-style regression of $\dot r = s(\lambda - r^2) r$ on that
envelope yields $s \approx 850$--$890$ 1/s in the small-amplitude regime, while the deployed
resonant-balance value is $s = 603.9$ 1/s (fitted to the 64 % bulge of the 14 Hz calibration
case).  The discrepancy quantifies the amplitude-range limitation of the constant-coefficient
model.  This study re-runs the full pipeline with the growth-regime value so the affected
figures can be compared against the deployed ones.

Procedure
---------
1. Growth regression on the unforced start-up (the ``forces`` segments of the unpitched
   case, $t = 0$--$2.8$ s): rolling-mean subtraction, RMS envelope, logistic fit of
   $\dot r = s(\lambda - r^2) r$ with $\lambda$ held at the deployed value.  A peak-envelope
   variant is fitted as the uncertainty range.
2. Monkey-patching: ``fit_relax`` returns the growth value (both passes), and every output
   directory is redirected into THIS subdirectory.  Nothing outside this directory is
   written or overwritten.  The analysis windows re-derive from the patched pass-1 value
   (the discard shifts from 122 tau to ~85 tau) -- that shift is part of the consequence
   being studied and is reported in the summary.
3. ``main()`` of the deployed identification script re-runs end-to-end with the patched
   values: the fits (the widths are $s$-independent and reproduce identically), the
   $\hat F^{01}$ refit, the model sweeps and every figure, all persisted here.
4. A summary JSON with the growth value, the variants and the deployed comparison.

Run (from the project root, ~5--10 min):
    pitching_venv/bin/python modeling_synchronization/run_s_growth_study.py

Status: set up 2026-12-14; the direct full-pipeline run of 2026-12-14 was interrupted
after the 0.175 sweep.  The completed figure set was produced by the recovery scripts
``make_preprint_figures.py``, ``make_preprint_figures_singles.py``, ``make_missing_figures.py``
and ``update_fitting_plot.py`` in this directory (see README_STUDY.md); the recovery
scripts were removed 2026-12-16 once the refactored renderers covered their outputs.
"""
import sys, os, json, glob
import numpy as np

PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STUDY_DIR = os.path.join(
    PROJECT, "run", "plots",
    "synchronization_analysis_4_stuart_landau_extended", "s_growth_study")

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau_extended as ext
from analyze_synchronization_stuart_landau import AMPLITUDES, F_B, U_INF, CHORD

LAM_DEPLOYED = 9.928784e-03   # 1/s-independent; identified from the settled unforced window
S_DEPLOYED = 603.9            # 1/s, the deployed resonant-balance value
T_B = 1.0 / F_B


# ---------------------------------------------------------------- step 1: growth regression
def growth_regression() -> tuple:
    """Herrmann-style regression of the radial equation on the unforced start-up envelope."""
    forces_dir = os.path.join(ext.UNPITCHED_DIR, "postProcessing", "forces")
    segs = sorted(glob.glob(os.path.join(forces_dir, "*", "coefficient.dat")),
                  key=lambda p: float(os.path.basename(os.path.dirname(p))))
    ts, cls = [], []
    for p in segs:
        a = np.loadtxt(p, comments="#")
        ts.append(a[:, 0]); cls.append(a[:, 4])          # Time, Cl
    t = np.concatenate(ts); cl = np.concatenate(cls)
    o = np.argsort(t); t, cl = t[o], cl[o]
    _, u = np.unique(t, return_index=True); t, cl = t[u], cl[u]
    dt = float(np.median(np.diff(t)))

    def roll(x, w):
        c = np.cumsum(np.insert(x, 0, 0.0)); r = (c[w:] - c[:-w]) / w
        out = np.full(len(x), r[0]); out[:len(r)] = r; out[len(r):] = r[-1]
        return out

    fluc = cl - roll(cl, max(int(2.0 * T_B / dt) | 1, 3))          # remove the mean establishment
    we = max(int(T_B / dt) | 1, 3)                                  # one shedding-period window
    n = len(t)
    idx = np.arange(we // 2, n - we // 2, we // 4)
    env_t = t[idx]
    env_rms = np.sqrt(roll(fluc ** 2, we)[idx] * 2.0)               # sinusoidal peak estimate
    env_pk = np.array([np.abs(fluc[i - we // 2:i + we // 2 + 1]).max() for i in idx])

    from scipy.optimize import curve_fit

    def logistic(tt, s, t0):
        return np.sqrt(LAM_DEPLOYED / (1.0 + np.exp(-2.0 * s * LAM_DEPLOYED * (tt - t0))))

    out = {}
    for name, env in (("rms", env_rms), ("peak", env_pk)):
        m = (env_t > 0.06) & (env_t < 0.60) & (env > 0.2 * np.sqrt(LAM_DEPLOYED)) \
            & (env < 1.6 * np.sqrt(LAM_DEPLOYED))
        p, _ = curve_fit(logistic, env_t[m], env[m], p0=[600.0, 0.25], maxfev=20000)
        res = env[m] - logistic(env_t[m], *p)
        out[name] = {"s": float(p[0]), "t0": float(p[1]),
                     "rms_residual": float(np.sqrt((res ** 2).mean())), "n_points": int(m.sum())}
        print(f"growth regression ({name} envelope): s = {p[0]:.4g} 1/s, "
              f"t0 = {p[1]:.3g} s, rms residual = {np.sqrt((res ** 2).mean()):.3g}")
    s_growth = out["rms"]["s"]
    return s_growth, out


# ---------------------------------------------------------------- step 2+3: patched re-run
def main() -> None:
    os.makedirs(STUDY_DIR, exist_ok=True)
    s_growth, variants = growth_regression()
    print(f"adopted growth value: s = {s_growth:.4g} 1/s "
          f"(deployed resonant-balance value: {S_DEPLOYED} 1/s)")

    # monkey-patches: the growth value for both relaxation passes, all outputs redirected here
    growth_report = {"target": 0.1636, "loss": variants["rms"]["rms_residual"],
                     "route": "unforced start-up growth regression (study override)"}
    ext.fit_relax = lambda *a, **k: (s_growth, dict(growth_report))
    ext.MODEL_TAG = "s_growth"
    ext.SAVE_DIR = STUDY_DIR
    ext.FIG_DIR_PADDLED = os.path.join(STUDY_DIR, "zero_padding")
    ext.FIG_DIR_NOPAD = os.path.join(STUDY_DIR, "no_zero_padding")
    ext.SLIDEV_DIR = os.path.join(STUDY_DIR, "slidev")
    ext.SLIDEV_DIR_NOPAD = os.path.join(STUDY_DIR, "slidev_no_zero_padding")
    for d in (ext.SAVE_DIR, ext.FIG_DIR_PADDLED, ext.FIG_DIR_NOPAD,
              ext.SLIDEV_DIR, ext.SLIDEV_DIR_NOPAD):
        os.makedirs(d, exist_ok=True)

    # the full deployed pipeline, end to end, with the patched relaxation value
    ext.main()

    # ---------------------------------------------------------------- step 4: the summary
    tau_settle_growth = int(np.ceil(6.0 / (2.0 * s_growth * LAM_DEPLOYED) * U_INF / CHORD))
    summary = {
        "s_deployed": S_DEPLOYED,
        "s_growth": s_growth,
        "s_growth_variants": variants,
        "ratio": s_growth / S_DEPLOYED,
        "tau_r_deployed_s": 1.0 / (2.0 * S_DEPLOYED * LAM_DEPLOYED),
        "tau_r_growth_s": 1.0 / (2.0 * s_growth * LAM_DEPLOYED),
        "windows": "re-derived from the growth value (the discard shifts 122 -> "
                   f"{tau_settle_growth} tau); documented as part of the consequence",
        "note": "study run: all outputs in this directory; the deployed plots are untouched",
    }
    with open(os.path.join(STUDY_DIR, "s_growth_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("summary written to", os.path.join(STUDY_DIR, "s_growth_summary.json"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
