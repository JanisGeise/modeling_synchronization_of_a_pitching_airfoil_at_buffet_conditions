"""Generate the rung-1 figure ``slReconstruction``: the raw unpitched URANS lift record
with the unforced Stuart-Landau reconstruction overlaid.

The figure is the first rung of the model-complexity ladder (the unforced oscillator, no
forcing term): it shows that the identified unforced parameters reproduce the measured
buffet oscillation - amplitude (the limit-cycle radius :math:`r_0 = \\sqrt{\\sigma_r/l_r}`,
the dotted lines) and frequency (the phase-matched overlay) - over the full record
including the initialization transient.

Recipe (the preserved generator; the original ad-hoc script was rebuilt from the deployed
figure and this recipe):

- the raw lift record of the unpitched simulation (``UNPITCHED_DIR``), the transient
  included, plotted as the gray line;
- the reconstruction :math:`c_L = \\bar c_L + r_0 \\cos(\\sigma_i (t - t_0) + \\varphi_0)`
  with the identified :math:`\\sigma` and :math:`l` (the coefficients CSV) and the
  phase matched at the settled-window start (the least-squares projection of the settled
  fluctuation onto the identified frequency), back-extrapolated over the full record;
- the dotted lines at :math:`\\bar c_L \\pm r_0` with the white-backed :math:`\\pm r_0`
  annotation at the right edge;
- the legend above the axes (upper center, two entries), the line width 1.4, the limits
  aligned with the data (the y-limits 0.8 to 1.04), the two-format export.

Outputs: ``report/figures/slReconstruction.{pdf,png}`` (the deployed copies) and
``synchronization_analysis_1_unforced/slReconstruction.{pdf,png}`` (the rung-1 home).
"""
import sys
from csv import DictReader
from os import makedirs
from os.path import join, dirname, abspath

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

MODEL_DIR = join(dirname(dirname(abspath(__file__))), "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau as sl

COEFF_CSV = join(sl.SAVE_DIR, "identified_coefficients.csv")
_BASE = sl.SAVE_DIR.rsplit("/", 1)[0]
OUT_DIRS = [join(_BASE, "synchronization_analysis_1_unforced"),
            join(_BASE, "report", "figures")]
LINE_WIDTH = 1.4
Y_LIMS = (0.80, 1.04)


def load_coefficients() -> dict:
    return {row["symbol"]: float(row["value"])
            for row in DictReader(open(COEFF_CSV))}


def main() -> None:
    coef = load_coefficients()
    lam, omega = coef["lambda"], coef["omega"]
    r_star = np.sqrt(lam)

    # the full unpitched record (the transient included, the raw lift)
    cl_raw = sl.load_force_coeffs(sl.UNPITCHED_DIR, usecols=[0, 4], names=["t", "cy"])
    t = np.asarray(cl_raw["t"].values, dtype=float)
    cy = np.asarray(cl_raw["cy"].values, dtype=float)
    tau = t * sl.U_INF / sl.CHORD

    # the settled window: the mean lift and the phase of the fluctuation at its start,
    # projected onto the identified frequency (the least-squares single-frequency fit)
    settled = tau >= sl.TSTAR_FIT_UNPITCHED
    c_bar = cy[settled].mean()
    t0 = t[settled][0]
    fluct = cy[settled] - c_bar
    projection = 2.0 * np.mean(fluct * np.exp(-1j * omega * (t[settled] - t0)))
    phase0 = np.angle(projection)
    print(f"the projected amplitude |A| = {np.abs(projection):.4f} vs r_0 = {r_star:.4f} "
          f"(the consistency of the identified amplitude and frequency)")

    # the reconstruction back-extrapolated over the full record
    c_rec = c_bar + r_star * np.cos(omega * (t - t0) + phase0)

    # the figure
    sl.apply_style(False)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(tau, cy, color="0.6", lw=LINE_WIDTH, label="URANS", zorder=2)
    ax.plot(tau, c_rec, color="C0", lw=LINE_WIDTH, label="Stuart–Landau", zorder=3)
    for sign in (+1.0, -1.0):
        ax.axhline(c_bar + sign * r_star, color="k", lw=0.8, ls=":", zorder=1)
    ax.text(0.985, c_bar, r"$\pm r_0$", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
    ax.set_xlim(tau[0], tau[-1])
    ax.set_ylim(*Y_LIMS)
    ax.set_xlabel(r"$\tau \quad [-]$")
    ax.set_ylabel(r"$c_L \quad [-]$")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, framealpha=0.8)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)

    for out_dir in OUT_DIRS:
        makedirs(out_dir, exist_ok=True)
        fig.savefig(join(out_dir, "slReconstruction.pdf"), bbox_inches="tight")
        fig.savefig(join(out_dir, "slReconstruction.png"), bbox_inches="tight",
                    facecolor="white", dpi=300)
    print(f"saved slReconstruction.pdf/png to {len(OUT_DIRS)} directories")


if __name__ == "__main__":
    main()
