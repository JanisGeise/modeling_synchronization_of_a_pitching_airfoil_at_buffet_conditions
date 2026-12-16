"""Generate the model-hierarchy comparison figure ``meanFreqResponseLadder``: the mean
frequency response at the strongest URANS amplitude with BOTH models' response lines
against the CFD markers.

The figure demonstrates the fourth rung of the model-complexity ladder (Herrmann et al.
2020, Fig. 2c): the extended model's line follows the 2:1 reference line
(:math:`f_{c_L} = 2 f_p`, the response entrained at twice the pitching frequency) through
the merged 1:1/2:1 region, which the single-harmonic model cannot produce - its line stays
at the buffet frequency there. The 1:1 plateaus of both models lie on the diagonal; the
width-based conservatism of the identification is visible at the plateau edges (the
amplitude-based and width-based identifications bracket the true coupling).

Data (all existing, no new solves):
- the CFD markers: the deployed classification (``urans_locking_classification/``),
- the single-harmonic line: ``synchronization_analysis_3_stuart_landau_single_harmonic/``
  (the CFD-length window classification),
- the extended line: ``synchronization_analysis_4_stuart_landau_extended/`` (the same
  window and criterion).

Output: ``report/figures/meanFreqResponseLadder.{pdf,png}``.
"""
import sys
from csv import DictReader
from os import makedirs
from os.path import join, dirname, abspath

import numpy as np
import matplotlib.pyplot as plt

ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import analyze_synchronization_stuart_landau_extended as ext

AMPLITUDE = "0.875"
F_B = ext.F_B
SINGLE_HARMONIC_NPZ = join(
    ext.DATA_DIR, f"spectra_model_single_harmonic_A{float(AMPLITUDE):.3f}_scaled.npz")
EXTENDED_NPZ = join(
    ext.DATA_DIR, f"spectra_model_{ext.MODEL_TAG}_A{float(AMPLITUDE):.3f}_scaled.npz")
# the home of the figure: the extended analysis (the figure's subject), the padded set
# primary with the no-padding mirror (the Arnold-figure convention for the
# padding-independent figures); the report's figures dir receives the deployed copies
OUT_DIRS = [ext.FIG_DIR_PADDLED,
            ext.FIG_DIR_NOPAD,
            join(ROOT, "run", "plots", "report", "figures")]


def load_model_lines() -> dict:
    """The two models' (f_p/f_b, omega_osc/f_b) pairs at AMPLITUDE from their npz caches
    (the CFD-length window's dominant response frequency, the same criterion and window
    for both models)."""
    lines = {}
    for tag, npz_path in (("single-harmonic", SINGLE_HARMONIC_NPZ), ("extended", EXTENDED_NPZ)):
        d = np.load(npz_path)
        f_p = np.asarray(d["f_p"], dtype=float)
        omega = np.asarray(d["omega_cfd"], dtype=float)
        order = np.argsort(f_p)
        lines[tag] = (f_p[order] / F_B, omega[order] / F_B)
    return lines


def load_cfd_markers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The deployed CFD markers at AMPLITUDE: (f_p/f_b, omega_osc/f_b, locked)."""
    locking = ext.load_locking_table()
    rows = sorted((f / F_B, locking[(a, f)]["omega_osc"] / F_B, locking[(a, f)]["locked"])
                  for (a, f) in locking if a == AMPLITUDE)
    return (np.array([x for x, _, _ in rows]), np.array([y for _, y, _ in rows]),
            np.array([l for _, _, l in rows]))


def main() -> None:
    ext.apply_style(False)
    fig, ax = plt.subplots(figsize=(6, 3))

    # the reference lines (the rational lock-on lines)
    ax.plot([0.0, 2.0], [0.0, 2.0], color="0.6", lw=0.8, ls="--", zorder=1)
    ax.plot([0.0, 0.9], [0.0, 1.8], color="0.6", lw=0.8, ls="--", zorder=1)
    ax.text(1.86, 1.72, r"$f_{c_L} = f_p$", fontsize=8, color="0.35", ha="right")
    ax.text(0.87, 1.72, r"$f_{c_L} = 2 f_p$", fontsize=8, color="0.35", ha="right")

    # the CFD markers (the line-style markers of the deployed mean-response figures)
    x_cfd, y_cfd, locked = load_cfd_markers()
    ax.plot(x_cfd[locked], y_cfd[locked], marker="o", color="tab:blue", ls="none",
            zorder=6, label="synchronization")
    ax.plot(x_cfd[~locked], y_cfd[~locked], marker="x", color="red", ls="none",
            zorder=6, label="no synchronization")

    # the two models' response lines
    lines = load_model_lines()
    ax.plot(lines["single-harmonic"][0], lines["single-harmonic"][1], color="C1", lw=1.0,
            zorder=4, label="Stuart\u2013Landau (single harmonic)")
    ax.plot(lines["extended"][0], lines["extended"][1], color="C0", lw=1.0, zorder=5,
            label="Stuart\u2013Landau (extended)")

    ax.set_xlim(0.2, 2.0)
    ax.set_ylim(0.0, 1.8)
    ax.set_xlabel(r"$f_p \, / \, f_b \quad [-]$")
    ax.set_ylabel(r"$f_{c_L} \, / \, f_b \quad [-]$")
    ax.text(0.03, 0.94, r"$A_p/\alpha_0 = 0.25$", transform=ax.transAxes, fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, framealpha=0.8, fontsize=8)
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)

    for out_dir in OUT_DIRS:
        makedirs(out_dir, exist_ok=True)
        fig.savefig(join(out_dir, "meanFreqResponseLadder.pdf"), bbox_inches="tight")
        fig.savefig(join(out_dir, "meanFreqResponseLadder.png"), bbox_inches="tight",
                    facecolor="white", dpi=300)
    print(f"saved meanFreqResponseLadder.pdf/png to {len(OUT_DIRS)} directories")


if __name__ == "__main__":
    main()
