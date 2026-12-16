"""
Sketch of how the tongue couplings :math:`\\hat F^{12}` and :math:`\\hat F^{21}` are read off the
deployed lock map, for the pitching report.

Axes follow the Arnold maps of the report: pitching frequency horizontally, pitching amplitude
vertically, so a tongue is a wedge with its apex on the amplitude axis at the tongue centre. The
boundary line of a candidate coefficient is the line where the case would sit exactly on the
tongue edge; every case therefore yields one bound (locked: the boundary must reach it, not
locked: it must stop short), and the band between the two binding lines is the set of coefficients
that satisfy both.

Output: ``run/plots/report/figures/identificationSteps.pdf``.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "run/plots/urans_locking_classification/herrmann_locking_table.csv"
OUT = ROOT / "run/plots/report/figures/identificationSteps"

F_B = 14.67493
ALPHA0 = 3.5
R_STAR = 0.0996433
WIDTH_FACTOR = {"2:1": 8.0 * np.pi * R_STAR, "1:2": np.pi * R_STAR}

C_LOCK, C_OPEN = "tab:blue", "0.25"
C_LOW, C_UP, C_SEL = "tab:red", "tab:orange", "black"

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5})


def load_rows(path: Path) -> list[dict]:
    """
    Read the deployed classification table.

    :param path: CSV with the deployed verdicts
    :type path: Path
    :return: one dict per case with amplitude ratio, frequency, branch, locked and degenerate flag
    :rtype: list[dict]
    """
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({"x": float(row["A_p_over_alpha0"]),
                         "f": float(row["f_p_Hz"]),
                         "branch": row["branch"],
                         "locked": row["locked"] == "True",
                         "degen": row["near_degenerate"] == "True"})
    return rows


def panel(ax: plt.Axes, rows: list[dict], centre: float, branch: str, freqs: set[float],
          lower: float, upper: float, selected: float, xlim: tuple[float, float],
          centre_label: str, title: str) -> None:
    """
    Draw one tongue: verdicts, the two binding boundaries, the selected boundary and the band.

    :param ax: target axes
    :type ax: plt.Axes
    :param rows: classification rows
    :type rows: list[dict]
    :param centre: tongue centre in [Hz]
    :type centre: float
    :param branch: branch label of the tongue ("2:1" or "1:2")
    :type branch: str
    :param freqs: pitching frequencies to show, in [Hz]
    :type freqs: set[float]
    :param lower: coefficient demanded by the binding locked case
    :type lower: float
    :param upper: coefficient permitted by the binding unlocked case
    :type upper: float
    :param selected: deployed coefficient
    :type selected: float
    :param xlim: frequency limits of the panel in [Hz]
    :type xlim: tuple[float, float]
    :param centre_label: short label of the centre line
    :type centre_label: str
    :param title: panel title
    :type title: str
    :return: None
    :rtype: None
    """
    wf = WIDTH_FACTOR[branch]
    amp = np.linspace(0.0, 0.30, 2)

    def boundary(coef: float, a: np.ndarray) -> np.ndarray:
        return centre - ALPHA0 * a * coef / wf

    f_low, f_up = boundary(lower, amp), boundary(upper, amp)
    band = "tab:green" if lower < upper else "tab:red"
    ax.fill_betweenx(amp, np.minimum(f_low, f_up), np.maximum(f_low, f_up),
                     facecolor=band, alpha=0.20, edgecolor=band, lw=0.8, zorder=1)

    for row in rows:
        if row["f"] not in freqs:
            continue
        if row["degen"]:
            ax.plot(row["f"], row["x"], "x", ms=6.5, mew=1.4, color="0.45", zorder=6)
        elif row["locked"] and row["branch"] == branch:
            ax.plot(row["f"], row["x"], "o", ms=7.5, mfc=C_LOCK, mec="white", mew=0.8, zorder=7)
        elif row["locked"]:
            ax.plot(row["f"], row["x"], "o", ms=6.5, mfc="0.78", mec="white", mew=0.7, zorder=5)
        else:
            ax.plot(row["f"], row["x"], "o", ms=7.5, mfc="white", mec=C_OPEN, mew=1.4, zorder=7)

    ax.plot(boundary(lower, amp), amp, ls="--", color=C_LOW, lw=1.8, zorder=4)
    ax.plot(boundary(upper, amp), amp, ls=":", color=C_UP, lw=2.2, zorder=4)
    ax.plot(boundary(selected, amp), amp, ls="-", color=C_SEL, lw=2.0, zorder=5)

    ax.axvline(centre, color="0.5", lw=0.8, zorder=2)
    ax.text(centre, 0.275, centre_label + "  ", ha="right", va="top", fontsize=7.5,
            color="0.35", zorder=9)

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 0.30)
    ax.set_xlabel(r"pitching frequency  $f_p$  [Hz]")
    ax.set_ylabel(r"$A_p/\alpha_0$", labelpad=6)
    ax.set_title(title, fontsize=9, pad=5)


def main() -> None:
    """Render the sketch into the report figures directory."""
    rows = load_rows(CSV)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.35, wspace=0.30)

    panel(axes[0], rows, F_B / 2.0, "2:1", {6.0, 7.0}, 4.785, 2.415, 5.333, (4.55, 7.50),
          r"$f_b/2$", r"$F^{12}$  (2:1 tongue)")
    panel(axes[1], rows, 2.0 * F_B, "1:2", {27.0, 28.0}, 0.604, 0.805, 0.697,
          (26.2, 29.45), r"$2 f_b$", r"$F^{21}$  (1:2 tongue)")

    handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=C_LOCK, mec="white",
                      label="locked"),
               Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=C_OPEN, mew=1.4,
                      label="not locked"),
               Line2D([], [], color=C_LOW, ls="--", lw=1.8, label="least allowed"),
               Line2D([], [], color=C_UP, ls=":", lw=2.2, label="most allowed"),
               Line2D([], [], color=C_SEL, lw=2.0, label="used"),
               Patch(facecolor="tab:red", alpha=0.4, label="impossible"),
               Patch(facecolor="tab:green", alpha=0.4, label="allowed")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=7,
               frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=1.2,
               handlelength=1.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {OUT}.pdf")


if __name__ == "__main__":
    main()
