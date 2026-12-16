"""The linear forced-oscillator spectrum of the f_p/f_b = 0.27 case, overlaid with the URANS
spectrum of the same case (both peak-normalized), in the forces-notebook style (log-log PSD
vs Sr, the 1-2-5 x-ticks). Saves into the ode_linear analysis directory and the report."""
import sys
from os import makedirs
from os.path import join, dirname, abspath
ROOT = dirname(dirname(abspath(__file__)))
MODEL_DIR = join(ROOT, "modeling_synchronization")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch as pt
import analyze_synchronization_stuart_landau as sl
import analyze_synchronization_stuart_landau_extended as ext

F_P = 4.0
base = join(ROOT, "run", "plots", "synchronization_analysis_2_linear_ode")
d = np.load(join(ext.DATA_DIR, "spectra_model_linear_ode_A0.350_scaled.npz"))
f_p_all, f_cl, a_cl = d["f_p"], d["f_cl"], d["a_cl"]
i = int(np.argmin(np.abs(f_p_all - F_P)))
f_lin = np.asarray(f_cl, dtype=float)
a_lin = np.asarray(a_cl[i], dtype=float)
Sr_lin = f_lin * sl.CHORD / sl.U_INF
a_lin_n = a_lin / a_lin.max()

amplitudes_cfd = pt.load(sl.CFD_PT, weights_only=False)
cfd = amplitudes_cfd["0.35"]
j = int(np.argmin(np.abs(np.asarray(cfd["f_p"], dtype=float) - F_P)))
# the FULL no-padding amplitude spectrum (the forces notebook's exact call)
f_ur, a_ur = sl.compute_fft(np.asarray(cfd["cl_inter"], dtype=float)[j],
                            sl.DT, zero_padding=1)
Sr_ur = np.asarray(f_ur, dtype=float) * sl.CHORD / sl.U_INF
a_ur = np.asarray(a_ur, dtype=float)
a_ur_n = a_ur / a_ur.max()

ext.apply_style(False)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(Sr_lin, a_lin_n, color="C0", label="linear ODE")
ax.plot(Sr_ur, a_ur_n, color="C1", label="URANS")
ax.axvline(sl.F_B * sl.CHORD / sl.U_INF, ls=":", color="black", label=r"$f_b$")
ax.axvline(F_P * sl.CHORD / sl.U_INF, ls="--", color="black", label=r"$f_p$")
ax.set_xlabel(r"$Sr$ $[\mathrm{-}]$")
ax.set_ylabel(r"$\mathrm{PSD}$")
ax.set_yscale("log")
ax.set_xscale("log")
ax.set_ylim(1e-8, 3)
ax.set_xlim(1e-2, 0.4)
ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
ax.set_xticklabels([r"$\mathdefault{0.01}$", r"$\mathdefault{0.02}$", r"$\mathdefault{0.05}$",
                    r"$\mathdefault{0.1}$", r"$\mathdefault{0.2}$", r"$\mathdefault{0.4}$"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
fig.tight_layout()
ax.grid(visible=True, which="major", linestyle="-", alpha=0.45, color="black", axis="x")
ax.minorticks_on()
ax.tick_params(axis="x", which="minor", bottom=False)
ax.grid(visible=True, which="minor", linestyle="--", alpha=0.35, color="black", axis="x")
leg = fig.legend(ncol=4, loc="upper center", fontsize=8)
fig.canvas.draw()
bbox = leg.get_window_extent()
fig.subplots_adjust(top=max(0.5, bbox.y0 / (fig.dpi * fig.get_figheight()) - 0.01))
for d_out in (base, join(ROOT, "run", "plots", "report", "figures")):
    makedirs(d_out, exist_ok=True)
    fig.savefig(join(d_out, "linearOdeSpectrum.png"), facecolor="white")
    fig.savefig(join(d_out, "linearOdeSpectrum.pdf"), facecolor="white")
print("linearOdeSpectrum saved (the ode dir + the report)")
