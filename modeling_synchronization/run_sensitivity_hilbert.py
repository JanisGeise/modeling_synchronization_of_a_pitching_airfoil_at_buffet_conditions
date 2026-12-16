"""
Sensitivity check: recompute F11/F12/F21 identification using the Hilbert/phase-averaging
CFD locking table instead of the deployed spectral-peak CFD locking table.

Only the classification/constraint steps are rerun. The unforced model parameters and the
nonresonant diagnostic are reused from the deployed identification (they do not depend on the
CFD locking classification). Relaxation is recomputed consistently because it depends on F11.

This does NOT replace the deployed identification.
"""
from os.path import abspath, dirname, join
import json
import sys

MODEL_DIR = dirname(abspath(__file__))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from csv import DictReader
from analyze_synchronization_stuart_landau_extended import (
    fit_f1_1, fit_f1_2, fit_f2_1, fit_relax, SETTLE_RELAXATION_TIMES, TSTAR_START, TSTAR_CFD_END, TSTAR_END,
    U_INF, CHORD, F_P_RES,
)

ROOT = abspath(join(MODEL_DIR, ".."))
EXT_DIR = join(ROOT, "run", "plots", "synchronization_analysis_4_stuart_landau_extended",
               "resonant_balance")
HERE = join(EXT_DIR, "hilbert_criterion_sensitivity")
HILBERT_CSV = join(ROOT, "run", "plots", "urans_locking_classification", "hilbert_phase_criterion", "herrmann_locking_table.csv")
SPECTRAL_CSV = join(ROOT, "run", "plots", "urans_locking_classification", "spectral_peak_criterion", "herrmann_locking_table.csv")


def load_table(path):
    locking = {}
    with open(path) as f_in:
        for row in DictReader(f_in):
            key = (f"{float(row['amp_deg']):g}", float(row["f_p_Hz"]))
            locking[key] = {"branch": row["branch"], "locked": row["locked"] == "True",
                            "omega_osc": float(row["omega_osc_Hz"]),
                            "r_line": float(row["r_line"]),
                            "drift_cycles": float(row["drift_cycles"]) if row["drift_cycles"] != "nan" else float("nan"),
                            "near_degenerate": row["near_degenerate"] == "True"}
    return locking


def run_one(name, locking, lam, omega, beta):
    print(f"\n=== {name} ===")
    f0_0 = 0.0
    f1_1, widths11 = fit_f1_1(locking, lam, beta)
    print(f"F1_1: {f1_1:.6e}")

    relax0, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0)
    tau_settle = int(__import__('numpy').ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax0 * lam) * U_INF / CHORD))
    print(f"settling discard: {tau_settle} tau")
    relax, relax_report = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, tau_settle)
    print(f"relax (s): {relax:.6e}")

    f1_2, match12 = fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, relax, tau_settle)
    print(f"F1_2: {f1_2:.6e}  interval [{match12['lower']:.3f}, {match12['upper']:.3f}]  losses {match12['losses']}")

    f2_1, match21 = fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, relax, tau_settle)
    print(f"F2_1: {f2_1:.6e}  interval [{match21['lower']:.3f}, {match21['upper']:.3f}]  losses {match21['losses']}")

    return {
        "name": name,
        "F1_1": f1_1,
        "F1_2": f1_2,
        "F2_1": f2_1,
        "relax": relax,
        "tau_settle": tau_settle,
        "widths11": widths11,
        "match12": {"lower": match12["lower"], "upper": match12["upper"], "candidates": match12["candidates"], "losses": match12["losses"]},
        "match21": {"lower": match21["lower"], "upper": match21["upper"], "candidates": match21["candidates"], "losses": match21["losses"]},
        "n_locked_cfd": sum(1 for r in locking.values() if r["locked"]),
    }


def main():
    deployed = json.load(open(join(EXT_DIR, "identification_report.json")))
    lam = deployed["unforced"]["lam"]
    omega = deployed["unforced"]["omega"]
    beta = deployed["unforced"]["beta"]

    spectral = load_table(SPECTRAL_CSV)
    hilbert = load_table(HILBERT_CSV)

    res_spectral = run_one("spectral_peak (deployed table)", spectral, lam, omega, beta)
    res_hilbert = run_one("hilbert_phase_averaging (alternative table)", hilbert, lam, omega, beta)

    out = {
        "note": "Sensitivity check only. Recomputes F11/F12/F21 (and relaxation) against an alternative CFD locking table. F0_1 and nonresonant diagnostic are not recomputed. Model-side classification uses the deployed spectral criterion.",
        "deployed_report_values": {
            "F1_1": float(deployed["coefficients"][3]["value"]),
            "F1_2": float(deployed["coefficients"][4]["value"]),
            "F2_1": float(deployed["coefficients"][5]["value"]),
            "relax": float(deployed["coefficients"][8]["value"]),
            "tau_settle": int(deployed["coefficients"][9]["value"]),
        },
        "spectral_recomputed": res_spectral,
        "hilbert": res_hilbert,
    }
    out_path = join(HERE, "sensitivity_hilbert_cfd_table.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten: {out_path}")

    # compact markdown summary
    dep = out["deployed_report_values"]
    lines = []
    lines.append("# Hilbert CFD-table sensitivity (F11/F12/F21)")
    lines.append("")
    lines.append("Sensitivity check only. The deployed identification is unchanged.")
    lines.append("")
    lines.append("What changed: the CFD locking table used as identification target was replaced by the Hilbert/phase-averaging table (`urans_locking_classification/hilbert_phase_criterion/herrmann_locking_table.csv`).")
    lines.append("What was recomputed: F11 (1:1 widths), relaxation (depends on F11), F12 (2:1 constraint interval + fallback match), F21 (1:2 constraint interval, fallback match if the interval is inconsistent).")
    lines.append("What was not recomputed: unforced parameters, F0_0, F0_1 sideband calibration, nonresonant diagnostic, model-side classification (still spectral criterion).")
    lines.append("")
    lines.append("| quantity | deployed | spectral recomputed | Hilbert CFD table |")
    lines.append("|---|---:|---:|---:|")
    for k,label in [("F1_1","F1_1 [1/(s deg)]"),("F1_2","F1_2 [1/(s deg)]"),("F2_1","F2_1 [1/(s deg)]"),("relax","s [1/s]"),("tau_settle","tau_settle [tau]")]:
        lines.append(f"| {label} | {dep[k]:.6g} | {res_spectral[k]:.6g} | {res_hilbert[k]:.6g} |")
    lines.append(f"| CFD locked cases | 64 | {res_spectral['n_locked_cfd']} | {res_hilbert['n_locked_cfd']} |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- The Hilbert criterion has no residual-peak test; it can mark mixed cases as locked when the mean frequency is near k*f_p. This is why some 2:1/1:1 boundary cases flip locked and why F12/F21/edges can move.")
    lines.append("- The three rejected low-amplitude 2:1 cases (A_p/alpha_0=0.05, f_p=7 Hz; 0.10,7 Hz; 0.10,8 Hz) remain not locked in the Hilbert CFD table.")
    lines.append("- See `../../urans_locking_classification/readme.md` for the full criterion assessment.")
    with open(join(HERE, "readme.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written: {join(HERE, 'readme.md')}")


if __name__ == "__main__":
    main()
