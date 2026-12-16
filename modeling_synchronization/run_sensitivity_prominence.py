"""
Sensitivity of the spectral-peak locking classification (and the resulting
F11/F12/F21 identification) to the peak height / prominence thresholds.

The deployed criterion (utils.classify_locking / herrmann_synchronization.py)
keeps a band peak only if its height >= peak_frac*max and its prominence >=
prom_frac*max (band B=[0.5,1.8]*f_b, max = band maximum). Deployed: 5 % / 2 %.
This script reclassifies the 135 cached URANS cases for a grid of thresholds,
reports which verdicts flip, and (for settings that change the identification-
relevant tongues) recomputes F11/F12/F21.

Does NOT replace the deployed classification.
"""
from os.path import abspath, dirname, join
import json, sys, numpy as np

ROOT = abspath(join(dirname(__file__), ".."))
MODEL_DIR = dirname(abspath(__file__))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from csv import DictReader, DictWriter
from scipy.signal import decimate, detrend
import torch as pt
from utils import classify_locking
from analyze_synchronization_stuart_landau_extended import (
    fit_f1_1, fit_f1_2, fit_f2_1, fit_relax, SETTLE_RELAXATION_TIMES,
    U_INF, CHORD, F_B, AMPLITUDES, F_P_RES,
)

EXT_DIR = join(ROOT, "run", "plots", "synchronization_analysis_4_stuart_landau_extended",
               "resonant_balance")
HERE = join(EXT_DIR, "prominence_sensitivity")
CACHE = join(ROOT, "run", "data", "all_cl_and_ffts_scaled_zero_padding.pt")
SPECTRAL_CSV = join(ROOT, "run", "plots",
                    "urans_locking_classification", "spectral_peak_criterion",
                    "herrmann_locking_table.csv")

DECIMATION = 200
BAND = (0.5, 1.8)
ZERO_PADDING = 4
FAM_TOL = 2.0
DRIFT_LIMIT = 0.5


def load_deployed():
    dep = {}
    with open(SPECTRAL_CSV) as f:
        for row in DictReader(f):
            dep[(f"{float(row['amp_deg']):g}", float(row["f_p_Hz"]))] = row
    return dep


def classify_all(data, peak_frac, prom_frac):
    out = {}
    for a_str in AMPLITUDES:
        d = data[a_str]
        for i, f_p in enumerate(d["f_p"].tolist()):
            cl = np.asarray(d["cl_inter"][i], dtype=float)
            cl = detrend(decimate(detrend(cl), DECIMATION, ftype="fir", zero_phase=True))
            fs = 1e6 / DECIMATION
            t_window = len(cl) / fs
            r = classify_locking(cl, fs, t_window, float(f_p), F_B,
                                 band=BAND, zero_padding=ZERO_PADDING,
                                 peak_frac=peak_frac, prom_frac=prom_frac,
                                 fam_tol_cycles=FAM_TOL, drift_limit=DRIFT_LIMIT)
            out[(a_str, float(f_p))] = r
    return out


def diff_rows(deployed, current, peak_frac, prom_frac):
    rows = []
    for key, r in current.items():
        a_str, f_p = key
        dep = deployed[key]
        changed = (r["branch"] != dep["branch"]) or (str(r["locked"]) != dep["locked"])
        rows.append({
            "amp_deg": a_str, "f_p_Hz": f_p,
            "peak_frac": peak_frac, "prom_frac": prom_frac,
            "branch": r["branch"], "locked": r["locked"],
            "omega_osc_Hz": r["omega_osc"], "r_line": r["r_line"],
            "drift_cycles": r["drift_cycles"], "near_degenerate": r["near_degenerate"],
            "dep_branch": dep["branch"], "dep_locked": dep["locked"],
            "changed": changed,
        })
    return rows


def summarize(rows, peak_frac, prom_frac):
    changed = [r for r in rows if r["changed"]]
    by_branch = {}
    for r in rows:
        if r["locked"]:
            by_branch[r["branch"]] = by_branch.get(r["branch"], 0) + 1
    # changes by kind
    gained = [r for r in changed if r["locked"] and r["dep_locked"] == "False"]
    lost = [r for r in changed if (not r["locked"]) and r["dep_locked"] == "True"]
    relabeled = [r for r in changed if r not in gained and r not in lost]
    return {
        "peak_frac": peak_frac, "prom_frac": prom_frac,
        "n_locked": sum(1 for r in rows if r["locked"]),
        "n_by_branch": by_branch,
        "n_changed": len(changed),
        "n_gained_lock": len(gained),
        "n_lost_lock": len(lost),
        "n_relabeled": len(relabeled),
        "changed_cases": [
            {"amp_deg": r["amp_deg"], "f_p_Hz": r["f_p_Hz"],
             "dep": f"{r['dep_branch']}/locked={r['dep_locked']}",
             "now": f"{r['branch']}/locked={r['locked']}",
             "omega_osc_Hz": r["omega_osc_Hz"]}
            for r in changed
        ],
    }


def locking_for_fit(rows):
    locking = {}
    for r in rows:
        key = (f"{float(r['amp_deg']):g}", float(r["f_p_Hz"]))
        locking[key] = {"branch": r["branch"], "locked": bool(r["locked"]),
                        "omega_osc": float(r["omega_osc_Hz"]),
                        "r_line": float(r["r_line"]) if np.isfinite(float(r["r_line"])) else float("nan"),
                        "drift_cycles": float(r["drift_cycles"]) if r["drift_cycles"] not in (None, "nan") and np.isfinite(float(r["drift_cycles"])) else float("nan"),
                        "near_degenerate": bool(r["near_degenerate"])}
    return locking


def run_id(name, rows, lam, omega, beta):
    locking = locking_for_fit(rows)
    f0_0 = 0.0
    f1_1, widths11 = fit_f1_1(locking, lam, beta)
    relax0, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0)
    tau_settle = int(np.ceil(SETTLE_RELAXATION_TIMES / (2.0 * relax0 * lam) * U_INF / CHORD))
    relax, _ = fit_relax(F_P_RES, lam, omega, beta, f1_1, f0_0, tau_settle)
    f1_2, match12 = fit_f1_2(locking, lam, omega, beta, f1_1, f0_0, relax, tau_settle)
    f2_1, match21 = fit_f2_1(locking, lam, omega, beta, f1_1, f1_2, f0_0, relax, tau_settle)
    return {
        "name": name, "F1_1": f1_1, "F1_2": f1_2, "F2_1": f2_1,
        "relax": relax, "tau_settle": tau_settle,
        "match12": {"lower": match12["lower"], "upper": match12["upper"], "losses": match12["losses"]},
        "match21": {"lower": match21["lower"], "upper": match21["upper"], "losses": match21["losses"]},
        "n_locked_cfd": sum(1 for r in locking.values() if r["locked"]),
    }


def main():
    data = pt.load(CACHE, weights_only=False)
    deployed = load_deployed()
    dep_report = json.load(open(join(EXT_DIR, "identification_report.json")))
    lam, omega, beta = dep_report["unforced"]["lam"], dep_report["unforced"]["omega"], dep_report["unforced"]["beta"]

    # grid: prominence sweep at deployed peak_frac, plus a few joint settings
    settings = [
        (0.05, 0.005),
        (0.05, 0.01),
        (0.05, 0.02),   # deployed
        (0.05, 0.05),
        (0.05, 0.10),
        (0.05, 0.20),
        (0.02, 0.02),
        (0.10, 0.02),
        (0.10, 0.10),
    ]
    # unique, keep order
    seen = set(); grid = []
    for s in settings:
        if s not in seen:
            seen.add(s); grid.append(s)

    summaries = []
    all_changed = {}
    for peak_frac, prom_frac in grid:
        tag = f"peak{peak_frac:g}_prom{prom_frac:g}"
        print(f"\n=== {tag} ===")
        current = classify_all(data, peak_frac, prom_frac)
        rows = diff_rows(deployed, current, peak_frac, prom_frac)
        summ = summarize(rows, peak_frac, prom_frac)
        summaries.append(summ)
        print(f"  locked={summ['n_locked']}  changed={summ['n_changed']} (gained {summ['n_gained_lock']}, lost {summ['n_lost_lock']}, relabeled {summ['n_relabeled']})")
        for c in summ["changed_cases"]:
            print(f"    A={c['amp_deg']} f_p={c['f_p_Hz']:g} Hz: {c['dep']} -> {c['now']} (omega_osc={c['omega_osc_Hz']:.3f})")

        # write per-setting case table (only changed rows, plus a full table)
        full_path = join(HERE, f"cases_{tag}.csv")
        with open(full_path, "w", newline="") as f:
            w = DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        all_changed[tag] = summ["changed_cases"]

        # recompute identification when identification-relevant cases change
        # (any change at all can move F11 width / F12 / F21 interval; cheap enough to run when changed)
        if summ["n_changed"] > 0 and (peak_frac, prom_frac) != (0.05, 0.02):
            ident = run_id(tag, rows, lam, omega, beta)
            summ["identification"] = ident
            print(f"  -> F11={ident['F1_1']:.4g} F12={ident['F1_2']:.4g} F21={ident['F2_1']:.4g} s={ident['relax']:.4g}")
        elif (peak_frac, prom_frac) == (0.05, 0.02):
            summ["identification"] = "deployed (reference)"

    out = {
        "note": "Sensitivity of spectral-peak locking classification to peak height/prominence thresholds. Deployed = peak_frac 0.05, prom_frac 0.02. Band [0.5,1.8]*f_b, zero_padding 4, fam_tol 2/T, drift_limit 0.5 cycles. Identification recomputed only for settings with changed verdicts (model-side criterion unchanged).",
        "deployed": {"peak_frac": 0.05, "prom_frac": 0.02, "n_locked": 64,
                     "F1_1": float(dep_report["coefficients"][3]["value"]),
                     "F1_2": float(dep_report["coefficients"][4]["value"]),
                     "F2_1": float(dep_report["coefficients"][5]["value"])},
        "settings": summaries,
    }
    with open(join(HERE, "prominence_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)

    # compact summary csv
    cols = ["peak_frac","prom_frac","n_locked","n_changed","n_gained_lock","n_lost_lock","n_relabeled","F1_1","F1_2","F2_1"]
    with open(join(HERE, "prominence_sensitivity_summary.csv"), "w", newline="") as f:
        w = DictWriter(f, fieldnames=cols); w.writeheader()
        for s in summaries:
            ident = s.get("identification")
            row = {k: s.get(k) for k in cols}
            if isinstance(ident, dict):
                row.update({k: ident[k] for k in ("F1_1","F1_2","F2_1")})
            elif ident == "deployed (reference)":
                row.update({"F1_1": out["deployed"]["F1_1"], "F1_2": out["deployed"]["F1_2"], "F2_1": out["deployed"]["F2_1"]})
            w.writerow(row)

    print(f"\nwritten {HERE}")
    return out


if __name__ == "__main__":
    main()
