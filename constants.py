"""The single shared constants home of the campaign, at the repository root so both script
directories import the same module (owner decision 2026-12-16, superseding the plan §13.2
home): a pure constants module with no numerical routines. Consumers bootstrap the
repository root onto ``sys.path`` before importing; the refactored plotting scripts do so
in their sibling path bootstrap, and ``script_interface`` self-bootstraps. The model-side
scripts keep their own module-level constants until the model pass migrates them here
(their values are the authoritative duplicates in the meantime). Derived quantities that
involve computation stay in the model modules.
"""
from os.path import abspath, dirname, join

# ============================================================
# Repository paths
# ============================================================
# resolved from this file, never from a working directory
REPO_ROOT = dirname(abspath(__file__))
RUN_DIR = join(REPO_ROOT, "run")
DATA_DIR = join(RUN_DIR, "data")
DEFAULT_PLOTS_DIR = join(RUN_DIR, "plots")
DEFAULT_DATA_ROOT = DATA_DIR

# ============================================================
# Data layout
# ============================================================
UNPITCHED_SUBPATH = join("URANS_2D_Ma0.73_Re3e6",
                         "URANS_SALSA_alpha3.5deg_blockMesh_useRmod_useSmod_newMesh")
CFD_CACHE_NAME = "all_cl_and_ffts_scaled_zero_padding.pt"
LINEAR_ODE_CACHE_NAME = join("model_derived", "linear_ODE",
                             "spectra_model_linear_ode_A0.350_scaled.npz")
LOCKING_TABLE_SUBPATH = join("model_derived", "locking_table", "spectral.csv")
COEFF_CSV_SUBPATH = join("synchronization_analysis_3_stuart_landau_single_harmonic",
                         "identified_coefficients.csv")

# ============================================================
# Operating point
# ============================================================
U_INF = 242.16629       # m/s
CHORD = 1.0             # m
ALPHA0_DEG = 3.5        # deg, the static incidence of the unpitched reference case
F_B = 14.67493           # Hz, the buffet frequency: the documented campaign value. The
                         # precision was unified for the model pass (owner decision
                         # 2026-12-17): the classification and identification baselines
                         # were computed with this value (the earlier baseline-rendered
                         # value was 14.675)
DT = 1e-6               # s, the sampling step of the interpolated records

# ============================================================
# Analysis settings
# ============================================================
TAU_START = 150.0       # tau, the 32-cycle URANS analysis window start
TAU_END = 678.0         # tau, nominal window end (the record ends at tau = 678.09)
DECIMATION = 200        # the locking-classification decimation (5 kHz)
ZERO_PADDING = 4        # the FFT zero-padding factor of the catalogue spectra (4x)
N_FREQ = 1000           # minimum bin count of the shared spectrum helper (the spectra always
                        # cover the waterfall range: 2.1 f_b at the given zero-padding)
TAU_FIT_UNPITCHED = 300.0  # tau, the unforced (lambda, omega) fit window start (settled);
                           # the model modules keep their duplicates (TSTAR_FIT_UNPITCHED,
                           # TSTAR_FIT_FORCED, TSTAR_UNPITCHED_FIT) until the model pass

# ============================================================
# Configuration identifiers
# ============================================================
RESONANT_BALANCE = "resonant_balance"
S_GROWTH = "s_growth"
SINGLE_HARMONIC = "single_harmonic"
LINEAR_ODE = "linear_ode"
S_FROM_UNFORCED = "s_from_unforced"
S_FROM_RESONANT_BALANCE = "s_from_resonant_balance"

# ============================================================
# Fitted parameters (read from the model-fitting output, NOT constants)
# ============================================================
# the fitted parameters are not constants: they are read from the identified-coefficients
# CSV that the model fitting generates (the growth-route output of the extended model; the
# machine-readable source of truth)
EXTENDED_COEFF_CSV_SUBPATH = join("model_derived", "identified_coefficients",
                                  "s_from_unforced.csv")

# ============================================================
# Catalogue grids
# ============================================================
URANS_AMPLITUDES_DEG = (0.175, 0.35, 0.525, 0.7, 0.875)     # amplitudes that have been part of the URANS study
EXTENDED_AMPLITUDES_DEG = URANS_AMPLITUDES_DEG + (1.05, 1.225, 1.4)     # amplitudes for which the Stuart-Landau model should additionally extrapolate
URANS_FREQUENCIES_HZ = tuple(range(3, 30))  # 3-29 Hz, 1 Hz grid
CFD_RANGE_HZ = (3.0, 29.0)  # Hz, the CFD-identified pitching-frequency range of the sweep

# ============================================================
# Extended Stuart-Landau model: identification and integration settings
# ============================================================
URANS_AMPLITUDES = [f"{a:g}" for a in URANS_AMPLITUDES_DEG]
                        # the sweep amplitudes as strings (the classification-table keys)
TSTAR_START = 143.0     # tau, the BASE analysis window start (shifted by the discard)
TSTAR_CFD_END = 678.0   # tau, the BASE CFD-length window end (shifted by the discard)
TSTAR_END = 2818.0      # tau, the BASE extended window end (shifted by the discard)
SETTLE_RELAXATION_TIMES = 6.0  # the settling discard in amplitude-relaxation times
DT_MATCH = 2e-4         # s, the evaluation step of the tongue classification checks and
                        # fallback matches (the criterion band is far below the 5 kHz Nyquist rate)
CALIB_CASE = "A0.35_f10"  # the sideband/relaxation calibration case (the catalogue case name)
CALIB_AMPLITUDE = 0.35  # deg, the calibration case's pitching amplitude
CFD_KEY = "0.35"        # the calibration case's key in the CFD cache
F_P_CALIB = 10.0        # Hz, the calibration case's pitching frequency
RES_CASE = "A0.35_f14"  # the near-resonant case for the relaxation calibration
F_P_RES = 14.0          # Hz, the near-resonant case's pitching frequency
F1_2_INITIAL = 5.7      # 1/(s deg), fallback-box scale when the 2:1 interval is contradictory or open
F2_1_INITIAL = 14.0     # 1/(s deg), fallback-box scale when the 1:2 interval is contradictory or open
F0_1_INITIAL = 40.0     # 1/(s deg), start value of the sideband calibration (single-harmonic value)
SUB_FREQS_12 = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]  # Hz, around f_b / 2 = 7.34 Hz
SUB_FREQS_21 = [25.0, 26.0, 27.0, 28.0, 29.0]   # Hz, around 2 f_b = 29.35 Hz
NONRES_FREQS = [24.0, 25.0, 26.0, 27.0]  # Hz, the far-detuned pitching frequencies of the nonresonant diagnostic

# extrapolation sweep grids: the model is integrated beyond the CFD ranges to demonstrate the
# extrapolation capabilities (the 1:2 tongue completion around 2 f_b = 29.35 Hz, the low-frequency
# behavior, the higher amplitudes); the CFD-matched ranges are used for the CFD-comparison figures
F_P_SWEEP_START = 1.0   # Hz (0.068 f_b)
F_P_SWEEP_END = 40.0    # Hz (2.73 f_b; the 1:2 tongue center at 2 f_b = 29.35 Hz is covered)
AMPLITUDES_SWEEP = [f"{a:g}" for a in EXTENDED_AMPLITUDES_DEG]
                        # the sweep amplitudes as strings (A_p/alpha_0 = 0.05-0.40)

# ============================================================
# Single-case selections
# ============================================================
CASE_AMPLITUDE_DEG = 0.35   # deg, the catalogue amplitude of the named single-case figures
CASE_F_P = 4.0              # Hz, the f_p/f_b = 0.27 case of the catalogue
CASE_F_P_HIGH = 25.0        # Hz, the f_p/f_b = 1.70 case of the catalogue
