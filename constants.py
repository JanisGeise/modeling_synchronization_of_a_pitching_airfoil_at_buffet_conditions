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
CFD_NO_PADDING_NAME = "spectra_cfd_no_zero_padding.npz"
LINEAR_ODE_CACHE_NAME = "spectra_model_linear_ode_A0.350_scaled.npz"
COEFF_CSV_SUBPATH = join("synchronization_analysis_3_stuart_landau_single_harmonic",
                         "identified_coefficients.csv")

# ============================================================
# Operating point
# ============================================================
U_INF = 242.16629       # m/s
CHORD = 1.0             # m
ALPHA0_DEG = 3.5        # deg, the static incidence of the unpitched reference case
F_B = 14.675            # Hz, the buffet frequency as used by the deployed model scripts;
                        # the documented campaign value is 14.67493 - the authoritative
                        # precision is an owner decision for the model pass (the baseline
                        # figures were rendered with 14.675)
DT = 1e-6               # s, the sampling step of the interpolated records

# ============================================================
# Analysis settings
# ============================================================
TAU_START = 150.0       # tau, the 32-cycle URANS analysis window start
TAU_END = 678.0         # tau, nominal window end (the record ends at tau = 678.09)
DECIMATION = 200        # the locking-classification decimation (5 kHz)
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
EXTENDED_COEFF_CSV_SUBPATH = join("synchronization_analysis_4_stuart_landau_extended",
                                  "s_growth_study", "identified_coefficients.csv")

# ============================================================
# Catalogue grids
# ============================================================
URANS_AMPLITUDES_DEG = (0.175, 0.35, 0.525, 0.7, 0.875)
EXTENDED_AMPLITUDES_DEG = URANS_AMPLITUDES_DEG + (1.05, 1.225, 1.4)
URANS_FREQUENCIES_HZ = tuple(range(3, 30))  # 3-29 Hz, 1 Hz grid
CFD_RANGE_HZ = (3.0, 29.0)  # Hz, the CFD-identified pitching-frequency range of the sweep

# ============================================================
# Single-case selections
# ============================================================
CASE_AMPLITUDE_DEG = 0.35   # deg, the catalogue amplitude of the named single-case figures
CASE_F_P = 4.0              # Hz, the f_p/f_b = 0.27 case of the catalogue
