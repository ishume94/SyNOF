# All configuration parameters
import os
import sys

POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
# Changing BASIS selects a separate calculation dataset.
BASIS = "sto3g"

# What `python main.py` learns after the data exists.
#   "element"  : independent regression of each 2-RDM element.
#   "jklblock" : symbolic laws for the off-diagonal J/K/L blocks.
REGRESSION_MODE = "jklblock"

# Backend used to produce the reference RDMs. Each keeps its own dataset.
#   "pyscf_fci"       : exact FCI via the PySCF template.
#   "quantum_package" : CIPSI via Quantum Package, imported through TREXIO.
#   "pyscf_doci"      : DOCI (seniority zero); cumulant is zero outside J/K/L.
DATA_BACKEND = "pyscf_fci"

# DOCI orbitals: "oo" (orbital-optimised) or "hf". Requires pyscf-doci.
DOCI_ORBITALS = "oo"

# --- Quantum Package settings (used only when DATA_BACKEND="quantum_package") ---
# QP_ROOT is honored first, then $SCRATCH/qp2 and /scratch/$USER/qp2.
QUANTUM_PACKAGE_ROOT = os.path.expanduser("~/Projects/qp2")
QP_N_DET_MAX = 1_000_000
QP_PT2_MAX = 1e-8
QP_CHARGE = 0
QP_MULTIPLICITY = 1
QP_N_STATES = 1
# Loopback interface: "lo" on Linux, "lo0" on macOS.
QP_NIC = os.environ.get(
    "QP_NIC", "lo" if sys.platform.startswith("linux") else "lo0"
)
QP_RDM_TOL = 1e-8
QP_ENERGY_TOL = 1e-6
# True keeps the raw QP work directories after validation.
QP_RETAIN_RAW_WORKFILES = False

# Geometry selection
# Supported values for MOLECULE:
#   H2, LiH, He2, Be2, H4_linear, H6_linear, H8_linear, H4_rectangular,
#   H4_square_to_2H2, H4_2H2, H8_cube, H20_cube, H2O, NH3
MOLECULE = "Be2"

# Geometry-specific parameters (R is used as the bond length/scale)
# H4_rectangular: R is the short side, long side = H4_RECT_ASPECT * R.
# H4_square_to_2H2: R is the separation between H2 centers, H-H distance fixed.
# H4_2H2: R is the H-H distance in both fragments, separation fixed.
# H8_cube/H20_cube: R is the full edge length of the cube.
H4_RECT_ASPECT = 1.5
H4_SQUARE_TO_2H2_BOND = 1.4
H4_2H2_SEPARATION = 8.0

# Fit J, K and L in one PySR run against one scalar loss, with the D-condition
# as extra rows whose target is zero. False keeps three independent fits.
JKL_JOINT_LOSS = True
# Fit the inter-subspace blocks as well (True / False / "auto").
# False is the default: inter = 0 is PNOF5's independent-pair ansatz.
JKL_JOINT_INTER = False
# Force the 3-block fit where the gate allows 6; output goes to a "_zerointer" folder.
JKL_ZERO_INTER = False
# "auto" gate: threshold on max|K_pq| over inter pairs, and the occupation below
# which an orbital is too empty to count as an inter partner.
JKL_INTER_K_TOL = 1e-6
JKL_INTER_LIVE_TOL = 1e-6
# Divide each block's rows by its own mean|target| so the joint L1 measures
# relative error per block. The floor is a fraction of the largest block scale.
JKL_BLOCK_SCALE_NORM = True
JKL_BLOCK_SCALE_FLOOR = 1e-2

# --- Full-index (3- and 4-orbital) cumulant discovery ---
# Jobs are (ndistinct, pattern); pattern is None for 4-orbital, or one of
# ppqr/pqpr/pqrp/pqqr/pqrq/pqrr for 3-orbital. Keep the 3-orbital patterns
# separate: they differ in scale by ~10x.
FULL_INDEX_JOBS = [(4, None), (3, "pqpr"), (3, "ppqr"), (3, "pqrp")]
FULL_INDEX_LIVE_TOL = 1e-9
FULL_INDEX_TARGET = "signed"        # "signed" or "abs"

# Fit the correction to PNOF5 instead of the cumulant itself.
JKL_FIT_RESIDUAL = False
# Seed the initial population with PNOF5. Requires PySR >= 2.0.0a2.
JKL_SEED_PNOF5 = False
# Hold J and K at PNOF5 as literals in the template and search only L.
JKL_FREEZE_JK = False

# Extra features L_int = (pq|pq) and J_int = (pp|qq) in the NO basis.
#   False / "off"  no integrals (pure occupation functional)
#   "L"            only the L sub-expressions get them
#   "all" / True   every sub-expression gets them
JKL_INTEGRAL_FEATURES = False
# D-condition penalty: asks for J >= |K| + margin. 0.0 is inert at PNOF5.
JKL_CONSTRAINT_MARGIN = 0.0
# alpha in L = L_data + alpha*[Tr(Gamma) - N(N-1)]^2. Any positive value
# switches PySR to a full-dataset Julia loss.
JKL_TRACE_WEIGHT = 0.0
JKL_CONSTRAINT_WEIGHT = 1.0

# What the J/K/L regression fits.
#   "element"        : one row per orbital pair. Gauge dependent where
#                      occupations are degenerate.
#   "blockinvariant" : sum each pattern over degenerate blocks and fit that.
#                      Gauge invariant; reduces to "element" for singleton blocks.
JKL_TARGET = "element"
# Occupations within this relative tolerance are treated as degenerate.
JKL_BLOCK_RTOL = 1e-5

# How the 2-RDM is rebuilt from the fitted J/K/L laws for the diagnostics.
#   "pnof"   : functional prediction. Mean field + learned cumulant, analytic
#              n_p*h_p diagonal, every non-J/K/L element zero.
#   "hybrid" : reference 2-RDM outside the fitted blocks; its energy is not a
#              prediction.
JKL_RECONSTRUCTION = "pnof"

# Block-discovery artifacts are written under
# <basis-aware calculation directory>/block_discovery/.
JKL_BLOCK_OUTPUT_SUBDIR = "jkl_blocks"

# H2O: H-O-H angle in degrees (R is O-H bond length)
H2O_ANGLE_DEG = 104.5

# NH3: H-N-H angle in degrees (R is N-H bond length)
NH3_ANGLE_DEG = 107.0

# Sequential MOM: project the previous geometry's MOs as the SCF guess and track
# the natural orbitals by maximum overlap. False = independent RHF per geometry.
USE_MOM = True

# Degenerate natural orbitals are defined only up to a rotation, which leaves the
# 1-RDM alone but changes the 2-RDM. True picks a basis by Pipek-Mezey
# localisation; it is a no-op where no occupations coincide. RTOL is the relative
# tolerance for treating two occupations as degenerate.
GAUGE_FIX_DEGENERATE = True
GAUGE_DEGENERACY_RTOL = 1e-5

# 2-RDM symmetry validation tolerance (max absolute deviation)
RDM2_SYM_TOL = 1e-8

# 2-RDM positive semidefinite check tolerance (min eigenvalue >= -tol).
# Raise it in proportion to norb for larger systems; the per-geometry spectrum
# is written to sdp_spectrum_<variant>.json.
RDM2_SDP_TOL = 1e-8
# Must match the truncation applied in synof/template.py when the 2-RDM is saved.
RDM2_TRUNCATION_TOL = 1e-10

# Symbolic regression (PySR) settings
# Unary operators used in `unary_operators` for PySRRegressor
CUSTOM_OPERATORS = ["sqrt"]
# Wall-time budget passed to PySR as timeout_in_seconds
TIMEOUT_HOURS = 25
# Number of Julia worker processes
PROCS = 2

# Additional PySRRegressor options
MODEL_SELECTION = "best"
ELEMENTWISE_LOSS = "L1DistLoss()"
PROGRESS = True
UPDATE = True
VERBOSITY = 1 #0: Minimal output. 1: Default PySR output.
DENOISE = False #Use a Gaussian process to denoise the data before regression.
# None disables feature selection; an int keeps that many input features.
SELECT_K_FEATURES = None
# Zero individual target values with abs(value) < SMALL_THRESHOLD before SR.
CLEAN_SMALL = False
SMALL_THRESHOLD = 1e-4
# Skip SR entirely for outputs with abs(value) < ALL_R_THRESHOLD for every geometry.
PRUNE_ALL_R = False
ALL_R_THRESHOLD = 1e-3
PRECISION = 64

# Complexity accounting. 1 is the PySR default (a constant costs as much as a
# variable); 3 makes a fitted number cost as much as three feature references.
COMPLEXITY_OF_CONSTANTS = 3
COMPLEXITY_OF_VARIABLES = 1
# Per-operator cost, or None for uniform cost 1, e.g. {"/": 3, "sqrt": 2}.
COMPLEXITY_OF_OPERATORS = None
# False disables constant optimization: PySR may then only use numbers it
# stumbles upon, not tuned ones.
SHOULD_OPTIMIZE_CONSTANTS = True

# Mini-batching speeds up the search only: PySR still scores the hall of fame
# against the full dataset, so Pareto losses stay exact.
BATCHING = True
BATCH_SIZE = 2000

BINARY_OPERATORS = ["+", "-", "*", "/"]
MAXSIZE = 30
MAXDEPTH = 20
POPULATIONS = 200
POPULATION_SIZE = 30
NITERATIONS = 100
EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 1e-5)"
# Warmup until 2% finished
WARMUP_MAXSIZE_BY = 0.2 * 0.001

# Fixed integer seed -> reproducible run (forces serial + deterministic, ignoring PROCS).
# None uses parallel workers and is not reproducible.
RANDOM_STATE = 0
