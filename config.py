# All configuration parameters
import os
import sys


POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
# Changing BASIS automatically selects a separate calculation dataset. Existing
BASIS = "cc-pVDZ"

# When disabled, ``main.py`` retains the historical elementwise 2-RDM path.
CUMULANT = True

# Electronic-structure data backend. Existing PySCF-FCI folders are preserved.
DATA_BACKEND = "quantum_package"

# Portable per-user default: /Users/<user>/Projects/qp2 on macOS and
# /home/<user>/Projects/qp2 on Linux.  A runtime QP_ROOT environment variable
# still takes precedence when Quantum Package is installed somewhere else.
QUANTUM_PACKAGE_ROOT = os.path.expanduser("~/Projects/qp2")
QP_N_DET_MAX = 1_000_000
QP_PT2_MAX = 1e-8
QP_CHARGE = 0
QP_MULTIPLICITY = 1
QP_N_STATES = 1
# Linux names its loopback interface ``lo``; macOS uses ``lo0``.
QP_NIC = os.environ.get(
    "QP_NIC", "lo" if sys.platform.startswith("linux") else "lo0"
)
QP_RDM_TOL = 1e-8
QP_ENERGY_TOL = 1e-6
# Quantum Package needs its EZFIO/TREXIO directories while it is running, but
# SyNOF no longer needs them after the canonical arrays and energy have passed
# all validation checks.  False keeps a compact, portable dataset; True keeps
# the raw QP work directories for solver-level debugging/restarts.
QP_RETAIN_RAW_WORKFILES = False

# Geometry selection
# Supported values for MOLECULE:
#   H2, LiH, He2, Be2, H4_linear, H6_linear, H8_linear,
#   H4_rectangular, H4_square_to_2H2, H4_2H2,
#   H8_cube, H20_cube, H2O, NH3
MOLECULE = "H2"

# Geometry-specific parameters (R is used as the bond length/scale)
# H4_rectangular: original fixed-aspect path. R is the short side and the long
# side is H4_RECT_ASPECT * R.
#
# H4_square_to_2H2: R is the separation between H2 centers, while the
# intrafragment H-H distance stays fixed. Set R_MIN equal to
# H4_SQUARE_TO_2H2_BOND to start from a square and take R_MAX large to approach
# H2 + H2.
#
# H4_2H2: functional-identification path. R is the H-H distance in both
# fragments, while their center-to-center separation stays large and fixed.
# H8_cube/H20_cube: R is the full edge length of the cube
H4_RECT_ASPECT = 1.5
H4_SQUARE_TO_2H2_BOND = 1.4
H4_2H2_SEPARATION = 8.0
# Freeze square-to-2H2 subspaces from the most separated tail of the scan,
# where the two H2 fragments define the intended independent pairs.
H4_SQUARE_TO_2H2_PAIRING_TAIL_FRACTION = 0.25

# H2O: H-O-H angle in degrees (R is O-H bond length)
H2O_ANGLE_DEG = 104.5

# NH3: H-N-H angle in degrees (R is N-H bond length)
NH3_ANGLE_DEG = 107.0

# Sequential MOM: project the previous geometry's MOs as the SCF guess and track
# the natural orbitals by maximum overlap. False = every geometry is an
# independent RHF with NOs in the raw eigh order.
USE_MOM = True

# 2-RDM symmetry validation tolerance (max absolute deviation)
RDM2_SYM_TOL = 1e-8

# 2-RDM positive semidefinite check tolerance (min eigenvalue >= -tol)
RDM2_SDP_TOL = 1e-4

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
BINARY_OPERATORS = ["+", "-", "*", "/"]
MAXSIZE = 30 
MAXDEPTH = 20
POPULATIONS = 200
POPULATION_SIZE = 30
NITERATIONS = 1000
EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 1e-6)"
# Warmup until 2% finished
WARMUP_MAXSIZE_BY = 0.02

# Fixed integer seed -> reproducible run (forces serial + deterministic, ignoring PROCS).
# None uses parallel workers and is not reproducible.
RANDOM_STATE = 0

# Full-index cumulant rediscovery
#
# This is one scalar PySR tree over every ordered indexed cumulant row, using
# occupations, holes, signed natural amplitudes, individual orbital phase roles,
# and the six primitive Kronecker deltas.
FULL_INDEX_OUTPUT_SUBDIR = "full_index_cumulant_holes_cp"
FULL_INDEX_ROLE_THRESHOLD = 1.0
FULL_INDEX_MAXSIZE = 40
FULL_INDEX_MODEL_SELECTION = "best"
FULL_INDEX_ELEMENTWISE_LOSS = "L2DistLoss()"
FULL_INDEX_EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 1e-9)"
FULL_INDEX_BINARY_OPERATORS = ["+", "-", "*"]
FULL_INDEX_UNARY_OPERATORS = ["sqrt"]
# Mean squared error over every ordered tensor element.  The other available
# modes are "context_relative_l2", "context_support_balanced", and
# "topology_balanced".
FULL_INDEX_WEIGHTING = "global_mse"

# The settings below are retained for an explicit context_relative_l2 run.
# That mode builds discrete contexts from the six primitive deltas and four individual
# orbital roles.  Mix 40% zero-context relative error with 60% active-context
# relative error.  Each active context c contributes
# MSE_c/max(RMS_c,floor)^2.  No J/K/L labels or assembled masks enter the
# weights.
FULL_INDEX_RELATIVE_ZERO_LOSS_MIX = 0.40
FULL_INDEX_WEIGHT_ZERO_RMS_RELATIVE = 1e-8
FULL_INDEX_WEIGHT_RMS_FLOOR_RELATIVE = 0.02
# Legacy context_support_balanced settings, retained so its saved experiment
# remains reproducible by changing only FULL_INDEX_WEIGHTING.
FULL_INDEX_WEIGHT_ZERO_CONTEXT_MASS = 0.40
FULL_INDEX_WEIGHT_ACTIVE_BOOST_MIX = 0.50
FULL_INDEX_WEIGHT_MAX_BOOST = 10.0
# Keep the exact one-constant law cheap while discouraging fitted-constant
# shortcuts like the previous 6-31G expression.
FULL_INDEX_COMPLEXITY_OF_CONSTANTS = 4
# Spend the first 10% of the search growing the allowed tree size.
FULL_INDEX_WARMUP_MAXSIZE_BY = 0.10
FULL_INDEX_RANDOM_STATE = 0
# Native PySR batches drive evolution, while Hall-of-Fame selection and the
# configured early stop are still evaluated on all training rows. A 4096-row batch
# gives effectively certain coverage of all 51 H2/6-31G contexts each cycle;
# PySR's default batch of 50 is far too small for this weighted problem.
FULL_INDEX_BATCHING = True
FULL_INDEX_BATCH_SIZE = 4096

# Joint off-diagonal J/K/|L| discovery using primitive Kronecker deltas.
# J and K retain their signed cumulants; L is fitted as an unsigned magnitude.
# All PySR search controls are inherited from FULL_INDEX_* above.
# pair_context_relative_l2 
JKL_DELTA_OUTPUT_SUBDIR = "jkl_delta_blocks_absolute_L"
JKL_DELTA_WEIGHTING = "global_mse"
JKL_DELTA_RMS_FLOOR_RELATIVE = 0.02
JKL_DELTA_SNAP_TOLERANCE = 1e-6
