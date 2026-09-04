# All configuration parameters
import os
import sys

POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
# Changing BASIS automatically selects a separate calculation dataset.
BASIS = "STO-3G"

# What `python main.py` learns after the data exists.
#   "element"  : historical independent regression of each 2-RDM element.
#   "jklblock" : symbolic discovery of the off-diagonal J/K/L block laws
#                (intra/inter subspace laws from mutual-information pairing).
REGRESSION_MODE = "jklblock"

# Electronic-structure data backend used to produce the reference RDMs.
#   "pyscf_fci"       : exact FCI via the PySCF template (historical layout).
#   "quantum_package" : CIPSI via Quantum Package, imported through TREXIO.
# Existing PySCF-FCI folders are preserved; each backend keeps its own dataset.
DATA_BACKEND = "pyscf_fci"

# --- Quantum Package settings (used only when DATA_BACKEND="quantum_package") ---
# Portable workstation fallback.  The resolver first honors QP_ROOT, then
# automatically checks $SCRATCH/qp2 and /scratch/$USER/qp2 on a cluster.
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
#   H2, LiH, He2, Be2, H4_linear, H6_linear, H8_linear,H4_rectangular, H4_square_to_2H2, H4_2H2,H8_cube, H20_cube, H2O, NH3
MOLECULE = "H4_linear"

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

# How the 2-RDM is rebuilt from the fitted J/K/L laws for the diagnostics.
#   "pnof"   : functional prediction. Mean field + learned cumulant, analytic
#              n_p*h_p diagonal, and EVERY non-J/K/L element set to zero (the
#              PNOF ansatz -- exact for two electrons, an approximation beyond).
#              The reported energy uses no reference 2-RDM values.
#   "hybrid" : reference 2-RDM everywhere except the fitted blocks. Isolates the
#              block laws for diagnosis; its energy is NOT a prediction.
JKL_RECONSTRUCTION = "pnof"

# Symbolic J/K/L block-discovery artifacts are written below
# <basis-aware calculation directory>/block_discovery/.
JKL_BLOCK_OUTPUT_SUBDIR = "jkl_blocks"

# H2O: H-O-H angle in degrees (R is O-H bond length)
H2O_ANGLE_DEG = 104.5

# NH3: H-N-H angle in degrees (R is N-H bond length)
NH3_ANGLE_DEG = 107.0

# Sequential MOM: project the previous geometry's MOs as the SCF guess and track
# the natural orbitals by maximum overlap. False = every geometry is an
# independent RHF with NOs in the raw eigh order.
USE_MOM = False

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

# --- Complexity accounting: how hard it is to "buy" a fitted number ---
# Every node costs complexity, and PySR keeps the best expression at each total.
# Raising the cost of a constant makes numerically tuned laws lose to laws built
# from the features, e.g. -2*n_p*n_q is preferred over n_p*n_q/(-0.50000475),
# and expressions carrying five or six tuned constants become unaffordable.
# 1 is the PySR default (a constant is as cheap as a variable); 3 makes a
# constant cost as much as three feature references.
COMPLEXITY_OF_CONSTANTS = 3
COMPLEXITY_OF_VARIABLES = 1
# Per-operator cost, or None for uniform cost 1. Division is what produces most
# of the unreadable forms (poles, huge cancelling coefficients), so penalizing
# it is the usual next step, e.g. {"/": 3, "sqrt": 2}.
COMPLEXITY_OF_OPERATORS = None
# False disables constant optimization entirely: PySR may then only use numbers
# it stumbles upon, not tuned ones. Blunt, but the strongest possible penalty.
SHOULD_OPTIMIZE_CONSTANTS = True

BINARY_OPERATORS = ["+", "-", "*", "/"]
MAXSIZE = 30 
MAXDEPTH = 20
POPULATIONS = 200
POPULATION_SIZE = 30
NITERATIONS = 1000
EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 1e-6)"
# Warmup until 2% finished
WARMUP_MAXSIZE_BY = 0.2 * 0.001

# Fixed integer seed -> reproducible run (forces serial + deterministic, ignoring PROCS).
# None uses parallel workers and is not reproducible.
RANDOM_STATE = 0
