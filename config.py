# All configuration parameters
POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
BASIS = "sto-3g"

# Geometry selection
# Supported values for MOLECULE:
#   H2, LiH, He2, Be2, H4_linear, H6_linear, H8_linear, H4_rect, H8_cube, H20_cube, H2O, NH3
MOLECULE = "H4_linear"

# Geometry-specific parameters (R is used as the bond length/scale)
# H4_rect: rectangle aspect ratio (long_side = H4_RECT_ASPECT * R, short_side = R)
# H8_cube/H20_cube: R is the full edge length of the cube
H4_RECT_ASPECT = 1.5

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
TIMEOUT_HOURS = 0.5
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
NITERATIONS = 2
EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 10e-6)"
# Warmup until 2% finished
WARMUP_MAXSIZE_BY = 0.2 * 0.001

# Fixed integer seed -> reproducible run (forces serial + deterministic, ignoring PROCS).
# None uses parallel workers and is not reproducible.
RANDOM_STATE = 0

SAVE_TRAJECTORY = False
# 2-RDM elements (p,q,r,s) to log trajectories for.
TRAJECTORY_ELEMENTS = [(2, 1, 2, 1), (1, 3, 1, 3), (3, 1, 3, 1), (1, 2, 1, 2)]

# PNOF5 block regression (recover_pnof5_blocks.py).
# Geminal pairing as a list of subspaces, e.g. [[0, 1], [2, 3]]. This is the
# ansatz (target-independent); same_pair/sgn are built from it, never from the
# 2-RDM. None is allowed only for single-geminal systems (e.g. H2), where every
# orbital shares one subspace; multi-geminal molecules must set it explicitly.
PNOF_PAIRS = None

# Pooled block regression (recover_pnof5_blocks.py --pool): concatenate the
# block rows of every molecule below and fit ONE law per block/subset, so the
# result is a functional rather than a per-system fit. Maps each molecule to its
# own PNOF_PAIRS (None = single geminal); data must already exist under the
# matching <mol>_calculations/ directory. Output: pooled_calculations/.
POOL_MOLECULES = {
    "H2": None,
    "He2": [[0, 3], [1, 2]],
    "H4_linear": [[7, 4], [6, 5]],
}
