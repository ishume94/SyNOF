# All configuration parameters
POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
BASIS = "6-31g"

# Geometry selection
# Supported values for MOLECULE:
#   H2, LiH, He2, Be2, H4_linear, H6_linear, H8_linear, H4_rect, H8_cube, H20_cube, H2O, NH3, N2
MOLECULE = "He2"

# Geometry-specific parameters (R is used as the bond length/scale)
# H4_rect: rectangle aspect ratio (long_side = H4_RECT_ASPECT * R, short_side = R)
# H8_cube/H20_cube: R is the full edge length of the cube
H4_RECT_ASPECT = 1.5

# H2O: H-O-H angle in degrees (R is O-H bond length)
H2O_ANGLE_DEG = 104.5

# NH3: H-N-H angle in degrees (R is N-H bond length)
NH3_ANGLE_DEG = 107.0

# 2-RDM symmetry validation tolerance (max absolute deviation)
RDM2_SYM_TOL = 1e-8

# 2-RDM positive semidefinite check tolerance (min eigenvalue >= -tol)
RDM2_SDP_TOL = 1e-4

# Regression target: existing elements, JKL cumulants, or JKL + non-JKL.
REGRESSION_MODE = "element"  # "element", "jkl", "jkl_nonjkl"
NONJKL_REGRESSION_MODE = "shared"  # "shared" (one law per index pattern), "element"
JKL_JOINT_LOSS = True  # False: independent block fits run in parallel.
BLOCK_JOINT_LOSS_TYPE = "Standard"  # "Standard" or "Trace_penalties"
# Trace_penalties: plain MSE + alpha*trace_error**2 + beta*max(0, -lambda_min),
# averaged over complete geometries; requires JKL_JOINT_LOSS=True.
BLOCK_TRACE_ALPHA = 1.0
BLOCK_PSD_BETA = 1.0
JKL_JOINT_INTER = False  # True, False, or "auto" (exchange-integral heuristic)
JKL_ZERO_INTER = False
JKL_INTER_K_TOL = 1e-6
JKL_INTER_LIVE_TOL = 1e-6
# Standard joint loss only: inverse mean-absolute-target weights, with a floor.
JKL_BLOCK_SCALE_NORM = True
JKL_BLOCK_SCALE_FLOOR = 1e-2
JKL_RECONSTRUCTION = "pnof"  # "pnof" or "hybrid" (reference outside fitted slots)
JKL_BLOCK_OUTPUT_SUBDIR = "jkl_blocks"
# Save loss versus search iterations and generate PNG/SVG convergence plots.
BLOCK_CONVERGENCE = True
BLOCK_CONVERGENCE_INTERVAL = 1  # Average iterations per population between snapshots.
# Block searches use these options; Trace_penalties always uses complete data.
BATCHING = True
BATCH_SIZE = 2000
COMPLEXITY_OF_VARIABLES = 1
SHOULD_OPTIMIZE_CONSTANTS = True
RANDOM_STATE = None  # Use a fixed integer (e.g. 0) for deterministic block searches.
USE_MOM = True
GAUGE_FIX_DEGENERATE = True  # Block modes only.
GAUGE_DEGENERACY_RTOL = 1e-10  # Preserve a diagonal natural-orbital 1-RDM.

# Symbolic regression (PySR) settings
# Include one- and two-electron integrals in the tracked natural-orbital basis
# as additional symbolic-regression inputs.
PASS_INTEGRALS = True
# Bias PySR toward occupation-only structures by making integral variables more
# complex than occupation combinations.
PREFER_OCCUPATIONS = True
OCCUPATION_VARIABLE_COMPLEXITY = 1
COMPLEXITY_OF_CONSTANTS = 3
INTEGRAL_VARIABLE_COMPLEXITY = 8
# Unary operators used in `unary_operators` for PySRRegressor
CUSTOM_OPERATORS = ["sqrt", "hole(x)=1-x"]
COMPLEXITY_OF_OPERATORS = {"hole": 1}
EXTRA_SYMPY_MAPPINGS = {"hole": lambda x: 1 - x}
# Wall-time budget passed to PySR as timeout_in_seconds
TIMEOUT_HOURS = 22.0
# Joint blocks with RANDOM_STATE=None: Julia worker processes.
# Independent blocks: total CPU budget, capped by available CPUs. With seed=None,
# divide workers across fits; a fixed seed uses one worker per concurrent fit.
PROCS = 192

# Additional PySRRegressor options
MODEL_SELECTION = "best"
ELEMENTWISE_LOSS = "L1DistLoss()"
PROGRESS = False
UPDATE = False
VERBOSITY = 0 #0: Minimal output. 1: Default PySR output. 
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
NITERATIONS = 10000
EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 10e-6)"
# Warmup until 2% finished
WARMUP_MAXSIZE_BY = 0.2 * 0.001
