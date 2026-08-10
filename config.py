# All configuration parameters
POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
BASIS = "STO-3G"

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

# Full-index H2 cumulant rediscovery
#
# This is one unrestricted scalar PySR tree over indexed occupations, holes,
# signed natural amplitudes, individual orbital phase roles, and the six
# primitive Kronecker deltas.  The optional Coulomb mode appends three
# normalized NO-integral crossings after the original 22 inputs; it does not
# replace or reorder any occupation/index feature.  The remaining PySR
# controls (timeout, populations, iterations, precision, etc.) come from the
# general settings above.  Keep the Coulomb experiment separate from the
# occupation-only A/B result.
FULL_INDEX_OUTPUT_SUBDIR = "full_index_cumulant_holes_cp_coulomb"
# "none" keeps the original 22 inputs.  "self_coulomb" (recommended) adds
# dimensionless crossings normalized by orbital self-Coulomb integrals.
# "transition_cosine" instead uses Coulomb-metric transition-density cosines.
FULL_INDEX_COULOMB_DESCRIPTOR_MODE = "self_coulomb"
FULL_INDEX_COULOMB_DENOMINATOR_FLOOR = 1e-14
FULL_INDEX_TEST_FRACTION = 0.2
FULL_INDEX_ROLE_THRESHOLD = 1.0
FULL_INDEX_MAXSIZE = 40
FULL_INDEX_MODEL_SELECTION = "accuracy"
FULL_INDEX_ELEMENTWISE_LOSS = "L2DistLoss()"
FULL_INDEX_EARLY_STOP_CONDITION = "f(loss, complexity) = (loss < 1e-15)"
FULL_INDEX_BINARY_OPERATORS = ["+", "-", "*"]
FULL_INDEX_UNARY_OPERATORS = ["sqrt"]
FULL_INDEX_WEIGHTING = "context_relative_l2"
# Build discrete contexts from the six primitive deltas and four individual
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
# 1e-15 early stop are still evaluated on all training rows.  A 4096-row batch
# gives broad coverage of the discrete delta/role contexts each cycle; PySR's
# default batch of 50 is too small for this weighted problem.
FULL_INDEX_BATCHING = True
FULL_INDEX_BATCH_SIZE = 4096
