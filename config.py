# All configuration parameters
import os
import sys

POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
# Changing BASIS automatically selects a separate calculation dataset.
BASIS = "sto3g"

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
MOLECULE = "Be2"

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

# What the J/K/L regression fits.
#   "element"        : one row per orbital pair (the historical target). Correct
#                      where occupations are non-degenerate. Where they are
#                      degenerate the individual 2-RDM element is not well
#                      defined -- any rotation inside that eigenspace changes it
#                      while leaving the 1-RDM alone -- so the law it learns is
#                      gauge dependent. On H4_2H2 it converges to PNOF5/2 with
#                      spurious inter-geminal terms rather than PNOF5.
#   "blockinvariant" : sum each pattern over pairs of degenerate blocks and fit
#                      that. The sum is gauge invariant; with singleton blocks it
#                      reduces EXACTLY to "element", so it is a strict
#                      generalisation, not an alternative. Recovers PNOF5 on
#                      H4_2H2 from the raw data with no gauge fixing.
# Fit J, K and L in ONE PySR run against ONE scalar loss, with the D-condition
# added as extra rows whose target is zero. Only possible jointly: J >= |K| is a
# property of the 2x2 sector the two blocks share, so a loss that sees one block
# at a time is structurally blind to it. False keeps three independent fits.
JKL_JOINT_LOSS = True
# Stack the inter-subspace blocks into the same joint dataset, each with its own
# sub-expression and its own D-condition rows. PNOF5 predicts inter = 0, so this
# is where its error lives -- and without it the constraint never sees those
# pairs. Self-limiting: a single-geminal system (H2) has no inter pairs at all,
# and separated fragments (H4_2H2) have an inter target of ~1e-7, so the learned
# inter law goes to zero on its own.
# True / False / "auto". "auto" decides from the generated data: the
# inter-geminal cumulant reaches the energy only through the exchange integral
# K_pq between orbitals in different subspaces, so if the geminals do not
# overlap the inter blocks cannot contribute whatever the 2-RDM says. Measured
# on gauge-fixed NOs this separates by ten orders of magnitude (H4_2H2 at 8 A:
# 8e-12; LiH: 1.8e-02), so JKL_INTER_K_TOL is a gate, not a tuned parameter.
# A single-geminal system (H2) has no inter pairs at all and is decided
# structurally, without touching an integral.
JKL_JOINT_INTER = "auto"
# Run the 3-block fit even where the gate says 6 is available, i.e. hold the
# inter cumulant at PNOF5's zero on purpose. Output goes to a "_zerointer"
# folder so it sits beside the 6-block run instead of overwriting it.
# Worth doing: on LiH the 6-block fit is 0.047 mHa WORSE than zeroing the
# inter blocks, at every one of 100 geometries.
JKL_ZERO_INTER = False
# Gate threshold on max|K_pq| over inter pairs, and the occupation below which
# an orbital is too empty to count as a live inter partner.
JKL_INTER_K_TOL = 1e-6
JKL_INTER_LIVE_TOL = 1e-6
# Divide each block's rows by its own mean|target| so the joint L1 measures
# RELATIVE error per block. Without it the loss is dominated by whichever block
# has the largest target (on LiH, J's is ~27x L's), and the search re-derives
# laws we already know instead of working on the ones in question. The floor is
# a fraction of the largest block scale: it keeps a numerically-zero block
# (H4_2H2 inter, ~1e-7) from having its noise amplified into the dominant term.
JKL_BLOCK_SCALE_NORM = True
JKL_BLOCK_SCALE_FLOOR = 1e-2

# --- Full-index (3- and 4-orbital) cumulant discovery -----------------------
# Slots an APSG/PNOF ansatz has no room for. Share of ||Delta||^2 measured
# 2026-09-14: 0.0001% (H4_2H2), 0.024% (LiH), 46.6% (H4_linear). Every
# learnability test so far is negative -- 4-orbital k-NN R^2 is negative with
# occupations AND integrals, and pqpr admits no closed form -- so expect this to
# confirm a negative result rather than find a law.
# Jobs are (ndistinct, pattern); pattern is None for 4-orbital, or one of
# ppqr/pqpr/pqrp/pqqr/pqrq/pqrr for 3-orbital. Keep the 3-orbital patterns
# SEPARATE: they differ in scale by ~10x and pooling them inflates any estimate.
FULL_INDEX_JOBS = [(4, None), (3, "pqpr"), (3, "ppqr"), (3, "pqrp")]
FULL_INDEX_LIVE_TOL = 1e-9
FULL_INDEX_TARGET = "signed"        # "signed" or "abs"
# Weight on the constraint rows. A satisfied constraint contributes exactly 0,
# so this only bites when a candidate actually violates positivity.
# Margin on the D-condition: the penalty asks for J >= |K| + margin, not
# J >= |K|. 0.0 reproduces the previous behaviour, which is INERT -- PNOF5
# saturates the boundary (pred_JK_min_eig = 0.0 exactly at all 100 LiH
# geometries; full-matrix lambda_min = -1.3e-15 against FCI's own 2.1e-08
# floor), so ReLU(-lambda_min) is zero at the solution and the weight has
# nothing to push against. A positive margin is what makes the constraint bind.
# Fit the CORRECTION to PNOF5 rather than the cumulant itself: the target
# becomes Delta - PNOF5(n_p, n_q). Answers "how much can the search improve on
# PNOF5" directly -- a returned 0 means PNOF5 is optimal inside the search space,
# and anything else IS the improvement. Reconstruction adds PNOF5 back.
# Self-limiting: on H2 and H4_2H2 the residual target is numerically zero
# (PNOF5 is exact there), so no correction can be learned and those results
# cannot be broken. On LiH the residual is real: mean|y| drops 2.70e-02 ->
# 1.43e-05 (J), 1.35e-02 -> 6.86e-06 (K), 3.80e-02 -> 9.81e-04 (L).
JKL_FIT_RESIDUAL = False
# Seed the initial population with PNOF5 instead of starting cold. Requires
# PySR >= 2.0.0a2 (the `guesses` constructor argument); on 1.5.x the signature
# guard drops it and prints a WARNING, so it is a silent no-op there.
# Note this answers a DIFFERENT question from JKL_FIT_RESIDUAL: seeding shows
# whether anything on the Pareto front beats PNOF5 (good for bounding the
# improvement), while the residual rescales the loss so the correction is the
# whole signal (good for finding it). PySR already reaches PNOF5 unaided on
# H2, H4_2H2 and LiH, so seeding does not make the search easier -- it makes
# the comparison against PNOF5 explicit.
JKL_SEED_PNOF5 = False

# Hold J and K at PNOF5 (-2 n_p n_q and n_p n_q) as LITERALS inside the template
# and search only the L channels. Justified by the channel decomposition: J and
# K are already fitted to 0.05% relative error and contribute ~1% of the loss
# under any weighting, so their search budget is wasted, while L sits at 2.58%
# and is the only channel where the geminal structure is still being tested.
# Their data rows and the D-condition rows STAY in the joint loss, so the
# reported loss remains comparable and |fL| <= sqrt(n_p n_q) still binds on L.
# Honest caveat: with J and K frozen at PNOF5 the J >= |K| half of the
# D-condition becomes identically zero (PNOF5 saturates it), so the only live
# constraint is the one on L -- the "joint" coupling buys nothing extra here.
# Second caveat: the frozen J/K rows contribute a CONSTANT loss offset, which
# can stop EARLY_STOP_CONDITION (loss < 1e-5) from ever triggering.
JKL_FREEZE_JK = False

# Extra features L_int = (pq|pq) and J_int = (pp|qq) in the NO basis.
#   False / "off"  no integrals (pure occupation functional)
#   "L"            only the L sub-expressions get them
#   "all" / True   every sub-expression gets them
# Measured on the LiH L-intra residual with pair-blocked k-NN, these are the
# only features found to add information: n_p,n_q alone 0.516 -> +(pq|pq) 0.614
# -> +both 0.745, while more occupations LOWER it (subspace sum 0.447, other
# occupations 0.449) and R gives 0.487. Caveat: no natural closed form in them
# captured any of it (ten candidates, all <= 0.13% gain, coefficients ~1e-3).
# This makes the result orbital-dependent rather than a pure occupation
# functional -- the same move NOF-MP2 makes, a different object from PNOF5.
# Costs an norb^4 integral transform per geometry, hence opt-in.
# TEST ORDER: turn it on for H2 and H4_2H2 first. PNOF5 is EXACT there, so the
# integrals must NOT change the recovered laws; if they do, the extra freedom
# is interfering rather than helping and LiH results would not be trustworthy.
JKL_INTEGRAL_FEATURES = False
JKL_CONSTRAINT_MARGIN = 0.0
# alpha in the paper's Eq. 19, L = L_data + alpha*[Tr(Gamma) - N(N-1)]^2.
# 0.0 keeps the elementwise loss untouched (bit-identical to before); any
# positive value switches PySR to a full-dataset Julia loss, because the trace
# is a sum ACROSS rows that an elementwise loss cannot express.
# Safe by construction: measured PNOF5 trace deviation is 1.8e-15 (H2) and
# 5.9e-14 (H4_2H2) -- machine zero, so the term is inert exactly where PNOF5 is
# exact -- against 8.6e-07 on LiH, where PNOF5 is not. The fitted 6-block inter
# law is far worse still at 1.3e-03, which this term penalises.
# Note only ~57% of the reconstruction's trace error is reachable: the rest sits
# in the analytic diagonal, which is not fitted.
JKL_TRACE_WEIGHT = 0.0
JKL_CONSTRAINT_WEIGHT = 1.0

JKL_TARGET = "element"
# Occupations within this relative tolerance are treated as degenerate. Below
# the smallest accidental near-degeneracy and above the largest symmetry-enforced
# one; 1e-5 is the only value tested safe on H2, H4_2H2 and H4_linear.
JKL_BLOCK_RTOL = 1e-5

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
USE_MOM = True

# Degenerate natural orbitals are defined only up to a unitary rotation, which
# leaves the 1-RDM alone but changes the 2-RDM. True picks a basis by
# Pipek-Mezey localisation so the stored 2-RDM is well defined; it is a no-op
# wherever no occupations coincide, so H2 and H4_linear are untouched.
# Without it, H4_2H2 elements are PNOF5/2 with the other half in the pairs the
# ansatz calls inter, and the reconstructed energy is off by ~350 mHa.
# RTOL must sit BELOW the smallest accidental near-degeneracy and ABOVE the
# largest symmetry-enforced one; 1e-5 is the only value tested safe on H2,
# H4_2H2 and H4_linear in every basis on disk.
GAUGE_FIX_DEGENERATE = True
GAUGE_DEGENERACY_RTOL = 1e-5

# 2-RDM symmetry validation tolerance (max absolute deviation)
RDM2_SYM_TOL = 1e-8

# 2-RDM positive semidefinite check tolerance (min eigenvalue >= -tol).
# GROUNDED, not guessed. The 2-RDM is truncated at RDM2_TRUNCATION_TOL when it
# is written, and that truncation -- not FCI convergence -- sets the floor of the
# D-condition spectrum: a perturbation of size d with ~norb nonzeros per row
# shifts eigenvalues by at most ~norb*d. Measured on the EXACT FCI 2-RDM, which
# is N-representable by construction so every negative value is numerical:
#     norb= 2 (H2/sto3g)        min eig -5.7e-16   (1.3 x machine epsilon)
#     norb= 4 (H4_2H2/sto3g)    min eig -7.9e-16
#     norb= 8 (H4_linear/631g)  min eig -5.4e-10
#     norb=20 (H4_2H2/ccpvdz)   min eig -1.2e-09   vs bound norb*1e-10 = 2.0e-09
# 1e-8 is ~10x the worst observed floor and covers norb up to ~20. Raise it in
# proportion to norb for larger systems. The per-geometry spectrum is written to
# sdp_spectrum_<variant>.json so the actual margin can be inspected rather than
# trusted.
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

# Mini-batching speeds up the search only: PySR still scores against the full
# dataset for the hall of fame, so Pareto losses and MODEL_SELECTION stay exact.
# Installed PySR 1.5.10 takes a bool (default False) and batch_size int
# (default 50); "auto" here means "omit the flag and let PySR decide".
BATCHING = True
# 2000 of ~68k rows for LiH/cc-pVDZ. 50 (the PySR default) is far too small
# here: the per-block weights span 37 to 2633, so a 50-row draw is often
# dominated by whichever block lands in it.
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
