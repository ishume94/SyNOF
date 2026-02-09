# All configuration parameters
POINTS = 100
R_MIN = 0.5
R_MAX = 5.0
BASIS = "6-31g"

# Geometry selection
# Supported values for MOLECULE:
#   H2, LiH, He2, Be2, H4_linear, H4_rect, H2O, NH3
MOLECULE = "He2"

# Geometry-specific parameters (R is used as the bond length/scale)
# H4_rect: rectangle aspect ratio (long_side = H4_RECT_ASPECT * R, short_side = R)
H4_RECT_ASPECT = 1.5

# H2O: H-O-H angle in degrees (R is O-H bond length)
H2O_ANGLE_DEG = 104.5

# NH3: H-N-H angle in degrees (R is N-H bond length)
NH3_ANGLE_DEG = 107.0

# 2-RDM symmetry validation tolerance (max absolute deviation)
RDM2_SYM_TOL = 1e-8

# 2-RDM positive semidefinite check tolerance (min eigenvalue >= -tol)
RDM2_SDP_TOL = 1e-8

