"""Generate an R-scan of .xyz geometries for the Quantum Package (qp2) bridge.

Standalone: depends only on numpy, so the whole qp_bridge/ folder runs without a
synof install. The geometry generator and defaults below are a faithful copy of
SyNOF's, so the QP scan uses the same molecule/basis/R grid; edit the CONFIG
block or pass --mol/--basis/... to change them. Writes standard XYZ files
(Angstrom) plus a manifest, under qp_bridge/<mol>_qp/. The supported way to run
the scan itself is the TREXIO route: DATA_BACKEND = "quantum_package" in
config.py, driven by generate_quantum_package_data.py.

Usage:
  python qp_bridge/make_xyz.py                    # uses the CONFIG defaults
  python qp_bridge/make_xyz.py --mol H4_linear --basis 6-31g
  python qp_bridge/make_xyz.py --mol He2 --points 100 --rmin 0.5 --rmax 5.0
"""
import os
import re
import argparse
from collections import Counter
from math import cos, sin, radians, sqrt


def _linspace(a, b, n):
    if n <= 1:
        return [a]
    step = (b - a) / (n - 1)
    return [a + step * i for i in range(n)]

# ---- CONFIG (mirrors synof/config.py; override on the command line) ----------
MOLECULE = "H4_linear"
BASIS = "6-31g"
R_MIN = 0.5
R_MAX = 5.0
POINTS = 100
H4_RECT_ASPECT = 1.5
H2O_ANGLE_DEG = 104.5
NH3_ANGLE_DEG = 107.0
# -----------------------------------------------------------------------------


def generate_atom_geometry(R, molecule):
    """Atom geometry string for `molecule` at scale/bond-length R (Angstrom).
    Faithful copy of synof.template.generate_atom_geometry."""
    mol = molecule.strip()

    def _linear_h_chain(n_atoms, spacing):
        center = 0.5 * (n_atoms - 1)
        points = [(0.0, 0.0, (i - center) * spacing) for i in range(n_atoms)]
        return "\n".join(f"H  {x:.6f}  {y:.6f}  {z:.6f}" for x, y, z in points)

    def _h_cube_vertices(edge_length):
        half = 0.5 * edge_length
        return [
            (sx * half, sy * half, sz * half)
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
        ]

    def _format_h_points(points):
        return "\n".join(f"H  {x:.6f}  {y:.6f}  {z:.6f}" for x, y, z in points)

    if mol == "H2":
        return f"H  0.000000  0.000000  0.000000\nH  0.000000  0.000000  {R}"

    if mol == "LiH":
        return f"Li  0.000000  0.000000  0.000000\nH   0.000000  0.000000  {R}"

    if mol == "He2":
        return f"He  0.000000  0.000000  0.000000\nHe  0.000000  0.000000  {R}"

    if mol == "Be2":
        return f"Be  0.000000  0.000000  0.000000\nBe  0.000000  0.000000  {R}"

    if mol in {"H4_linear", "H4_linear_arrangement", "H4l"}:
        return _linear_h_chain(4, R)

    if mol in {"H6_linear", "H6_linear_arrangement", "H6l"}:
        return _linear_h_chain(6, R)

    if mol in {"H8_linear", "H8_linear_arrangement", "H8l"}:
        return _linear_h_chain(8, R)

    if mol in {"H4_rect", "H4_rectangular", "H4_rectangle", "H4r"}:
        short = R
        long = H4_RECT_ASPECT * R
        x = 0.5 * short
        z = 0.5 * long
        return (f"H  {-x}  0.000000  {-z}\nH  {x}  0.000000  {-z}\n"
                f"H  {-x}  0.000000  {z}\nH  {x}  0.000000  {z}")

    if mol in {"H8_cube", "H8c"}:
        return _format_h_points(_h_cube_vertices(R))

    if mol in {"H20_cube", "H20c"}:
        half = 0.5 * R
        corners = _h_cube_vertices(R)
        edge_centers = []
        for zero_axis in (0, 1, 2):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    point = [0.0, 0.0, 0.0]
                    nonzero_axes = [a for a in (0, 1, 2) if a != zero_axis]
                    point[nonzero_axes[0]] = s1 * half
                    point[nonzero_axes[1]] = s2 * half
                    edge_centers.append(tuple(point))
        return _format_h_points(corners + edge_centers)

    if mol == "H2O":
        theta = radians(H2O_ANGLE_DEG)
        x = R * sin(theta / 2.0)
        z = R * cos(theta / 2.0)
        return (f"O  0.000000  0.000000  0.000000\n"
                f"H  {x}  0.000000  {z}\nH  {-x}  0.000000  {z}")

    if mol == "NH3":
        theta = radians(NH3_ANGLE_DEG)
        cos2_alpha = max(0.0, min(1.0, (cos(theta) + 0.5) / 1.5))
        cos_alpha = sqrt(cos2_alpha)
        sin_alpha = sqrt(max(0.0, 1.0 - cos2_alpha))
        z = R * cos_alpha
        r_xy = R * sin_alpha
        return (f"N  0.000000  0.000000  0.000000\n"
                f"H  {r_xy}  0.000000  {z}\n"
                f"H  {-0.5*r_xy}  {0.866025403784}  {z}\n"
                f"H  {-0.5*r_xy}  {-0.866025403784}  {z}")

    raise ValueError(
        f"Unsupported molecule '{mol}'. Choose from: H2, LiH, He2, Be2, "
        "H4_linear, H6_linear, H8_linear, H4_rect, H8_cube, H20_cube, H2O, NH3."
    )


def get_molecule_name_from_geometry(geometry_string):
    """Element-count name (e.g. 'H4', 'He2', 'H2O'). Copy of synof.utils'."""
    elements = re.findall(r'^\s*([A-Z][a-z]?)\s+', geometry_string, re.MULTILINE)
    if not elements:
        return "Unknown"
    counts = Counter(elements)
    name = ""
    for element in sorted(counts):
        name += element + (str(counts[element]) if counts[element] > 1 else "")
    return "LiH" if name == "HLi" else name


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mol", default=MOLECULE, help=f"molecule (default {MOLECULE})")
    ap.add_argument("--basis", default=BASIS, help=f"basis (default {BASIS})")
    ap.add_argument("--points", type=int, default=POINTS)
    ap.add_argument("--rmin", type=float, default=R_MIN)
    ap.add_argument("--rmax", type=float, default=R_MAX)
    args = ap.parse_args()

    R_vals = _linspace(args.rmin, args.rmax, args.points)
    mol = get_molecule_name_from_geometry(generate_atom_geometry(float(R_vals[0]), args.mol))
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{mol}_qp")
    geodir = os.path.join(base, "geoms")
    os.makedirs(geodir, exist_ok=True)

    manifest = os.path.join(base, "manifest.txt")
    with open(manifest, "w") as mf:
        mf.write(f"# molecule {mol}\n")
        mf.write(f"# basis {args.basis}\n")
        for R in R_vals:
            lines = [ln for ln in generate_atom_geometry(float(R), args.mol).strip().splitlines()
                     if ln.strip()]
            rtag = f"{R:.4f}".replace(".", "_")
            xyz_path = os.path.join(geodir, f"{mol}_{rtag}.xyz")
            with open(xyz_path, "w") as xf:
                xf.write(f"{len(lines)}\n{mol} R={R:.4f} Angstrom\n")
                xf.write("\n".join(lines) + "\n")
            mf.write(f"{rtag} {R:.6f} {xyz_path}\n")

    print(f"Wrote {args.points} geometries + {manifest}")
    print(f"molecule={mol}  basis={args.basis}  R in [{args.rmin}, {args.rmax}]")
    print("Next: run the scan with DATA_BACKEND = \"quantum_package\" via")
    print("  python generate_quantum_package_data.py")
    print(f"or point your own qp2 driver at {base}")


if __name__ == "__main__":
    main()
