def generate_atom_geometry(R, molecule=None):
    """
    Generate atom geometry string based on R value and molecule selection.
    R is used as the bond length/scale parameter.
    """
    from math import cos, sin, radians, sqrt
    from synof.config import (MOLECULE, H4_RECT_ASPECT,
                              H4_SQUARE_TO_2H2_BOND,
                              H4_2H2_SEPARATION, H2O_ANGLE_DEG,
                              NH3_ANGLE_DEG)

    mol = (molecule or MOLECULE).strip()

    def _linear_h_chain(n_atoms, spacing):
        center = 0.5 * (n_atoms - 1)
        points = [(0.0, 0.0, (i - center) * spacing) for i in range(n_atoms)]
        return "\n".join(f"H  {x:.6f}  {y:.6f}  {z:.6f}" for x, y, z in points)

    def _h_cube_vertices(edge_length):
        half = 0.5 * edge_length
        return [
            (sx * half, sy * half, sz * half)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]

    def _format_h_points(points):
        return "\n".join(f"H  {x:.6f}  {y:.6f}  {z:.6f}" for x, y, z in points)

    if mol == "H2":
        return f"""H  0.000000  0.000000  0.000000
H  0.000000  0.000000  {R}"""

    if mol == "LiH":
        return f"""Li  0.000000  0.000000  0.000000
H   0.000000  0.000000  {R}"""

    if mol == "He2":
        return f"""He  0.000000  0.000000  0.000000
He  0.000000  0.000000  {R}"""

    if mol == "Be2":
        return f"""Be  0.000000  0.000000  0.000000
Be  0.000000  0.000000  {R}"""

    if mol in {"H4_linear", "H4_linear_arrangement", "H4l"}:
        return _linear_h_chain(4, R)

    if mol in {"H6_linear", "H6_linear_arrangement", "H6l"}:
        return _linear_h_chain(6, R)

    if mol in {"H8_linear", "H8_linear_arrangement", "H8l"}:
        return _linear_h_chain(8, R)

    def _two_h2_rectangle(bond, separation):
        """Two horizontal H2 fragments separated along z.

        bond == separation gives square H4; fixed bond and increasing
        separation gives the size-consistency limit H2 + H2.
        """
        x = 0.5 * bond
        z = 0.5 * separation
        return f"""H  {-x}  0.000000  {-z}
H  {x}  0.000000  {-z}
H  {-x}  0.000000  {z}
H  {x}  0.000000  {z}"""

    if mol in {"H4_rect", "H4_rectangular", "H4_rectangle", "H4r"}:
        return _two_h2_rectangle(R, H4_RECT_ASPECT * R)

    if mol == "H4_square_to_2H2":
        # Each H2 bond lies along z; the two fragments are pushed apart along
        # x, i.e. R is the horizontal separation. This is the 90-degree
        # rotation of the earlier vertical-separation path, so every energy and
        # occupation is unchanged; only the atom ordering differs, which makes
        # the dissociated fragments (0,2) and (1,3) instead of (0,1) and (2,3).
        return _two_h2_rectangle(R, H4_SQUARE_TO_2H2_BOND)

    if mol in {"H4_2H2", "H4_two_h2", "H4_two_H2"}:
        return _two_h2_rectangle(R, H4_2H2_SEPARATION)

    if mol in {"H8_cube", "H8c"}:
        # R sets the full edge length of the cube.
        return _format_h_points(_h_cube_vertices(R))

    if mol in {"H20_cube", "H20c"}:
        # R sets the full edge length of the cube.
        # 8 corner atoms + 12 edge-center atoms.
        half = 0.5 * R
        corners = _h_cube_vertices(R)
        edge_centers = []
        for zero_axis in (0, 1, 2):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    point = [0.0, 0.0, 0.0]
                    nonzero_axes = [axis for axis in (0, 1, 2) if axis != zero_axis]
                    point[nonzero_axes[0]] = s1 * half
                    point[nonzero_axes[1]] = s2 * half
                    edge_centers.append(tuple(point))
        return _format_h_points(corners + edge_centers)

    if mol == "H2O":
        # Place in xz plane with H-O-H angle
        theta = radians(H2O_ANGLE_DEG)
        x = R * sin(theta / 2.0)
        z = R * cos(theta / 2.0)
        return f"""O  0.000000  0.000000  0.000000
H  {x}  0.000000  {z}
H  {-x}  0.000000  {z}"""

    if mol == "NH3":
        # Trigonal pyramidal: three Hs around N with H-N-H angle
        theta = radians(NH3_ANGLE_DEG)
        cos_theta = cos(theta)
        cos2_alpha = (cos_theta + 0.5) / 1.5
        cos2_alpha = max(0.0, min(1.0, cos2_alpha))
        cos_alpha = sqrt(cos2_alpha)
        sin_alpha = sqrt(max(0.0, 1.0 - cos2_alpha))
        z = R * cos_alpha
        r_xy = R * sin_alpha
        return f"""N  0.000000  0.000000  0.000000
H  {r_xy}  0.000000  {z}
H  {-0.5*r_xy}  {0.866025403784}  {z}
H  {-0.5*r_xy}  {-0.866025403784}  {z}"""

    raise ValueError(
        f"Unsupported molecule '{mol}'. "
        "Choose from: H2, LiH, He2, Be2, H4_linear, H6_linear, H8_linear, "
        "H4_rectangular, H4_square_to_2H2, H4_2H2, H8_cube, H20_cube, "
        "H2O, NH3."
    )


# ========== FullCI-RDM generation RHF reference ==========
TEMPLATE = '''
import os
import numpy as np
import pickle
from pyscf import gto, scf, fci
from pyscf.scf import addons as scf_addons
from pyscf.tools import mo_mapping

# --- User-configurable inputs for this job ---
charge = 0
multiplicity = 1
basis = "{BASIS}"
title = "{NAME}".split('_')[0]
molecule_name = "{NAME}"
_name_parts = molecule_name.split('_')
dataset_name = '_'.join(_name_parts[:-2]) or title

R = {R}  # Distance parameter
RDM2_SYM_TOL = {RDM2_SYM_TOL}

def _rdm2_symmetry_stats(rdm2):
    # Symmetry for spin-summed spatial 2-RDM in PySCF ordering:
    #   D[p,q,r,s] = <a_p^+ a_r^+ a_s a_q>
    # For real closed-shell cases, this implies:
    #   D[p,q,r,s] == D[q,p,s,r] and D[p,q,r,s] == D[r,s,p,q]
    max_pair_swap = np.max(np.abs(rdm2 - rdm2.transpose(1, 0, 3, 2)))
    max_pair_exchange = np.max(np.abs(rdm2 - rdm2.transpose(2, 3, 0, 1)))
    return max_pair_swap, max_pair_exchange


def _report_rdm2_symmetry(label, rdm2, tol):
    max_pair_swap, max_pair_exchange = _rdm2_symmetry_stats(rdm2)
    ok = (max_pair_swap <= tol) and (max_pair_exchange <= tol)
    status = "PASSED" if ok else "FAILED"
    print(
        label
        + " 2-RDM symmetry (max |diff|): pair_swap="
        + ("%.3e" % max_pair_swap)
        + ", pair_exchange="
        + ("%.3e" % max_pair_exchange)
        + " (tol="
        + ("%.1e" % tol)
        + ") -> "
        + status
    )

# --- Folders for saving data ---
# The generator places this script inside its basis-specific geometry folder.
# Resolve paths from the script itself so execution is independent of cwd and
# cannot fall back into a basis-blind <dataset>_calculations directory.
molecule_folder = os.path.dirname(os.path.abspath(__file__))
main_folder = os.path.dirname(molecule_folder)
os.makedirs(molecule_folder, exist_ok=True)

prev_mol_file = os.path.join(main_folder, title + "_prev_mol.pkl")
prev_Cmo_file = os.path.join(main_folder, title + "_C_mo_prev.npy")
prev_Cno_file = os.path.join(main_folder, title + "_C_no_prev.npy")

# --- Build molecule ---
spin = multiplicity - 1
mol = gto.Mole()
mol.build(
    atom = """{ATOM_SPEC}""",
    unit = "Angstrom",
    charge = charge,
    spin = spin,
    basis = basis,
    verbose = 4
)

# --- RHF reference with sequential MOM initialization ---
# USE_MOM=False disables both the MOM SCF guess and the NO tracking below,
# so every geometry is an independent RHF in the raw eigh NO order.
USE_MOM = {USE_MOM}
has_prev_scf = USE_MOM and os.path.exists(prev_mol_file) and os.path.exists(prev_Cmo_file)

if has_prev_scf:
    # Load previous geometry and its RHF MOs
    with open(prev_mol_file, "rb") as f:
        mol_prev_scf = pickle.load(f)
    C_mo_prev = np.load(prev_Cmo_file)

    # Project previous MOs onto current AO basis
    mo_init = scf_addons.project_mo_nr2nr(mol_prev_scf, C_mo_prev, mol)

    # Simple closed-shell occupation (ground-state-like; adapt if you want an excited state)
    nmo = mo_init.shape[1]
    nocc = mol.nelec[0]
    occ_init = np.zeros(nmo)
    occ_init[:nocc] = 1.0

    # MOM with projected orbitals
    mf = scf_addons.mom_occ(scf.RHF(mol), mo_init, occ_init)
else:
    # First geometry: normal RHF
    mf = scf.RHF(mol)

mf.conv_tol = 1e-10
mf.kernel()

# --- FCI on RHF MOs ---
# A dissociating symmetric system develops a near-degenerate excited state (for
# 2H2 the gap falls to ~5e-6 Ha), and the default Davidson tolerance then leaves
# the ground-state vector under-converged. The ENERGY hides this -- the states
# differ by ~0.04 mHa -- while the 2-RDM is visibly corrupted, so the tolerance
# is tightened here rather than being checked on the energy.
cisolver = fci.FCI(mol, mf.mo_coeff)
cisolver.conv_tol = 1e-12
cisolver.max_cycle = 500
e_fci, fcivec = cisolver.kernel()

norb = mf.mo_coeff.shape[1]
nelec = mol.nelec

# --- RDMs in the MO basis ---
rdm1_mo = cisolver.make_rdm1(fcivec, norb, nelec)
rdm2_mo = cisolver.make_rdm2(fcivec, norb, nelec)
_report_rdm2_symmetry("MO-basis", rdm2_mo, RDM2_SYM_TOL)

# --- Natural orbitals: diagonalize 1-RDM (NO sorting disabled) ---
# "diag" = raw eigen-decomposition basis
occ_diag, U_diag = np.linalg.eigh(rdm1_mo)  # NO sorting here

# 1-RDM in raw-diagonal NO basis
rdm1_no_diag = U_diag.conj().T @ rdm1_mo @ U_diag

# 2-RDM in raw-diagonal NO basis
rdm2_no_diag = np.einsum(
    # PySCF order: D[p,q,r,s] = <a_p^+ a_r^+ a_s a_q>
    # Creation indices are 1st and 3rd -> transform with U^*
    # Annihilation indices are 2nd and 4th -> transform with U
    'pi,qj,rk,sl,pqrs->ijkl',
    U_diag.conj(), U_diag, U_diag.conj(), U_diag, rdm2_mo,
    optimize=True
)
tol = 1e-10
rdm2_no_diag[np.abs(rdm2_no_diag) < tol] = 0.0
_report_rdm2_symmetry("NO (diag)", rdm2_no_diag, RDM2_SYM_TOL)

# Natural orbital coefficients in AO basis (raw-diagonal NO basis)
C_mo = mf.mo_coeff
C_no_diag = C_mo @ U_diag

# --- NO tracking by maximum overlap with previous geometry (without sorting) ---
# If a previous tracked NO basis exists, align current NOs to it via maximum overlap.
if os.path.exists(prev_Cno_file) and has_prev_scf:
    # Previous NO basis in AO representation and its molecule
    C_no_prev = np.load(prev_Cno_file)
    mol_prev_no = mol_prev_scf  # same geometry as used for SCF init

    # AO overlap between previous and current geometries
    S_ao = gto.intor_cross("int1e_ovlp", mol_prev_no, mol)

    # NO overlap S_ij = <phi_i(prev)|phi_j(curr_diag)>
    S_no = C_no_prev.conj().T @ S_ao @ C_no_diag

    # 1-to-1 mapping of prev NOs to current NOs (maximum overlap)
    idx_map = mo_mapping.mo_1to1map(S_no)
    perm = np.array(idx_map, dtype=int)

    # Phase convention: make diagonal overlaps positive
    diag_ov = np.real(S_no[np.arange(len(perm)), perm])
    phase = np.sign(diag_ov)
    phase[phase == 0] = 1.0

    # Tracked NO AO coefficients
    C_no_tr = C_no_diag[:, perm] * phase

    # Tracked occupations (for information; no phase)
    occ_tr = occ_diag[perm]

    # Tracked 1-RDM in NO basis
    rdm1_tmp = rdm1_no_diag[np.ix_(perm, perm)]
    rdm1_no_tr = (phase[:, None] * rdm1_tmp) * phase[None, :]

    # Tracked 2-RDM in NO basis
    p = phase
    rdm2_tmp = rdm2_no_diag[np.ix_(perm, perm, perm, perm)]
    rdm2_no_tr = (p[:, None, None, None] *
                  p[None, :, None, None] *
                  p[None, None, :, None] *
                  p[None, None, None, :]) * rdm2_tmp

    # Tracked MO -> NO transformation
    U_tr = U_diag[:, perm] * phase
else:
    # First geometry (or no previous NOs): tracked basis = raw-diagonal basis
    C_no_tr = C_no_diag
    occ_tr = occ_diag
    rdm1_no_tr = rdm1_no_diag
    rdm2_no_tr = rdm2_no_diag
    U_tr = U_diag
    perm = np.arange(norb)
_report_rdm2_symmetry("NO (tracked)", rdm2_no_tr, RDM2_SYM_TOL)

# --- Gauge fixing inside degenerate NO subspaces ---
# When two natural occupations coincide the NOs spanning that eigenspace are
# defined only up to a unitary rotation: the 1-RDM is invariant under it, the
# 2-RDM is not, so "the 2-RDM in the NO basis" is not well defined until a basis
# is chosen (Giesbertz, Phys. Rev. A 102, 052814 (2020)). Choose it by
# Pipek-Mezey localisation on atomic Mulliken populations, which uses only
# orbitals and nuclei and never the 2-RDM, so it cannot bias a test of the
# J/K/L laws. PM alone leaves the labelling free -- orbital i on fragment A
# versus the swap is equally localised -- so each block is then ordered by its
# population-weighted atomic centroid, which keeps the basis continuous along a
# scan.
GAUGE_FIX_DEGENERATE = {GAUGE_FIX_DEGENERATE}
GAUGE_DEGENERACY_RTOL = {GAUGE_DEGENERACY_RTOL}


def _degenerate_blocks(occ_vec, rtol):
    order = np.argsort(-occ_vec)
    blocks = []
    cur = [int(order[0])]
    for p in order[1:]:
        p = int(p)
        if abs(occ_vec[p] - occ_vec[cur[0]]) <= rtol * max(abs(occ_vec[cur[0]]), 1e-12):
            cur.append(p)
        else:
            blocks.append(sorted(cur))
            cur = [p]
    blocks.append(sorted(cur))
    return [b for b in blocks if len(b) > 1]


def _pm_gauge(C, occ_vec, S_ovlp, ao_atom, rtol, sweeps=40):
    nmo = C.shape[1]
    natom = int(ao_atom.max()) + 1
    V = np.eye(nmo)
    SC = S_ovlp @ C
    Q = np.empty((natom, nmo, nmo))
    for A in range(natom):
        sel = ao_atom == A
        M = C[sel].T @ SC[sel]
        Q[A] = 0.5 * (M + M.T)
    blocks = _degenerate_blocks(occ_vec, rtol)
    for blk in blocks:
        for _ in range(sweeps):
            shift = 0.0
            for a in range(len(blk)):
                for b in range(a + 1, len(blk)):
                    i, j = blk[a], blk[b]
                    Qi, Qj, Qij = Q[:, i, i], Q[:, j, j], Q[:, i, j]
                    num = np.sum(Qij * (Qi - Qj))
                    den = np.sum(Qij ** 2 - 0.25 * (Qi - Qj) ** 2)
                    t = 0.25 * np.arctan2(num, -den)
                    if abs(t) < 1e-14:
                        continue
                    shift = max(shift, abs(t))
                    cth, sth = np.cos(t), np.sin(t)
                    Rj = np.eye(nmo)
                    Rj[i, i] = cth
                    Rj[j, j] = cth
                    Rj[i, j] = -sth
                    Rj[j, i] = sth
                    V = V @ Rj
                    Q = np.einsum("ai,Aab,bj->Aij", Rj, Q, Rj, optimize=True)
            if shift < 1e-12:
                break
    for blk in blocks:
        cen = []
        for i in blk:
            q = np.abs(np.array([Q[A][i, i] for A in range(natom)]))
            cen.append(float((np.arange(natom) * q).sum() / max(q.sum(), 1e-300)))
        order = [blk[t] for t in np.argsort(cen)]
        if order != blk:
            P = np.eye(nmo)
            eye = np.eye(nmo)
            for dst, src in zip(blk, order):
                P[:, dst] = eye[:, src]
            V = V @ P
    return V, blocks


gauge_blocks = []
if GAUGE_FIX_DEGENERATE:
    _ao_atom = np.empty(mol.nao, dtype=int)
    for _a, _sl in enumerate(mol.aoslice_by_atom()):
        _ao_atom[_sl[2]:_sl[3]] = _a
    V_gauge, gauge_blocks = _pm_gauge(
        C_no_tr, occ_tr, mol.intor("int1e_ovlp"), _ao_atom, GAUGE_DEGENERACY_RTOL
    )
    if gauge_blocks:
        print("Gauge fix: degenerate NO blocks " + repr(gauge_blocks))
        C_no_tr = C_no_tr @ V_gauge
        rdm1_no_tr = V_gauge.T @ rdm1_no_tr @ V_gauge
        rdm2_no_tr = np.einsum(
            "pi,qj,rk,sl,pqrs->ijkl",
            V_gauge, V_gauge, V_gauge, V_gauge, rdm2_no_tr, optimize=True
        )
        U_tr = U_tr @ V_gauge
        occ_tr = np.real(np.diag(rdm1_no_tr))
        _report_rdm2_symmetry("NO (gauge-fixed)", rdm2_no_tr, RDM2_SYM_TOL)
    else:
        print("Gauge fix: no degenerate NO block at this geometry")

# --- Orbital mutual information I_ij in the tracked NO basis ---
# Fermionic two-orbital von Neumann entropies from the FCI vector:
#   I_ij = s(1)_i + s(1)_j - s(2)_ij  (total correlation between orbitals i,j).
from pyscf.fci import cistring as _cistring

def _perm_sign(seq):
    s = 1
    for a in range(len(seq)):
        for b in range(a + 1, len(seq)):
            if seq[a] > seq[b]:
                s = -s
    return s

def _mutual_information(ci, norb, nelec):
    na, nb = nelec
    occ_a = _cistring.gen_occslst(range(norb), na)
    occ_b = _cistring.gen_occslst(range(norb), nb)
    masks, amps = [], []
    for ia, oa in enumerate(occ_a):
        for ib, ob in enumerate(occ_b):
            c = ci[ia, ib]
            if abs(c) < 1e-14:
                continue
            m = 0
            for o in oa:
                m |= 1 << int(o)
            for o in ob:
                m |= 1 << (norb + int(o))
            masks.append(m)
            amps.append(c)
    Ltot = 2 * norb
    occlists = [[m for m in range(Ltot) if (mask >> m) & 1] for mask in masks]

    def _ent(A):
        B = [m for m in range(Ltot) if m not in A]
        posn = dict((m, k) for k, m in enumerate(list(A) + B))
        bmap = dict()
        rows = []
        for mask, occ, c in zip(masks, occlists, amps):
            sgn = _perm_sign([posn[m] for m in occ])
            aidx = sum(1 << k for k, m in enumerate(A) if (mask >> m) & 1)
            bkey = tuple((mask >> m) & 1 for m in B)
            bmap.setdefault(bkey, len(bmap))
            rows.append((aidx, bmap[bkey], sgn * c))
        M = np.zeros((2 ** len(A), len(bmap)))
        for ai, bi, val in rows:
            M[ai, bi] += val
        w = np.linalg.eigvalsh(M @ M.T)
        w = w[w > 1e-12]
        return float(-np.sum(w * np.log(w)))

    s1 = [_ent([p, norb + p]) for p in range(norb)]
    I = np.zeros((norb, norb))
    for p in range(norb):
        for q in range(p + 1, norb):
            I[p, q] = I[q, p] = s1[p] + s1[q] - _ent([p, norb + p, q, norb + q])
    return I

# U_tr carries the tracking permutation, the phase AND the gauge rotation, so
# the CI vector goes straight to the final basis. Permuting a mutual-information
# matrix computed in the raw basis would be stale once the gauge has mixed
# orbitals inside a degenerate block -- which is why this cannot be a
# post-processing step.
ci_no_final = fci.addons.transform_ci_for_orbital_rotation(fcivec, norb, nelec, U_tr)
mutual_info = _mutual_information(ci_no_final, norb, nelec)

# --- Energies ---
E_rhf = mf.e_tot
E_fci = e_fci

print("--- Results ---")
print("Geometry R =", R)
print("E(RHF) =", E_rhf)
print("E(FCI)  =", E_fci)
print("Natural occupations (raw diag basis):")
print(occ_diag)
print("Natural occupations (tracked basis):")
print(occ_tr)

# --- Save results (tracked basis as default) ---
# MO coefficients
np.save(os.path.join(molecule_folder, title + "_C_mo.npy"), C_mo)

# NOs: tracked basis (main outputs)
np.save(os.path.join(molecule_folder, title + "_C_no.npy"), C_no_tr)
np.save(os.path.join(molecule_folder, title + "_U_mo2no.npy"), U_tr)
np.save(os.path.join(molecule_folder, title + "_occ_spin_summed.npy"), occ_tr)
np.save(os.path.join(molecule_folder, title + "_occ_per_spin.npy"), occ_tr / 2.0)
np.save(os.path.join(molecule_folder, title + "_rdm1_no.npy"), rdm1_no_tr)
np.save(os.path.join(molecule_folder, title + "_rdm2_no.npy"), rdm2_no_tr)
np.save(os.path.join(molecule_folder, title + "_mutual_info.npy"), mutual_info)

# NOs: raw diagonal basis (for debugging/analysis)
np.save(os.path.join(molecule_folder, title + "_C_no_diag.npy"), C_no_diag)
np.save(os.path.join(molecule_folder, title + "_U_mo2no_diag.npy"), U_diag)
np.save(os.path.join(molecule_folder, title + "_occ_spin_summed_diag.npy"), occ_diag)
np.save(os.path.join(molecule_folder, title + "_occ_per_spin_diag.npy"), occ_diag / 2.0)
np.save(os.path.join(molecule_folder, title + "_rdm1_no_diag.npy"), rdm1_no_diag)
np.save(os.path.join(molecule_folder, title + "_rdm2_no_diag.npy"), rdm2_no_diag)

# MO-basis RDMs and energies
np.save(os.path.join(molecule_folder, title + "_rdm1_mo.npy"), rdm1_mo)
np.save(os.path.join(molecule_folder, title + "_rdm2_mo.npy"), rdm2_mo)
np.save(os.path.join(molecule_folder, title + "_energies.npy"),
        np.array([E_rhf, E_fci], dtype=float))

# --- Update "previous" files for the next geometry ---
# For SCF projection
with open(prev_mol_file, "wb") as f:
    pickle.dump(mol, f)
np.save(prev_Cmo_file, C_mo)

# For NO tracking (use tracked basis as reference)
np.save(prev_Cno_file, C_no_tr)
'''
