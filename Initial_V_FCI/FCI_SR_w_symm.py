from pyexpat import model
import numpy as np
import os
import subprocess
import signal
from pyscf import gto, scf, fci
from natsort import natsorted
import pandas as pd
from pysr import PySRRegressor

# ========== FIRST CODE (PyNOF Generation) ==========
TEMPLATE = '''
import os
import numpy as np
from pyscf import gto, scf, fci

# --- User-configurable inputs for this job ---
charge = 0
multiplicity = 1                 # 2S+1
basis = "{BASIS}"
title = "{NAME}".split('_')[0]  # 
molecule_name = "{NAME}"         # e.g., H2_0_80

# --- Build molecule ---
spin = multiplicity - 1          # number of unpaired electrons
mol = gto.Mole()
mol.build(
    atom = f"""
Be  0.000000  0.000000  0.000000
Be  0.000000  0.000000  {R}
""",
    unit = "Angstrom",
    charge = charge,
    spin = spin,
    basis = basis,
    verbose = 4
)

# --- RHF reference ---
mf = scf.RHF(mol)
mf.conv_tol = 1e-10
mf.kernel()

# --- FCI on RHF MOs ---
cisolver = fci.FCI(mol, mf.mo_coeff)
e_fci, fcivec = cisolver.kernel()

norb = mf.mo_coeff.shape[1]  # number of spatial orbitals
nelec = mol.nelec            # (n_alpha, n_beta)

# --- RDMs in the MO basis (PySCF returns spin-summed 1-RDM) ---
rdm1_mo = cisolver.make_rdm1(fcivec, norb, nelec)             # shape (norb, norb)
rdm2_mo = cisolver.make_rdm2(fcivec, norb, nelec)             # shape (norb, norb, norb, norb)

# --- Natural orbitals: diagonalize 1-RDM ---
# rdm1_mo is spin-summed (eigs in [0, 2]); for per-spin occupations, divide by 2.
occ, U = np.linalg.eigh(rdm1_mo)   # columns of U are eigenvectors in MO basis
#If we want to order them in terms of occupations. Ordering may cause errors because of 
#idx = np.argsort(occ)[::-1]
#occ = occ[idx]
#U = U[:, idx]

# Consistency checks
rdm1_no = U.conj().T @ rdm1_mo @ U   # should be ~ diagonal with 'occ'

# Rotate 2-RDM to NO basis:
# If C_NO = C_MO @ U (new orbitals expressed in old basis),
# then a_i^†(NO) = Σ_p U_[p i] a_p^†(MO),
# so Γ_NO[i j k l] = U*_[p i] U*_[q j] Γ_MO[p q r s] U_[r k] U_[s l].
rdm2_no = np.einsum('pi,qj,pqrs,rk,sl->ijkl', U.conj(), U.conj(), rdm2_mo, U, U, optimize=True)
#Need to double check this expression!!!
tol = 1e-10
rdm2_no[np.abs(rdm2_no) < tol] = 0.0
# --- Natural orbital coefficients in AO basis ---
# RHF MO coeffs are C_MO; NOs in AO basis are C_NO = C_MO @ U
C_mo = mf.mo_coeff
C_no = C_mo @ U


# --- Energies ---
E_rhf = mf.e_tot
E_fci = e_fci

print("--- Results ---")
print("E(RHF) =", E_rhf)
print("E(FCI) =", E_fci)
print("1-RDM (MO basis):")
print(rdm1_mo)
print("1-RDM (NO basis):")
print(rdm1_no)
print("2-RDM (MO basis):")
print(rdm2_mo)
print(rdm2_mo.shape)
print("2-RDM (NO basis):")
print(rdm2_no)
print(rdm2_no.shape)  
print("Natural orbital occupations (spin-summed):")
print(occ)          # [0..2]
print("Natural orbital occupations (per spin):")
print(occ / 2.0)   # [0..1] (closed-shell)
# # --- Save results ---
main_folder = title + "_calculations"
molecule_folder = os.path.join(main_folder, molecule_name)
os.makedirs(molecule_folder, exist_ok=True)

np.save(os.path.join(molecule_folder, title + "_C_mo.npy"), C_mo)
np.save(os.path.join(molecule_folder, title + "_C_no.npy"), C_no)
np.save(os.path.join(molecule_folder, title + "_U_mo2no.npy"), U)
np.save(os.path.join(molecule_folder, title + "_occ_spin_summed.npy"), occ)          # [0..2]
np.save(os.path.join(molecule_folder, title + "_occ_per_spin.npy"), occ / 2.0)       # [0..1] (closed-shell)
np.save(os.path.join(molecule_folder, title + "_rdm1_mo.npy"), rdm1_mo)
np.save(os.path.join(molecule_folder, title + "_rdm1_no.npy"), rdm1_no)
np.save(os.path.join(molecule_folder, title + "_rdm2_mo.npy"), rdm2_mo)
np.save(os.path.join(molecule_folder, title + "_rdm2_no.npy"), rdm2_no)
np.save(os.path.join(molecule_folder, title + "_energies.npy"),
        np.array([E_rhf, E_fci], dtype=float))
'''


def timeout_handler(signum, frame):
    raise TimeoutError

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(60)
try:
    points = input("How many points? (default 100 after 60s): ")
    signal.alarm(0)
except TimeoutError:
    points = "100"

try:
    points = int(points)
except ValueError:
    print("You must enter a valid integer.")
    raise SystemExit(1)

# Scan settings
R_values = np.linspace(0.4, 5.0, points)  # Angstrom
BASIS = "sto-3g"

def get_molecule_name(template):
    return "Be2symm"

def unflatten_to_2rdm(vec, norb):
    return vec.reshape(norb, norb, norb, norb)

#######################################################################################################
#Functions for reducing number of targets from N^4 to (n choose 2)^2 through the symmetries of the 2-RDM
#(antisymmetry within pairs)
def _pair_list(norb):
    """All unordered orbital pairs (p<q)."""
    return [(p, q) for p in range(norb) for q in range(p, norb)]

def compress_2rdm_antisym_only(Gamma, enforce=False):
    """
    Compress to an M×M grid over unordered pairs (pq)×(rs).
    If enforce=False, we *trust* Gamma and just sample Γ[p,q,r,s].
    If enforce=True, we project each block onto the antisymmetric subspace.
    """
    n = Gamma.shape[0]
    pairs = _pair_list(n)
    M = len(pairs)
    G = np.empty((M, M), dtype=Gamma.dtype)
    # This option is not neccessary for FCI wavefunctions, but useful for other methods that may not produce perfectly antisymmetric 2-RDMs.
    if enforce:
        for A, (p, q) in enumerate(pairs):
            for B, (r, s) in enumerate(pairs):
                G[A, B] = 0.25 * (
                    Gamma[p, q, r, s]
                  - Gamma[q, p, r, s]
                  - Gamma[p, q, s, r]
                  + Gamma[q, p, s, r]
                )
    else:
        for A, (p, q) in enumerate(pairs):
            for B, (r, s) in enumerate(pairs):
                G[A, B] = Gamma[p, q, r, s]

    return G.ravel(), pairs, M

def expand_2rdm_antisym_only(vec, norb, pairs, M=None):
    """
    Inverse of compress_2rdm_antisym_only (numeric).
    vec: (M*M,) row-major over (A,B), where A,B index pairs with p<q and r<s.
    Returns: Gamma (n,n,n,n) with antisymmetry enforced within each pair only.
    """
    if M is None:
        M = len(pairs)
    G = vec.reshape(M, M)
    Gamma = np.zeros((norb, norb, norb, norb), dtype=float)

    for A, (p, q) in enumerate(pairs):
        for B, (r, s) in enumerate(pairs):
            v = G[A, B]
            # Fill the 4 elements related by antisymmetry in each pair:
            Gamma[p, q, r, s] += v
            Gamma[q, p, r, s] -= v
            Gamma[p, q, s, r] -= v
            Gamma[q, p, s, r] += v
    return Gamma

def antisymmetry_violation(Gamma):
    """Max absolute violations of the three antisymmetry identities. Useful for checkups and other methods rather than FCI."""
    a = np.max(np.abs(Gamma + np.swapaxes(Gamma, 0, 1)))             # Γ_{pq,rs} + Γ_{qp,rs}
    b = np.max(np.abs(Gamma + np.swapaxes(Gamma, 2, 3)))             # Γ_{pq,rs} + Γ_{pq,sr}
    c = np.max(np.abs(Gamma - np.transpose(Gamma, (1,0,3,2))))       # Γ_{pq,rs} - Γ_{qp,sr}
    return a, b, c

def compress_batch_2rdm_antisym_only(Gammas):
    """
    Batch compress: (N, n, n, n, n) -> (N, M*M), plus pairs and M.
    """
    N, n = Gammas.shape[0], Gammas.shape[1]
    pairs = _pair_list(n)
    M = len(pairs)
    Y = np.empty((N, M*M), dtype=float)
    for k in range(N):
        Y[k], _, _ = compress_2rdm_antisym_only(Gammas[k])
    return Y, pairs, M

def expand_batch_2rdm_antisym_only(V, norb, pairs, M=None):
    """
    Batch expand: (N, M*M) -> (N, n, n, n, n).
    """
    if M is None:
        M = len(pairs)
    N = V.shape[0]
    T = np.empty((N, norb, norb, norb, norb), dtype=float)
    for k in range(N):
        T[k] = expand_2rdm_antisym_only(V[k], norb, pairs, M=M)
    return T

#Check within a colab if the antisymmetry is satisfied for different methods with this function.
def check_pair_antisymmetry(Gamma, atol=1e-8):
    """Quick sanity check of antisymmetry-only constraints."""
    n = Gamma.shape[0]
    ok = True
    for p in range(n):
        for q in range(n):
            for r in range(n):
                for s in range(n):
                    if not (abs(Gamma[p,q,r,s] + Gamma[q,p,r,s]) < atol and
                            abs(Gamma[p,q,r,s] + Gamma[p,q,s,r]) < atol and
                            abs(Gamma[p,q,r,s] - Gamma[q,p,s,r]) < atol):
                        ok = False
                        break
    return ok

def _best_eq_str(model, i):

    try:
        row = model.get_best(i)
        if hasattr(row, "to_dict"):
            row = row.to_dict()
        return str(row.get("sympy_format") or row.get("equation") or row)
    except Exception:
        eqs = model.equations_
        df_i = eqs[i] if isinstance(eqs, list) else eqs
        row = df_i.sort_values("loss").iloc[0]
        return str(row["sympy_format"] if "sympy_format" in row else row.get("equation", row))

def best_equations_pair_grid(model, M):
    """
    Return an MxM grid of best equations, row-major mapping to outputs 0..M*M-1.
    """

    G_eq = np.empty((M, M), dtype=object)
    for i in range(M*M):
        A, B = divmod(i, M)  # row-major mapping
        G_eq[A, B] = _best_eq_str(model, i)
    return G_eq

def expand_equations_to_2rdm_antisym_only(G_eq, norb, pairs):
    """
    Expand to a full (n,n,n,n) tensor of strings enforcing ONLY pair antisymmetry.
    """
    eq = np.empty((norb, norb, norb, norb), dtype=object)
    eq[:] = "0"
    M = len(pairs)
    assert G_eq.shape == (M, M)
    for A, (p, q) in enumerate(pairs):
        for B, (r, s) in enumerate(pairs):
            base = f"({G_eq[A, B]})"
            eq[p, q, r, s] = base
            eq[q, p, r, s] = f"-{base}"
            eq[p, q, s, r] = f"-{base}"
            eq[q, p, s, r] = base
    return eq
# Failed attempt to include pair exchange symmetry as well. Review pyscf ordering of 2-RDM elements.
#  https://pyscf.org/_modules/pyscf/fci/rdm.html
# def _tri_upper_indices(M):
#     """Upper-triangular (including diag) indices for an MxM matrix."""
#     return np.triu_indices(M)

# def compress_2rdm_rhf(Gamma):
#     """
#     Compress full 2-RDM (n,n,n,n) -> vector of length L = M*(M+1)//2,
#     where M = nC2 (pairs with p<q).
#     """
#     n = Gamma.shape[0]
#     pairs = _pair_list(n)
#     M = len(pairs)
#     G = np.zeros((M, M), dtype=Gamma.dtype)

#     # Fill only upper triangle, mirror to keep G symmetric.
#     for A, (p, q) in enumerate(pairs):
#         for B in range(A, M):
#             r, s = pairs[B]
#             # antisymmetrize just in case Gamma isn't perfectly antisymmetric
#             # Check later in case that we don't need this for the FCI wavefunction, but useful for other methods.
#             val = 0.25 * (
#                 Gamma[p, q, r, s]
#               - Gamma[q, p, r, s]
#               - Gamma[p, q, s, r]
#               + Gamma[q, p, s, r]
#             )
#             G[A, B] = val
#             if B != A:
#                 G[B, A] = val

#     iu = _tri_upper_indices(M)
#     vec = G[iu]
#     return vec, pairs, iu  # keep pairs/iu to expand later

# def expand_2rdm_rhf(vec, norb, pairs=None, iu=None):
#     """
#     Expand compressed vector back to full 2-RDM (n,n,n,n), enforcing
#     antisymmetry within pairs and symmetry under (pq)<->(rs).
#     """
#     if pairs is None:
#         pairs = _pair_list(norb)
#     if iu is None:
#         iu = _tri_upper_indices(len(pairs))

#     M = len(pairs)
#     # Rebuild symmetric MxM matrix of pair-pair blocks
#     G = np.zeros((M, M), dtype=float)
#     G[iu] = vec
#     # mirror to lower tri (diag preserved)
#     G = G + G.T - np.diag(np.diag(G))

#     # Expand to full tensor
#     Gamma = np.zeros((norb, norb, norb, norb), dtype=float)
#     for A, (p, q) in enumerate(pairs):
#         for B, (r, s) in enumerate(pairs):
#             v = G[A, B]
#             # (pq | rs) block with antisymmetry in each pair
#             Gamma[p, q, r, s] += v
#             Gamma[q, p, r, s] -= v
#             Gamma[p, q, s, r] -= v
#             Gamma[q, p, s, r] += v
#     return Gamma

# def compress_batch_2rdm_rhf(Gammas):
#     """
#     Stack version: (N, n, n, n, n) -> (N, L)
#     """
#     N, n = Gammas.shape[0], Gammas.shape[1]
#     pairs = _pair_list(n)
#     M = len(pairs)
#     iu = _tri_upper_indices(M)
#     L = len(iu[0])

#     Y = np.empty((N, L), dtype=float)
#     for k in range(N):
#         Y[k], _, _ = compress_2rdm_rhf(Gammas[k])
#     return Y, pairs, iu

# def expand_batch_2rdm_rhf(V, norb, pairs, iu):
#     """
#     Inverse of compress_batch_2rdm_rhf: (N, L) -> (N, n, n, n, n).
#     """
#     N = V.shape[0]
#     T = np.empty((N, norb, norb, norb, norb), dtype=float)
#     for k in range(N):
#         T[k] = expand_2rdm_rhf(V[k], norb, pairs=pairs, iu=iu)
#     return T

# def _best_eq_str(model, i):
#     """Robustly fetch the best equation (as a string) for output i from PySR."""
#     # Preferred API
#     try:
#         row = model.get_best(i)
#         # row may be a pandas Series or dict-like
#         if hasattr(row, "to_dict"):
#             row = row.to_dict()
#         return str(row.get("sympy_format") or row.get("equation") or row)
#     except Exception:
#         pass
#     # Fallback to .equations_
#     eqs = model.equations_
#     df_i = eqs[i] if isinstance(eqs, list) else eqs
#     row = df_i.sort_values("loss").iloc[0]
#     return str(row["sympy_format"] if "sympy_format" in row else row.get("equation", row))

# def best_equations_pair_matrix(model, pairs, iu):
#     """
#     Build an MxM symmetric matrix of best equations for the compressed targets.
#     pairs: list of (p,q) with p<q. iu: np.triu_indices(M) used in compression.
#     Returns: G_eq of shape (M, M), dtype=object (strings).
#     """
#     M = len(pairs)
#     L = len(iu[0])  # number of compressed targets (upper triangle incl. diag)
#     # Get best equation string for each compressed output
#     eq_list = [_best_eq_str(model, i) for i in range(L)]
#     # Fill symmetric matrix
#     G_eq = np.empty((M, M), dtype=object)
#     G_eq[:] = ""
#     for k, (a, b) in enumerate(zip(iu[0], iu[1])):
#         expr = eq_list[k]
#         G_eq[a, b] = expr
#         G_eq[b, a] = expr  # symmetry under pair exchange
#     return G_eq

# def expand_equations_to_2rdm(G_eq, norb, pairs):
#     """
#     Expand the pair–pair equation matrix into a full 2-RDM equation tensor.
#     Returns: eq_tensor of shape (norb, norb, norb, norb), dtype=object (strings).
#     Antisymmetry in (p<->q) and (r<->s) is enforced with the correct signs.
#     """
#     eq = np.empty((norb, norb, norb, norb), dtype=object)
#     eq[:] = "0"
#     for A, (p, q) in enumerate(pairs):
#         for B, (r, s) in enumerate(pairs):
#             base = f"({G_eq[A, B]})"
#             # Fill the 4 permutations of each antisymmetric pair block:
#             eq[p, q, r, s] = base
#             eq[q, p, r, s] = f"-{base}"
#             eq[p, q, s, r] = f"-{base}"
#             eq[q, p, s, r] = base
#     return eq

###############################################################################
def run_files_organized():
    mol_name = get_molecule_name(TEMPLATE)
    main_results_folder = f"{mol_name}_calculations"
    os.makedirs(main_results_folder, exist_ok=True)

    total_new_files = 0

    for R in R_values:
        filename = f"{mol_name}_{R:.4f}".replace(".", "_")
        molecule_folder = os.path.join(main_results_folder, filename)
        os.makedirs(molecule_folder, exist_ok=True)

        py_file = os.path.join(molecule_folder, filename + ".py")

        if not os.path.exists(py_file):
            with open(py_file, "w") as f:
                f.write(TEMPLATE.format(R=R, NAME=filename, BASIS=BASIS))
            total_new_files += 1

        print(f"Running {py_file}...")
        output = subprocess.run(
            ["python", py_file],
            capture_output=True,
            text=True
        )

        out_file_path = os.path.join(molecule_folder, filename + ".out")
        with open(out_file_path, "w", encoding="utf-8") as f:
            f.write(output.stdout)
            if output.stderr:
                # Filter out noisy OpenMP / BLAS infos but keep real errors
                stderr_lines = [
                    line for line in output.stderr.splitlines()
                    if "OMP:" not in line and "OpenMP" not in line and line.strip()
                ]
                if stderr_lines:
                    f.write("\n--- STDERR ---\n")
                    f.write("\n".join(stderr_lines))
                    print(f"Stderr present for {py_file} (see .out)")

        print(f"Completed {filename} - files saved in '{molecule_folder}'")

    print(f"\n{total_new_files} new Python files created")
    print(f"All files organized in '{main_results_folder}' with subfolders for each geometry")

def predict_2rdm_tensor(model, X, norb):
    """
    Numeric predictions from a fitted PySRRegressor, reshaped to 2-RDM tensors.
    X: (n_samples, n_features) e.g., occupations
    Returns: (n_samples, norb, norb, norb, norb)
    """
    y_pred = model.predict(X)   # (n_samples, norb**4)
    return y_pred.reshape(len(X), norb, norb, norb, norb)

def best_equations_tensor(model, norb):
    """
    Symbolic 'best' equations from PySR for each output, reshaped to a 4-D tensor.
    Returns: (norb, norb, norb, norb) array of strings (SymPy format).
    """
    # Helper to get best row (as Series-like) for output i
    def _best_row(i=None):
        # Preferred API
        try:
            row = model.get_best(i)
            # model.get_best may return a DataFrame row or dict-like
            return row
        except Exception:
            pass
        # Fallback to equations_ attribute
        eqs = model.equations_
        if isinstance(eqs, list):
            df = eqs[i]
        else:
            df = eqs
        return df.sort_values("loss").iloc[0]

    # Number of outputs
    try:
        n_out = model.nout_
    except Exception:
        # Infer from equations_ or last fit
        eqs = model.equations_
        n_out = len(eqs) if isinstance(eqs, list) else 1

    # Extract each best equation as a string (SymPy if available)
    eq_strings = []
    for i in range(n_out):
        row = _best_row(i if n_out > 1 else None)
        if isinstance(row, dict):
            sym = row.get("sympy_format") or row.get("equation") or str(row)
        else:
            # pandas Series
            sym = row["sympy_format"] if "sympy_format" in row else row.get("equation", str(row))
        eq_strings.append(str(sym))

    # Reshape to (norb, norb, norb, norb)
    if len(eq_strings) != norb**4:
        raise ValueError(
            f"PySR produced {len(eq_strings)} outputs, but norb**4 = {norb**4}. "
            "Ensure you trained with y reshaped to (n_samples, norb**4)."
        )
    return np.array(eq_strings, dtype=object).reshape(norb, norb, norb, norb)

def run_regression():
    mol_name = get_molecule_name(TEMPLATE)
    calc_base_dir =f"{mol_name}_calculations"

    file_n_list = []
    file_rdm2_no_list = []

    for root, dirs, files in os.walk(calc_base_dir):
        for file in files:
            if file.endswith("_occ_spin_summed.npy"):
                file_n_list.append(os.path.join(root, file))
            elif file.endswith("_rdm2_no.npy"):
                file_rdm2_no_list.append(os.path.join(root, file))

    file_n_list = natsorted(file_n_list)
    file_rdm2_no_list = natsorted(file_rdm2_no_list)

    n_data = np.array([np.load(fname) for fname in file_n_list])
    rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

    n_samples, norb, _, _, _ = rdm2_no_data.shape
    assert n_data.shape[0] == n_samples, "X and y sample counts differ"
    assert n_data.shape[1] == norb, "Occupations length must match norb"

    #y_reshaped = rdm2_no_data.reshape(n_samples, norb**4)
    Y_symm, pairs, M = compress_batch_2rdm_antisym_only(rdm2_no_data) 
    # keep an index map just in case
    idx_map = list(np.ndindex(norb, norb, norb, norb))  # linear -> (p,q,r,s)

    def multi_output_symbolic_regression(X, Y):
        model = PySRRegressor(
            niterations=50,
            populations=30,
            maxsize=7,
            maxdepth=10,
            binary_operators=["*"],
            unary_operators=["sqrt"],
        )
        model.fit(X, Y)  # X: (n_samples, norb), Y: (n_samples, norb**4)
        return model

    model = multi_output_symbolic_regression(n_data, Y_symm)
    # 1) Numeric predictions on training (or new) X: Very important to calculate errors with the final results!!
    Yhat_comp = model.predict(n_data)  # (N, M*M)
    rdm2_pred = expand_batch_2rdm_antisym_only(Yhat_comp, n_data.shape[1], pairs, M)
    
    #Symbolic best-fit formulas for each (p,q,r,s):
    G_eq = best_equations_pair_grid(model, M)                 # (M, M)
    eq_tensor = expand_equations_to_2rdm_antisym_only(G_eq, n_data.shape[1], pairs)
    #eq_tensor = best_equations_tensor(model, norb)           # shape: (norb, norb, norb, norb)

    return model, Yhat_comp, rdm2_pred, eq_tensor

if __name__ == "__main__":
    run_files_organized()
    model, Yhat_comp, rdm2_pred, eq_tensor = run_regression()

    # Save regression results
    np.save("Yhat_comp.npy", Yhat_comp)
    np.save("rdm2_pred.npy", rdm2_pred)
    np.save("eq_tensor.npy", eq_tensor)
    with open("best_equations.log", "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")

