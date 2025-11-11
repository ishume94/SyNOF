from pyexpat import model
import numpy as np
import os
import subprocess
import signal
from pyscf import gto, scf, fci
from natsort import natsorted
import pandas as pd
from pysr import PySRRegressor

# ========== FullCI-RDM generation UHF reference ==========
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
He  0.000000  0.000000  0.000000
He  0.000000  0.000000  {R}
""",
    unit = "Angstrom",
    charge = charge,
    spin = spin,
    basis = basis,
    verbose = 4
)

# --- UHF reference ---
mf = scf.UHF(mol)
mf.conv_tol = 1e-10
mf.kernel()

# --- FCI on UHF MOs ---
cisolver = fci.FCI(mol, mf.mo_coeff)
e_fci, fcivec = cisolver.kernel()

norb = mf.mo_coeff.shape[1]  # number of spatial orbitals
nelec = mol.nelec            # (n_alpha, n_beta)

dm1 = cisolver.make_rdm1(fcivec, norb, nelec)

#
# alpha and beta 1-particle density matrices
#
dm1a, dm1b = cisolver.make_rdm1s(fcivec, norb, nelec)
assert(np.allclose(dm1a+dm1b, dm1))

#
# Spin-traced 1 and 2-particle density matrices
#
dm1, dm2 = cisolver.make_rdm12(fcivec, norb, nelec)

#
# alpha and beta 1-particle density matrices
# For 2-particle density matrix,
# dm2aa corresponds to alpha spin for both 1st electron and 2nd electron
# dm2ab corresponds to alpha spin for 1st electron and beta spin for 2nd electron
# dm2bb corresponds to beta spin for both 1st electron and 2nd electron
#
(dm1a, dm1b), (dm2aa,dm2ab,dm2bb) = cisolver.make_rdm12s(fcivec, norb, (nelec_a,nelec_b))
assert(np.allclose(dm2aa+dm2ab+dm2ab.transpose(2,3,0,1)+dm2bb, dm2))

# --- Natural orbitals: diagonalize 1-RDM ---
# dm1 is spin-traced (eigs in [0, 2]);
occ_a, U_A = np.linalg.eigh(dm1a)   # columns of U are eigenvectors in MO basis
occ_b, U_B = np.linalg.eigh(dm1b)   # columns of U are eigenvectors in MO basis


# Consistency checks
rdm1_no_a = U_A.conj().T @ dm1a @ U_A   # should be ~ diagonal with 'occ_a'
rdm1_no_b = U_B.conj().T @ dm1b @ U_B   # should be ~ diagonal with 'occ_b'

# Rotate 2-RDM to NO basis: 
# If C_NO = C_MO @ U (new orbitals expressed in old basis),
# then a_i^†(NO) = Σ_p U_[p i] a_p^†(MO),
# so Γ_NO[i j k l] = U*_[p i] U*_[q j] Γ_MO[p q r s] U_[r k] U_[s l].
rdm2_no = np.einsum('pi,qj,pqrs,rk,sl->ijkl', U.conj(), U.conj(), rdm2_mo, U, U, optimize=True)
tol = 1e-10
rdm2_no[np.abs(rdm2_no) < tol] = 0.0
#Need to double check this expression!!!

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
R_values = np.linspace(0.1, 5.0, points)  # Angstrom
BASIS = "6-31g"

def get_molecule_name(template):
    return "He2"

def unflatten_to_2rdm(vec, norb):
    return vec.reshape(norb, norb, norb, norb)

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

    y_reshaped = rdm2_no_data.reshape(n_samples, norb**4)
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

    model = multi_output_symbolic_regression(n_data, y_reshaped)
    # 1) Numeric predictions on training (or new) X: Very important to calculate errors with the final results!!
    Yhat_tensor = predict_2rdm_tensor(model, n_data, norb)   # shape: (n_samples, norb, norb, norb, norb)
    #Symbolic best-fit formulas for each (p,q,r,s):
    eq_tensor = best_equations_tensor(model, norb)           # shape: (norb, norb, norb, norb)

    return model, Yhat_tensor, eq_tensor

if __name__ == "__main__":
    run_files_organized()
    model, Yhat_tensor, eq_tensor = run_regression()

    # Save regression results
    np.save("Yhat_tensor.npy", Yhat_tensor)
    np.save("eq_tensor.npy", eq_tensor)
    with open("best_equations.log", "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")

