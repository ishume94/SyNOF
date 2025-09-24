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
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  {R}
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
BASIS = "6-311g"

def get_molecule_name(template):
    return "H2"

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

    def multi_output_symbolic_regression(X, y):
        n_samples = X.shape[0]
        n_features = y.shape[1]
        n_outputs = n_features * n_features
        y_reshaped = np.zeros((n_samples, n_outputs))
        
        output_indices = []
        idx = 0
        for j in range(n_features):
            for i in range(n_features):
                y_reshaped[:, idx] = y[:, j, j, i, i]
                output_indices.append((j, i))
                idx += 1
         
        model = PySRRegressor(
            niterations=50,
            populations=30,
            maxsize=7,
            maxdepth=10,
            binary_operators=["*"],
            unary_operators=["sqrt"],
        )
        model.fit(X, y_reshaped)
        return model

    model1 = multi_output_symbolic_regression(n_data, rdm2_no_data)
    
    return model1

if __name__ == "__main__":
    run_files_organized()
    model = run_regression()
