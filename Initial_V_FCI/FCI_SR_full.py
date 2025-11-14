from pyexpat import model
import numpy as np
import os
import subprocess
import signal
from pyscf import gto, scf, fci
from natsort import natsorted
import pandas as pd
import matplotlib.pyplot as plt
from pysr import PySRRegressor

# ========== FullCI-RDM generation RHF reference ==========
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

TEMPLATE = '''
import os
import numpy as np
import pickle
from pyscf import gto, scf, fci
from pyscf.scf import addons as scf_addons

# --- User-configurable inputs for this job ---
charge = 0
multiplicity = 1
basis = "{BASIS}"
title = "{NAME}".split('_')[0]
molecule_name = "{NAME}"

R = {R}  # Distance parameter

# --- Folders for saving data ---
main_folder = title + "_calculations"
molecule_folder = os.path.join(main_folder, molecule_name)
os.makedirs(molecule_folder, exist_ok=True)

prev_mol_file = os.path.join(main_folder, title + "_prev_mol.pkl")
prev_Cmo_file = os.path.join(main_folder, title + "_prev_C_mo.npy")

# --- Build molecule ---
spin = multiplicity - 1
mol = gto.Mole()
# --- Build molecule ---
spin = multiplicity - 1          # number of unpaired electrons
mol = gto.Mole()
mol.build(
    atom = f"""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  {R}
H  0.000000  0.000000  2*{R}
H  0.000000  0.000000  3*{R}
""",
    unit = "Angstrom",
    charge = charge,
    spin = spin,
    basis = basis,
    verbose = 4
)

# --- RHF reference with sequential MOM initialization ---
if os.path.exists(prev_mol_file) and os.path.exists(prev_Cmo_file):
    # Load previous geometry and its RHF MOs
    with open(prev_mol_file, "rb") as f:
        mol_prev = pickle.load(f)
    C_mo_prev = np.load(prev_Cmo_file)

    # Project previous MOs onto current AO basis
    mo_init = scf_addons.project_mo_nr2nr(mol_prev, C_mo_prev, mol)

    # Simple closed-shell occupation (ground-state-like)
    nmo = mo_init.shape[1]
    nocc = mol.nelec[0]
    occ_init = np.zeros(nmo)
    occ_init[:nocc] = 1.0

    # MOM with projected orbitals
    mf = scf_addons.mom(scf.RHF(mol), mo_init, occ_init)
else:
    # First geometry: normal RHF
    mf = scf.RHF(mol)

mf.conv_tol = 1e-10
mf.kernel()

# Save current mol and MOs for the next geometry
with open(prev_mol_file, "wb") as f:
    pickle.dump(mol, f)
np.save(prev_Cmo_file, mf.mo_coeff)

# --- FCI on RHF MOs ---
cisolver = fci.FCI(mol, mf.mo_coeff)
e_fci, fcivec = cisolver.kernel()

norb = mf.mo_coeff.shape[1]
nelec = mol.nelec

# --- RDMs in the MO basis ---
rdm1_mo = cisolver.make_rdm1(fcivec, norb, nelec)
rdm2_mo = cisolver.make_rdm2(fcivec, norb, nelec)

# --- Natural orbitals: diagonalize 1-RDM (NO sorting disabled) ---
occ, U = np.linalg.eigh(rdm1_mo)
# >>> NO sorting removed ON PURPOSE <<<

# NO-basis 1-RDM
rdm1_no = U.conj().T @ rdm1_mo @ U

# NO-basis 2-RDM
rdm2_no = np.einsum(
    'pi,qj,pqrs,rk,sl->ijkl',
    U.conj(), U.conj(), rdm2_mo, U, U,
    optimize=True
)
tol = 1e-10
rdm2_no[np.abs(rdm2_no) < tol] = 0.0

# Natural orbital coefficients in AO basis
C_mo = mf.mo_coeff
C_no = C_mo @ U

# --- Energies ---
E_rhf = mf.e_tot
E_fci = e_fci

print("--- Results ---")
print("Geometry R =", R)
print("E(RHF) =", E_rhf)
print("E(FCI) =", E_fci)
print("1-RDM (MO basis):")
print(rdm1_mo)
print("1-RDM (NO basis):")
print(rdm1_no)
print("2-RDM (NO basis):")
print(rdm2_no)
print("Natural occupations:")
print(occ)

# --- Save results ---
np.save(os.path.join(molecule_folder, title + "_C_mo.npy"), C_mo)
np.save(os.path.join(molecule_folder, title + "_C_no.npy"), C_no)
np.save(os.path.join(molecule_folder, title + "_U_mo2no.npy"), U)
np.save(os.path.join(molecule_folder, title + "_occ.npy"), occ)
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
R_values = np.linspace(0.5, 5.0, points)  # Angstrom
BASIS = "sto-3g" # Basis set "6-31g" "sto-3g"

def get_molecule_name(template):
    return "H4"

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
            maxsize=14,
            maxdepth=20,
            binary_operators=["*","+", "-", "/"],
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
############ For analysis:
# ================== Post-processing helpers ==================

def _parse_R_from_folder(folder, mol_name):
    """
    In run_files_organized we name folders as:
        f"{mol_name}_{R:.4f}".replace('.', '_')
    This reverses that.
    """
    prefix = mol_name + "_"
    if not folder.startswith(prefix):
        raise ValueError(f"Cannot parse R from folder name '{folder}'")
    s = folder[len(prefix):]        # e.g. "0_8000"
    parts = s.split("_")
    if len(parts) >= 2:
        R_str = parts[0] + "." + parts[1]
    else:
        R_str = s.replace("_", ".")
    return float(R_str)


def _build_mol(R, mol_name, basis):
    """Assumes a homonuclear diatomic X2 along z."""
    atom_sym = "".join([c for c in mol_name if c.isalpha()])
    return gto.M(
        atom=f"{atom_sym} 0.0 0.0 0.0; {atom_sym} 0.0 0.0 {R}",
        basis=basis,
        charge=0,
        spin=0,
        verbose=0,
    )


def _build_integrals_no(R, C_no, mol_name, basis):
    """
    Build one- and two-electron integrals in the natural orbital basis.
    C_no: (nao, norb) AO->NO
    Returns: E_nuc, h1_no[p,q], eri_no[p,q,r,s]
    """
    mol = _build_mol(R, mol_name, basis)

    h_core_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")  # (nao, nao)
    eri_ao = mol.intor("int2e")                                  # (nao, nao, nao, nao)
    E_nuc = mol.energy_nuc()

    h1_no = C_no.T @ h_core_ao @ C_no
    eri_no = np.einsum(
        "pi,qj,rk,sl,pqrs->ijkl",
        C_no, C_no, C_no, C_no, eri_ao,
        optimize=True,
    )

    return E_nuc, h1_no, eri_no


def _energy_from_rdm(E_nuc, h1_no, eri_no, rdm1_no, rdm2_no):
    """
    Energy from spin-summed 1-RDM and 2-RDM in spatial NO basis:
    E = E_nuc + Σ_pq h_pq γ_pq + 1/2 Σ_pqrs (pq|rs) Γ_pqrs
    """
    one_e = np.einsum("pq,pq->", h1_no, rdm1_no)
    two_e = 0.5 * np.einsum("pqrs,pqrs->", eri_no, rdm2_no)
    return E_nuc + one_e + two_e


def compute_energy_from_fci_2rdm(basis=BASIS):
    """
    For each geometry:
      - load FCI 2-RDM (NO basis), 1-RDM (NO basis), C_no, and reference energies
      - compute energy from (rdm1_no, rdm2_no)
    Returns:
      R           : (n,) geometry values
      E_fci_ref   : (n,) FCI energies from PySCF (as saved)
      E_from_2rdm : (n,) energies reconstructed from FCI RDMs
    """
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"

    rdm2_files = []
    rdm1_files = []
    Cno_files = []
    E_files = []

    for root, _, files in os.walk(base):
        for f in files:
            path = os.path.join(root, f)
            if f.endswith("_rdm2_no.npy"):
                rdm2_files.append(path)
            elif f.endswith("_rdm1_no.npy"):
                rdm1_files.append(path)
            elif f.endswith("_C_no.npy"):
                Cno_files.append(path)
            elif f.endswith("_energies.npy"):
                E_files.append(path)

    rdm2_files = natsorted(rdm2_files)
    rdm1_files = natsorted(rdm1_files)
    Cno_files  = natsorted(Cno_files)
    E_files    = natsorted(E_files)

    assert len(rdm2_files) == len(rdm1_files) == len(Cno_files) == len(E_files), \
        "Mismatch in number of data files per geometry."

    R_list = []
    E_fci_ref = []
    E_from_2rdm = []

    for f_rdm2, f_rdm1, f_Cno, f_E in zip(rdm2_files, rdm1_files, Cno_files, E_files):
        folder = os.path.basename(os.path.dirname(f_rdm2))
        R = _parse_R_from_folder(folder, mol_name)

        rdm2_no = np.load(f_rdm2)
        rdm1_no = np.load(f_rdm1)
        C_no = np.load(f_Cno)
        E_arr = np.load(f_E)  # [E_rhf, E_fci]

        E_nuc, h1_no, eri_no = _build_integrals_no(R, C_no, mol_name, basis)
        E_rec = _energy_from_rdm(E_nuc, h1_no, eri_no, rdm1_no, rdm2_no)

        R_list.append(R)
        E_fci_ref.append(float(E_arr[1]))
        E_from_2rdm.append(E_rec)

    return (
        np.array(R_list),
        np.array(E_fci_ref),
        np.array(E_from_2rdm),
    )


def compute_energy_from_predicted_2rdm(Yhat_tensor, basis=BASIS):
    """
    For each geometry i:
      - use predicted 2-RDM: Yhat_tensor[i]
      - use saved NO occupations (spin-summed) as diagonal 1-RDM in NO basis
      - use corresponding C_no to build integrals
    Returns:
      R           : (n,)
      E_pred      : (n,)
    """
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"

    occ_files = []
    Cno_files = []

    for root, _, files in os.walk(base):
        for f in files:
            path = os.path.join(root, f)
            if f.endswith("_occ_spin_summed.npy"):
                occ_files.append(path)
            elif f.endswith("_C_no.npy"):
                Cno_files.append(path)

    occ_files = natsorted(occ_files)
    Cno_files = natsorted(Cno_files)

    n_samples = Yhat_tensor.shape[0]
    assert len(occ_files) == len(Cno_files) == n_samples, \
        "Mismatch between prediction count and available occupation/C_no files."

    R_list = []
    E_pred = []

    for i, (f_occ, f_Cno) in enumerate(zip(occ_files, Cno_files)):
        folder = os.path.basename(os.path.dirname(f_occ))
        R = _parse_R_from_folder(folder, mol_name)

        occ = np.load(f_occ)        # spin-summed occupations [0..2]
        C_no = np.load(f_Cno)
        rdm1_no_pred = np.diag(occ) # natural orbital basis

        rdm2_no_pred = Yhat_tensor[i]

        E_nuc, h1_no, eri_no = _build_integrals_no(R, C_no, mol_name, basis)
        E_val = _energy_from_rdm(E_nuc, h1_no, eri_no, rdm1_no_pred, rdm2_no_pred)

        R_list.append(R)
        E_pred.append(E_val)

    return np.array(R_list), np.array(E_pred)


def compute_frobenius_diff(Yhat_tensor):
    """
    Frobenius norm || Γ_FCI - Γ_pred ||_F at each geometry.
    Assumes:
      - FCI 2-RDMs in NO basis saved as *_rdm2_no.npy
      - Yhat_tensor aligned with the same sorted geometry order.
    Returns:
      R        : (n,)
      diff_F   : (n,)
    """
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"

    rdm2_files = []
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith("_rdm2_no.npy"):
                rdm2_files.append(os.path.join(root, f))

    rdm2_files = natsorted(rdm2_files)
    rdm2_fci = np.array([np.load(f) for f in rdm2_files])

    assert rdm2_fci.shape == Yhat_tensor.shape, \
        "Shape mismatch between FCI and predicted 2-RDM tensors."

    R_list = []
    diff_list = []

    for i, f_rdm2 in enumerate(rdm2_files):
        folder = os.path.basename(os.path.dirname(f_rdm2))
        R = _parse_R_from_folder(folder, mol_name)
        R_list.append(R)

        diff = rdm2_fci[i] - Yhat_tensor[i]
        diff_list.append(np.linalg.norm(diff))

    return np.array(R_list), np.array(diff_list)


def plot_energies_and_frobenius(Yhat_tensor, basis=BASIS):
    """
    Produces:
      (1) E_FCI(R), E_from_FCI_2RDM(R), E_from_pred_2RDM(R)
      (2) Frobenius norm difference vs R
    """
    R_fci, E_fci_ref, E_from_2rdm = compute_energy_from_fci_2rdm(basis=basis)
    R_pred, E_pred = compute_energy_from_predicted_2rdm(Yhat_tensor, basis=basis)
    R_frob, frob = compute_frobenius_diff(Yhat_tensor)

    # Basic consistency check (same grid)
    assert np.allclose(R_fci, R_pred) and np.allclose(R_fci, R_frob), \
        "Inconsistent R grids between datasets."

    # Plot 1: energies
    plt.figure()
    plt.plot(R_fci, E_fci_ref, label="E(FCI) from PySCF")
    #plt.plot(R_fci, E_from_2rdm, "--", label="E from FCI 2-RDM (NO)")
    plt.plot(R_fci, E_pred, "--", label="E from predicted 2-RDM")
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("energies_comparison.png", dpi=300)

    # Plot 2: Frobenius norm
    plt.figure()
    plt.plot(R_frob, frob)
    plt.xlabel("R (Å)")
    plt.ylabel(r"$\|\Gamma_{\mathrm{FCI}} - \Gamma_{\mathrm{pred}}\|_F$")
    plt.tight_layout()
    plt.savefig("frobenius_comparison.png", dpi=300)

    # Plot 3: Sanity Check (2RDM from FCI in NO calculated energy vs FCI energy)
    plt.figure()
    plt.plot(R_fci, E_fci_ref, label="E(FCI) from PySCF")
    plt.plot(R_fci, E_from_2rdm, "--", label="E from FCI 2-RDM (NO)")
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Sanity_Check.png", dpi=300)

    plt.figure()
    plt.plot(R_fci, np.abs(E_fci_ref-E_pred), label="|E(FCI) - E(pred)|")
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Errors.png", dpi=300)

    plt.figure()
    plt.plot(R_fci, np.abs(E_fci_ref-E_from_2rdm), label="|E(FCI) - E(2RDM_{NO})|")
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Error-Sanity.png", dpi=300)

if __name__ == "__main__":
    run_files_organized()
    model, Yhat_tensor, eq_tensor = run_regression()

    # Save regression results
    np.save("Yhat_tensor.npy", Yhat_tensor)
    np.save("eq_tensor.npy", eq_tensor)
    with open("best_equations.log", "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    # Optional: plot energies and Frobenius differences
    plot_energies_and_frobenius(Yhat_tensor)
