def generate_atom_geometry(R):
    """
    Generate atom geometry string based on R value.
    Modify this function to change molecular geometry.
    """
    # Example for H2 
    # return f"""H  0.000000  0.000000  0.000000
    # H  0.000000  0.000000  {R}"""

    # Example for H4
    return f"""H  0.000000  0.000000  {-1.5*R}
    H  0.000000  0.000000  {-0.5*R}
    H  0.000000  0.000000  {0.5*R}
    H  0.000000  0.000000  {1.5*R}"""
    
    # For Be2, use this instead:
    # return f"""Be  0.000000  0.000000  0.000000
# Be  0.000000  0.000000  {R}"""


# ========== FullCI-RDM generation RHF reference ==========
TEMPLATE = '''
import os
import numpy as np
from pyscf import gto, scf, fci

# --- User-configurable inputs for this job ---
charge = 0
multiplicity = 1
basis = "{BASIS}"
title = "{NAME}".split('_')[0]
molecule_name = "{NAME}"

R = {R}  # Distance parameter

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

# --- RHF reference ---
mf = scf.RHF(mol)
mf.conv_tol = 1e-10
mf.kernel()

# --- FCI on RHF MOs ---
cisolver = fci.FCI(mol, mf.mo_coeff)
e_fci, fcivec = cisolver.kernel()

norb = mf.mo_coeff.shape[1]
nelec = mol.nelec

# --- RDMs in the MO basis ---
rdm1_mo = cisolver.make_rdm1(fcivec, norb, nelec)
rdm2_mo = cisolver.make_rdm2(fcivec, norb, nelec)

# --- Natural orbitals: diagonalize 1-RDM ---
occ, U = np.linalg.eigh(rdm1_mo)

# Consistency checks
rdm1_no = U.conj().T @ rdm1_mo @ U

# Rotate 2-RDM to NO basis:
rdm2_no = np.einsum('pi,qj,pqrs,rk,sl->ijkl', U.conj(), U.conj(), rdm2_mo, U, U, optimize=True)
tol = 1e-10
rdm2_no[np.abs(rdm2_no) < tol] = 0.0

# --- Natural orbital coefficients in AO basis ---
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
print(occ)
print("Natural orbital occupations (per spin):")
print(occ / 2.0)

# --- Save results ---
main_folder = title + "_calculations"
molecule_folder = os.path.join(main_folder, molecule_name)
os.makedirs(molecule_folder, exist_ok=True)

np.save(os.path.join(molecule_folder, title + "_C_mo.npy"), C_mo)
np.save(os.path.join(molecule_folder, title + "_C_no.npy"), C_no)
np.save(os.path.join(molecule_folder, title + "_U_mo2no.npy"), U)
np.save(os.path.join(molecule_folder, title + "_occ_spin_summed.npy"), occ)
np.save(os.path.join(molecule_folder, title + "_occ_per_spin.npy"), occ / 2.0)
np.save(os.path.join(molecule_folder, title + "_rdm1_mo.npy"), rdm1_mo)
np.save(os.path.join(molecule_folder, title + "_rdm1_no.npy"), rdm1_no)
np.save(os.path.join(molecule_folder, title + "_rdm2_mo.npy"), rdm2_mo)
np.save(os.path.join(molecule_folder, title + "_rdm2_no.npy"), rdm2_no)
np.save(os.path.join(molecule_folder, title + "_energies.npy"),
        np.array([E_rhf, E_fci], dtype=float))
'''