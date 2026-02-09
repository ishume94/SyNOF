import numpy as np 
import os 

from synof.config import BASIS
from synof.template import TEMPLATE 
from synof.utils import get_molecule_name 
from natsort import natsorted
from synof.calculations import _parse_R_from_folder,_build_integrals_no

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