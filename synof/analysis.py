import json
import numpy as np 
import os 

from synof.config import BASIS
from synof.template import TEMPLATE 
from synof.utils import (
    get_calculation_directory,
    get_calculation_name,
    walk_calculation_dataset,
)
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


def _geometry_parameter(folder, mol_name):
    """Prefer the exact saved scan parameter over the rounded folder label."""
    result_path = os.path.join(folder, "geometry_result.json")
    if os.path.isfile(result_path):
        with open(result_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("R_angstrom") is not None:
            return float(payload["R_angstrom"])
    return _parse_R_from_folder(os.path.basename(folder), mol_name)


def _load_or_build_integrals(
        folder, R, C_no, mol_name, basis, molecule=None):
    """Use solver-native saved NO integrals, with the legacy PySCF fallback."""
    candidates = [
        os.path.join(folder, filename)
        for filename in os.listdir(folder)
        if filename.endswith("_integrals_no.npz")
    ]
    if len(candidates) > 1:
        raise ValueError(f"multiple saved integral files in '{folder}'")
    if candidates:
        with np.load(candidates[0]) as archive:
            return (
                float(np.asarray(archive["E_nuc"])),
                np.asarray(archive["h1_no"]),
                np.asarray(archive["eri_no"]),
            )
    return _build_integrals_no(
        R, C_no, mol_name, basis, molecule=molecule
    )


def _geometry_file_records(base, suffixes):
    """Collect required files by geometry directory, never by list position."""
    records = []
    for root, _, files in walk_calculation_dataset(base):
        matched = {}
        for suffix in suffixes:
            candidates = [
                os.path.join(root, filename)
                for filename in files if filename.endswith(suffix)
            ]
            if len(candidates) > 1:
                raise ValueError(
                    f"multiple files ending with {suffix!r} in '{root}'"
                )
            if candidates:
                matched[suffix] = candidates[0]
        if not matched:
            continue
        missing = [suffix for suffix in suffixes if suffix not in matched]
        if missing:
            raise ValueError(
                f"geometry '{os.path.relpath(root, base)}' is missing "
                f"required files {missing}"
            )
        records.append((os.path.relpath(root, base), root, matched))
    records = natsorted(records, key=lambda record: record[0])
    if not records:
        raise FileNotFoundError(
            f"no complete geometry records found under '{base}'"
        )
    return records


def compute_energy_from_fci_2rdm(basis=BASIS, molecule=None, backend=None):
    """
    For each geometry:
      - load FCI 2-RDM (NO basis), 1-RDM (NO basis), C_no, and reference energies
      - compute energy from (rdm1_no, rdm2_no)
    Returns:
      R           : (n,) geometry values
      E_fci_ref   : (n,) FCI energies from PySCF (as saved)
      E_from_2rdm : (n,) energies reconstructed from FCI RDMs
    """
    mol_name = get_calculation_name(TEMPLATE, molecule=molecule)
    base = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=backend
    )

    suffixes = (
        "_rdm2_no.npy", "_rdm1_no.npy", "_C_no.npy", "_energies.npy"
    )
    records = _geometry_file_records(base, suffixes)

    R_list = []
    E_fci_ref = []
    E_from_2rdm = []

    for _, geometry_folder, files in records:
        R = _geometry_parameter(geometry_folder, mol_name)

        rdm2_no = np.load(files["_rdm2_no.npy"])
        rdm1_no = np.load(files["_rdm1_no.npy"])
        C_no = np.load(files["_C_no.npy"])
        E_arr = np.load(files["_energies.npy"])

        E_nuc, h1_no, eri_no = _load_or_build_integrals(
            geometry_folder, R, C_no, mol_name, basis, molecule=molecule
        )
        E_rec = _energy_from_rdm(E_nuc, h1_no, eri_no, rdm1_no, rdm2_no)

        R_list.append(R)
        E_fci_ref.append(float(E_arr[1]))
        E_from_2rdm.append(E_rec)

    return (
        np.array(R_list),
        np.array(E_fci_ref),
        np.array(E_from_2rdm),
    )


def compute_energy_from_thresholded_fci_2rdm(
        threshold, basis=BASIS, all_r=False, molecule=None, backend=None):
    """
    For each geometry:
      - load the saved FullCI 1-RDM, 2-RDM, C_no, and reference energies
      - set 2-RDM elements with abs(value) < threshold to zero
        If all_r is True, an element is zeroed only when it is below the
        threshold for every geometry in the R grid.
      - compute the energy from the threshold-pruned 2-RDM
    Returns:
      R              : (n,) geometry values
      E_fci_ref      : (n,) reference FCI energies from PySCF
      E_thresholded  : (n,) energies from threshold-pruned FullCI 2-RDMs
      zeroed_counts  : (n,) number of zeroed 2-RDM elements per geometry
      total_counts   : (n,) total number of 2-RDM elements per geometry
    """
    if threshold < 0:
        raise ValueError("threshold must be >= 0.")

    mol_name = get_calculation_name(TEMPLATE, molecule=molecule)
    base = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=backend
    )

    suffixes = (
        "_rdm2_no.npy", "_rdm1_no.npy", "_C_no.npy", "_energies.npy"
    )
    records = _geometry_file_records(base, suffixes)
    rdm2_tensor = np.array([
        np.load(files["_rdm2_no.npy"])
        for _, _, files in records
    ])
    if all_r:
        zero_masks = np.broadcast_to(
            np.all(np.abs(rdm2_tensor) < threshold, axis=0),
            rdm2_tensor.shape,
        )
    else:
        zero_masks = np.abs(rdm2_tensor) < threshold

    R_list = []
    E_fci_ref = []
    E_thresholded = []
    zeroed_counts = []
    total_counts = []

    for i, (_, geometry_folder, files) in enumerate(records):
        R = _geometry_parameter(geometry_folder, mol_name)

        rdm2_no = rdm2_tensor[i]
        rdm1_no = np.load(files["_rdm1_no.npy"])
        C_no = np.load(files["_C_no.npy"])
        E_arr = np.load(files["_energies.npy"])

        zero_mask = zero_masks[i]
        rdm2_thresholded = rdm2_no.copy()
        rdm2_thresholded[zero_mask] = 0.0

        E_nuc, h1_no, eri_no = _load_or_build_integrals(
            geometry_folder, R, C_no, mol_name, basis, molecule=molecule
        )
        E_rec = _energy_from_rdm(E_nuc, h1_no, eri_no, rdm1_no, rdm2_thresholded)

        R_list.append(R)
        E_fci_ref.append(float(E_arr[1]))
        E_thresholded.append(E_rec)
        zeroed_counts.append(int(np.count_nonzero(zero_mask)))
        total_counts.append(int(rdm2_no.size))

    return (
        np.array(R_list, dtype=float),
        np.array(E_fci_ref, dtype=float),
        np.array(E_thresholded, dtype=float),
        np.array(zeroed_counts, dtype=int),
        np.array(total_counts, dtype=int),
    )


def compute_energy_from_predicted_2rdm(
        Yhat_tensor, basis=BASIS, molecule=None, backend=None):
    """
    For each geometry i:
      - use predicted 2-RDM: Yhat_tensor[i]
      - use saved NO occupations (spin-summed) as diagonal 1-RDM in NO basis
      - use corresponding C_no to build integrals
    Returns:
      R           : (n,)
      E_pred      : (n,)
    """
    mol_name = get_calculation_name(TEMPLATE, molecule=molecule)
    base = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=backend
    )

    records = _geometry_file_records(
        base, ("_occ_spin_summed.npy", "_C_no.npy")
    )

    n_samples = Yhat_tensor.shape[0]
    if len(records) != n_samples:
        raise ValueError(
            f"prediction count {n_samples} != available geometry count "
            f"{len(records)}"
        )

    R_list = []
    E_pred = []

    for i, (_, geometry_folder, files) in enumerate(records):
        R = _geometry_parameter(geometry_folder, mol_name)

        occ = np.load(files["_occ_spin_summed.npy"])
        C_no = np.load(files["_C_no.npy"])
        rdm1_no_pred = np.diag(occ) # natural orbital basis

        rdm2_no_pred = Yhat_tensor[i]

        E_nuc, h1_no, eri_no = _load_or_build_integrals(
            geometry_folder, R, C_no, mol_name, basis, molecule=molecule
        )
        E_val = _energy_from_rdm(E_nuc, h1_no, eri_no, rdm1_no_pred, rdm2_no_pred)

        R_list.append(R)
        E_pred.append(E_val)

    return np.array(R_list), np.array(E_pred)


def compute_frobenius_diff(
        Yhat_tensor, molecule=None, basis=BASIS, backend=None):
    """
    Frobenius norm || Γ_FCI - Γ_pred ||_F at each geometry.
    Assumes:
      - FCI 2-RDMs in NO basis saved as *_rdm2_no.npy
      - Yhat_tensor aligned with the same sorted geometry order.
    Returns:
      R        : (n,)
      diff_F   : (n,)
    """
    mol_name = get_calculation_name(TEMPLATE, molecule=molecule)
    base = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=backend
    )

    records = _geometry_file_records(base, ("_rdm2_no.npy",))
    rdm2_fci = np.array([
        np.load(files["_rdm2_no.npy"])
        for _, _, files in records
    ])

    assert rdm2_fci.shape == Yhat_tensor.shape, \
        "Shape mismatch between FCI and predicted 2-RDM tensors."

    R_list = []
    diff_list = []

    for i, (_, geometry_folder, _) in enumerate(records):
        R = _geometry_parameter(geometry_folder, mol_name)
        R_list.append(R)

        diff = rdm2_fci[i] - Yhat_tensor[i]
        diff_list.append(np.linalg.norm(diff))

    return np.array(R_list), np.array(diff_list)
