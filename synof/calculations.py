import os 
import subprocess
import numpy as np 
from pyscf import gto

from .utils import (
    ensure_calculation_manifest,
    get_calculation_directory,
    get_calculation_name,
    normalize_data_backend,
)
from .template import TEMPLATE, generate_atom_geometry
from .config import POINTS, R_MIN, R_MAX, BASIS, MOLECULE, RDM2_SYM_TOL
from .config import USE_MOM
from .config import GAUGE_FIX_DEGENERATE, GAUGE_DEGENERACY_RTOL
from .config import DATA_BACKEND, DOCI_ORBITALS

R_values = np.linspace(R_MIN, R_MAX, POINTS)


def _geometry_data_present(molecule_folder):
    required_suffixes = (
        "_occ_spin_summed.npy",
        "_rdm2_no.npy",
        "_energies.npy",
    )
    files = os.listdir(molecule_folder) if os.path.isdir(molecule_folder) else []
    return all(
        any(filename.endswith(suffix) for filename in files)
        for suffix in required_suffixes
    )


def run_files_organized(backend=None):
    selected_backend = normalize_data_backend(backend)
    if selected_backend == "quantum_package":
        # Delayed import keeps the historical PySCF generator lightweight and
        # avoids a module cycle through the shared geometry definitions.
        from .quantum_package import run_quantum_package_scan
        return run_quantum_package_scan()

    mol_name = get_calculation_name(TEMPLATE)
    backend = normalize_data_backend(backend if backend is not None else DATA_BACKEND)
    # DOCI is defined in the basis where the wavefunction is seniority zero, so
    # a Pipek-Mezey rotation inside a degenerate block would break the exact
    # J/K/L structure. Never gauge-fix a DOCI dataset.
    gauge_fix = False if backend == "pyscf_doci" else GAUGE_FIX_DEGENERATE
    main_results_folder = get_calculation_directory(
        TEMPLATE, molecule=MOLECULE, basis=BASIS, backend=backend
    )
    ensure_calculation_manifest(
        main_results_folder, TEMPLATE, molecule=MOLECULE, basis=BASIS,
        backend=backend,
        extra={
            "points": int(POINTS),
            "r_min_angstrom": float(R_MIN),
            "r_max_angstrom": float(R_MAX),
        },
    )

    total_new_files = 0

    print(f"Starting calculations for {POINTS} geometry points")
    print(f"R range: {R_MIN} to {R_MAX} Angstrom")
    print(f"Basis set: {BASIS}")
    print(f"Dataset directory: {main_results_folder}")
    print("-" * 60)

    for i, R in enumerate(R_values, 1):
        filename = f"{mol_name}_{R:.4f}".replace(".", "_")
        molecule_folder = os.path.join(main_results_folder, filename)
        os.makedirs(molecule_folder, exist_ok=True)

        py_file = os.path.join(molecule_folder, filename + ".py")

        if not os.path.exists(py_file):
            # Generate atom geometry for this R value
            atom_spec = generate_atom_geometry(R, molecule=MOLECULE)
            
            with open(py_file, "w") as f:
                f.write(TEMPLATE.format(
                    R=R,
                    ATOM_SPEC=atom_spec,
                    NAME=filename,
                    BASIS=BASIS,
                    RDM2_SYM_TOL=RDM2_SYM_TOL,
                    USE_MOM=USE_MOM,
                    GAUGE_FIX_DEGENERATE=gauge_fix,
                    GAUGE_DEGENERACY_RTOL=GAUGE_DEGENERACY_RTOL,
                    DATA_BACKEND=backend,
                    DOCI_ORBITALS=DOCI_ORBITALS
                ))
            total_new_files += 1

        if _geometry_data_present(molecule_folder):
            print(f"[{i}/{POINTS}] Skipping {py_file} (data already present)")
            continue

        print(f"[{i}/{POINTS}] Running {py_file}...")
        output = subprocess.run(
            ["python", py_file],
            capture_output=True,
            text=True
        )

        out_file_path = os.path.join(molecule_folder, filename + ".out")
        with open(out_file_path, "w", encoding="utf-8") as f:
            f.write(output.stdout)
            if output.stderr:
                stderr_lines = [
                    line for line in output.stderr.splitlines()
                    if "OMP:" not in line and "OpenMP" not in line and line.strip()
                ]
                if stderr_lines:
                    f.write("\n--- STDERR ---\n")
                    f.write("\n".join(stderr_lines))
                    print(f"  Warning: Stderr present for {py_file} (see .out)")

        print(f"  Completed - files saved in '{molecule_folder}'")

    print("-" * 60)
    print(f"{total_new_files} new Python files created")
    print(f"All files organized in '{main_results_folder}' with subfolders for each geometry")
    return main_results_folder


def _build_mol(R, mol_name, basis, molecule=None):
    """
    Build molecule using the geometry generator function.
    """
    geometry_mode = MOLECULE if molecule is None else str(molecule)
    atom_spec = generate_atom_geometry(R, molecule=geometry_mode)
    
    return gto.M(
        atom=atom_spec,
        basis=basis,
        charge=0,
        spin=0,
        verbose=0,
    )

def _build_integrals_no(R, C_no, mol_name, basis, molecule=None):
    """
    Build one- and two-electron integrals in the natural orbital basis.
    C_no: (nao, norb) AO->NO
    Returns: E_nuc, h1_no[p,q], eri_no[p,q,r,s]
    """
    mol = _build_mol(R, mol_name, basis, molecule=molecule)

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
