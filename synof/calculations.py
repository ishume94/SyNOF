import json
import os
import subprocess
import numpy as np 
from pyscf import gto

from .utils import get_molecule_name
from . import config as cfg
from .template import TEMPLATE, TEMPLATE_INT, generate_atom_geometry
from .config import POINTS, R_MIN, R_MAX, BASIS, MOLECULE, RDM2_SYM_TOL, PASS_INTEGRALS

R_values = np.linspace(R_MIN, R_MAX, POINTS)


def _pass_integrals_enabled():
    return bool(PASS_INTEGRALS)


def _active_template():
    return TEMPLATE_INT if _pass_integrals_enabled() else TEMPLATE


def _geometry_data_present(molecule_folder):
    required_suffixes = [
        "_occ_spin_summed.npy",
        "_rdm2_no.npy",
        "_jkl_blocks.npz",
        "_energies.npy",
    ]
    if cfg.REGRESSION_MODE != "element":
        required_suffixes.append("_mutual_info.npy")
    if _pass_integrals_enabled():
        required_suffixes.extend(("_h_no.npy", "_g_no.npy"))

    files = os.listdir(molecule_folder) if os.path.isdir(molecule_folder) else []
    return all(
        any(filename.endswith(suffix) for filename in files)
        for suffix in required_suffixes
    )


def run_files_organized():
    mol_name = get_molecule_name(TEMPLATE)
    main_results_folder = f"{mol_name}_calculations"
    os.makedirs(main_results_folder, exist_ok=True)
    template = _active_template()

    total_new_files = 0

    print(f"Starting calculations for {POINTS} geometry points")
    print(f"R range: {R_MIN} to {R_MAX} Angstrom")
    print(f"Basis set: {BASIS}")
    print("-" * 60)

    for i, R in enumerate(R_values, 1):
        filename = f"{mol_name}_{R:.4f}".replace(".", "_")
        molecule_folder = os.path.join(main_results_folder, filename)
        os.makedirs(molecule_folder, exist_ok=True)

        py_file = os.path.join(molecule_folder, filename + ".py")
        data_present = _geometry_data_present(molecule_folder)

        if not os.path.exists(py_file) or (_pass_integrals_enabled() and not data_present):
            # Generate atom geometry for this R value
            atom_spec = generate_atom_geometry(R, molecule=MOLECULE)
            
            with open(py_file, "w") as f:
                f.write(template.format(
                    R=R,
                    ATOM_SPEC=atom_spec,
                    NAME=filename, 
                    BASIS=BASIS,
                    RDM2_SYM_TOL=RDM2_SYM_TOL,
                    REGRESSION_MODE=cfg.REGRESSION_MODE,
                    USE_MOM=cfg.USE_MOM,
                    GAUGE_FIX_DEGENERATE=cfg.GAUGE_FIX_DEGENERATE,
                    GAUGE_DEGENERACY_RTOL=cfg.GAUGE_DEGENERACY_RTOL,
                ))
            total_new_files += 1

        if data_present:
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

def _build_mol(R, mol_name, basis, geometry_folder=None):
    """
    Build molecule using the geometry generator function.
    """
    if geometry_folder is not None:
        with open(os.path.join(geometry_folder, f"{mol_name}_geometry.json")) as f:
            inputs = json.load(f)
        return gto.M(
            atom=inputs["atom"], unit=inputs["unit"], basis=inputs["basis"],
            charge=inputs["charge"], spin=inputs["spin"], verbose=0,
        )
    atom_spec = generate_atom_geometry(R, molecule=MOLECULE)

    return gto.M(
        atom=atom_spec,
        basis=basis,
        charge=0,
        spin=0,
        verbose=0,
    )

def _build_integrals_no(R, C_no, mol_name, basis, geometry_folder=None):
    """
    Build one- and two-electron integrals in the natural orbital basis.
    C_no: (nao, norb) AO->NO
    geometry_folder: use saved molecular inputs instead of the rounded R label.
    Returns: E_nuc, h1_no[p,q], eri_no[p,q,r,s]
    """
    mol = _build_mol(R, mol_name, basis, geometry_folder=geometry_folder)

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
