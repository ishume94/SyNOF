import os
import subprocess
import signal

from pyexpat import model
import numpy as np
from pyscf import gto, scf, fci
from natsort import natsorted
import pandas as pd
import matplotlib.pyplot as plt
from pysr import PySRRegressor
from template import TEMPLATE
from utils import get_molecule_name

# ========== FIXED PARAMETERS - No user input required ==========
POINTS = 10  # Fixed number of geometry points
R_MIN = 0.5  # Minimum R value in Angstrom
R_MAX = 5.0  # Maximum R value in Angstrom
BASIS = "sto-3g"  # Basis set "6-31g" "sto-3g"

# Scan settings - using fixed parameters
R_values = np.linspace(R_MIN, R_MAX, POINTS)  # Angstrom

def unflatten_to_2rdm(vec, norb):
    return vec.reshape(norb, norb, norb, norb)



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





def plot_energies_and_frobenius(Yhat_tensor, basis=BASIS):
    """
    Produces:
      (1) E_FCI(R), E_from_FCI_2RDM(R), E_from_pred_2RDM(R)
      (2) Frobenius norm difference vs R
    """
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)
    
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
    print("Saved: energies_comparison.png")

    # Plot 2: Frobenius norm
    plt.figure()
    plt.plot(R_frob, frob)
    plt.xlabel("R (Å)")
    plt.ylabel(r"$\|\Gamma_{\mathrm{FCI}} - \Gamma_{\mathrm{pred}}\|_F$")
    plt.tight_layout()
    plt.savefig("frobenius_comparison.png", dpi=300)
    print("Saved: frobenius_comparison.png")

    # Plot 3: Sanity Check (2RDM from FCI in NO calculated energy vs FCI energy)
    plt.figure()
    plt.plot(R_fci, E_fci_ref, label="E(FCI) from PySCF")
    plt.plot(R_fci, E_from_2rdm, "--", label="E from FCI 2-RDM (NO)")
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Sanity_Check.png", dpi=300)
    print("Saved: Sanity_Check.png")

    plt.figure()
    plt.plot(R_fci, np.abs(E_fci_ref-E_pred), label="|E(FCI) - E(pred)|")
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Errors.png", dpi=300)
    print("Saved: Errors.png")

    plt.figure()
    plt.plot(R_fci, np.abs(E_fci_ref-E_from_2rdm), label="|E(FCI) - E(2RDM_{NO})|")
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Error-Sanity.png", dpi=300)
    print("Saved: Error-Sanity.png")
    
    print("All plots generated successfully!")

if __name__ == "__main__":
    print("=" * 60)
    print("RDM CALCULATION PIPELINE")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Geometry points: {POINTS}")
    print(f"  - R range: {R_MIN} - {R_MAX} Angstrom")
    print(f"  - Basis set: {BASIS}")
    print("=" * 60)
    
    run_files_organized()
    model, Yhat_tensor, eq_tensor = run_regression()

    # Save regression results
    print("\nSaving regression results...")
    np.save("Yhat_tensor.npy", Yhat_tensor)
    np.save("eq_tensor.npy", eq_tensor)
    with open("best_equations.log", "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    print("Saved: Yhat_tensor.npy")
    print("Saved: eq_tensor.npy")
    print("Saved: best_equations.log")
    
    # Optional: plot energies and Frobenius differences
    plot_energies_and_frobenius(Yhat_tensor)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
