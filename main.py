from synof.config import *
from synof.calculations import run_files_organized
from synof.regression import run_regression
from synof.analysis import *
from synof.plotting import plot_energies_and_frobenius,plot_diagonal_rdm_elements_only,plot_individual_rdm_elements
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory
import os
import numpy as np

if __name__ == "__main__":
    print("=" * 60)
    print("RDM CALCULATION PIPELINE")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Geometry points: {POINTS}")
    print(f"  - R range: {R_MIN} - {R_MAX} Angstrom")
    print(f"  - Basis set: {BASIS}")
    print(f"  - Molecule: {MOLECULE}")
    print("=" * 60)
    
    run_files_organized()
    model, Yhat_tensor, eq_tensor = run_regression()

    # Save regression results
    print("\nSaving regression results...")
    calculation_dir = get_calculation_directory(TEMPLATE, basis=BASIS)
    yhat_path = os.path.join(calculation_dir, "Yhat_tensor.npy")
    equations_path = os.path.join(calculation_dir, "eq_tensor.npy")
    equations_log_path = os.path.join(calculation_dir, "best_equations.log")
    np.save(yhat_path, Yhat_tensor)
    np.save(equations_path, eq_tensor)
    with open(equations_log_path, "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    print(f"Saved: {yhat_path}")
    print(f"Saved: {equations_path}")
    print(f"Saved: {equations_log_path}")
    
    plot_energies_and_frobenius(Yhat_tensor, basis=BASIS)
    plot_diagonal_rdm_elements_only(Yhat_tensor,eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor,eq_tensor, basis=BASIS)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
