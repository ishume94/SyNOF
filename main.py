from synof.config import *
from synof.calculations import run_files_organized
from synof.regression import run_regression
from synof.analysis import *
from synof.plotting import (
    plot_energies_and_frobenius, plot_diagonal_rdm_elements_only,
    plot_individual_rdm_elements,
)
from synof.plotting_blocks import plot_jkl_diagnosis, plot_block_regression
from synof.regression_blocks import run_block_regression, validate_block_config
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
    
    if REGRESSION_MODE not in {"element", "jkl", "jkl_nonjkl"}:
        raise ValueError("REGRESSION_MODE must be element, jkl, or jkl_nonjkl")
    if REGRESSION_MODE != "element":
        validate_block_config()
    run_files_organized()
    plot_jkl_diagnosis(basis=BASIS)
    if REGRESSION_MODE == "element":
        model, Yhat_tensor, eq_tensor = run_regression()
    else:
        model, Yhat_tensor, eq_tensor = run_block_regression() #run_block_regression(load_saved=True) #Use for saved results or in case something failed!!
        plot_block_regression(model)

    # Save regression results
    print("\nSaving regression results...")
    np.save("Yhat_tensor.npy", Yhat_tensor)
    np.save("eq_tensor.npy", eq_tensor)
    with open("best_equations.log", "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    
    plot_energies_and_frobenius(Yhat_tensor)
    plot_diagonal_rdm_elements_only(Yhat_tensor,eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor,eq_tensor, basis=BASIS)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
