from synof.config import *
from synof.calculations import run_files_organized
from synof.regression import run_regression
from synof.analysis import *
from synof.plotting import plot_energies_and_frobenius,plot_interactive_equations,plot_diagonal_rdm_elements_only,plot_individual_rdm_elements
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
    np.save("Yhat_tensor.npy", Yhat_tensor)
    np.save("eq_tensor.npy", eq_tensor)
    with open("best_equations.log", "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    
    plot_energies_and_frobenius(Yhat_tensor)
    #plot_interactive_equations(Yhat_tensor, eq_tensor, basis=BASIS) #Interactive plots are not as useful for larger molecules. Maybe we need to get rid of them.
    plot_diagonal_rdm_elements_only(Yhat_tensor,eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor,eq_tensor, basis=BASIS)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
