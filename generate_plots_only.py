# generate_plots_only.py
import os
import numpy as np
from synof.plotting import plot_energies_and_frobenius,plot_diagonal_rdm_elements_only,plot_individual_rdm_elements
from synof.config import BASIS
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory

if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING PLOTS FROM SAVED RESULTS")
    print("=" * 60)
    
    # Load the saved predicted 2-RDM tensor
    calculation_dir = get_calculation_directory(TEMPLATE, basis=BASIS)
    yhat_path = os.path.join(calculation_dir, "Yhat_tensor.npy")
    equations_path = os.path.join(calculation_dir, "eq_tensor.npy")
    try:
        Yhat_tensor = np.load(yhat_path)
        eq_tensor = np.load(equations_path, allow_pickle=True)
        print(f"Loaded {yhat_path} with shape: {Yhat_tensor.shape}")
    except FileNotFoundError:
        print(f"Error: saved regression tensors not found in {calculation_dir}!")
        print("Please run the full pipeline first to generate regression results.")
        exit(1)
    
    # Generate all plots
    plot_energies_and_frobenius(Yhat_tensor, basis=BASIS)
    plot_diagonal_rdm_elements_only(Yhat_tensor,eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor,eq_tensor, basis=BASIS)

    print("\n" + "=" * 60)
    print("PLOTS GENERATED SUCCESSFULLY!")
    print("=" * 60)
