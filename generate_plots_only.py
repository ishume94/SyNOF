# generate_plots_only.py
import numpy as np
from synof.plotting import plot_energies_and_frobenius,plot_interactive_equations,plot_diagonal_rdm_elements_only,plot_individual_rdm_elements
from synof.config import BASIS

if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING PLOTS FROM SAVED RESULTS")
    print("=" * 60)
    
    # Load the saved predicted 2-RDM tensor
    try:
        Yhat_tensor = np.load("Yhat_tensor.npy")
        eq_tensor = np.load("eq_tensor.npy",allow_pickle=True)
        print(f"Loaded Yhat_tensor.npy with shape: {Yhat_tensor.shape}")
    except FileNotFoundError:
        print("Error: Yhat_tensor.npy not found!")
        print("Please run the full pipeline first to generate regression results.")
        exit(1)
    
    # Generate all plots
    plot_energies_and_frobenius(Yhat_tensor, basis=BASIS)
    plot_interactive_equations(Yhat_tensor, eq_tensor, basis=BASIS)
    plot_diagonal_rdm_elements_only(Yhat_tensor,eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor,eq_tensor, basis=BASIS)

    print("\n" + "=" * 60)
    print("PLOTS GENERATED SUCCESSFULLY!")
    print("=" * 60)
