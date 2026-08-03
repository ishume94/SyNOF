import os 
import numpy as np 

from synof.utils import get_calculation_name
from synof.template import TEMPLATE
from natsort import natsorted
from pysr import PySRRegressor
from synof.config import *
from synof.regression import predict_2rdm_tensor, best_equations_tensor
from synof.analysis import *
from synof.plotting import plot_energies_and_frobenius,plot_interactive_equations,plot_diagonal_rdm_elements_only,plot_individual_rdm_elements

#The idea is to load the saved regression results and plot them for runs that didn't finish or that broke on compute canada.
#Sometimes the loss is already very low and we just want to visualize the results befor the calculation is fully done or in case of a crash.

model = PySRRegressor.from_file(
    run_directory="outputs/20251115_180411_fvM2v5"
)

print("\n" + "=" * 60)
print("Starting symbolic regression...")
print("=" * 60)

mol_name = get_calculation_name(TEMPLATE)
calc_base_dir =f"{mol_name}_calculations"
file_n_list = []
file_rdm2_no_list = []

for root, dirs, files in os.walk(calc_base_dir):
    for file in files:
        if file.endswith("_occ_spin_summed.npy"):
            file_n_list.append(os.path.join(root, file))
        elif file.endswith("_rdm2_no.npy"):
             file_rdm2_no_list.append(os.path.join(root, file))

file_n_list = natsorted(file_n_list)
file_rdm2_no_list = natsorted(file_rdm2_no_list)

print(f"Found {len(file_n_list)} occupation files")
print(f"Found {len(file_rdm2_no_list)} 2-RDM files")

n_data = np.array([np.load(fname) for fname in file_n_list])
rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

n_samples, norb, _, _, _ = rdm2_no_data.shape
assert n_data.shape[0] == n_samples, "X and y sample counts differ"
assert n_data.shape[1] == norb, "Occupations length must match norb"

print(f"Data shape: {n_samples} samples, {norb} orbitals")
# Now reuse our existing utilities to get the predicted 2-RDM tensor and best equations:
Yhat_tensor = predict_2rdm_tensor(model, n_data, norb)   # (n_samples, norb, norb, norb, norb)
eq_tensor   = best_equations_tensor(model, norb)         # (norb, norb, norb, norb)

# Save regression results
print("\nSaving regression results...")
np.save("Yhat_tensor.npy", Yhat_tensor)
np.save("eq_tensor.npy", eq_tensor)
with open("best_equations.log", "w") as f:
    for idx in np.ndindex(eq_tensor.shape):
        f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")

plot_energies_and_frobenius(Yhat_tensor)
plot_interactive_equations(Yhat_tensor, eq_tensor, basis=BASIS)
plot_diagonal_rdm_elements_only(Yhat_tensor,eq_tensor, basis=BASIS)
plot_individual_rdm_elements(Yhat_tensor,eq_tensor, basis=BASIS)
