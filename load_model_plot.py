import os
import numpy as np 

from natsort import natsorted
from pysr import PySRRegressor
from synof.config import *
from synof.utils import get_molecule_name
from synof.template import TEMPLATE
from synof.regression import (
    _check_file_alignment,
    _integral_feature_names,
    _select_integral_features,
    predict_2rdm_tensor,
    best_equations_tensor,
)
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

mol_name = get_molecule_name(TEMPLATE)
calc_base_dir = f"{mol_name}_calculations"
pass_integrals = bool(PASS_INTEGRALS)

file_n_list = []
file_rdm2_no_list = []
file_h_no_list = []
file_g_no_list = []

for root, dirs, files in os.walk(calc_base_dir):
    for file in files:
        if file.endswith("_occ_spin_summed.npy"):
            file_n_list.append(os.path.join(root, file))
        elif file.endswith("_rdm2_no.npy"):
            file_rdm2_no_list.append(os.path.join(root, file))
        elif file.endswith("_h_no.npy"):
            file_h_no_list.append(os.path.join(root, file))
        elif file.endswith("_g_no.npy"):
            file_g_no_list.append(os.path.join(root, file))

file_n_list = natsorted(file_n_list)
file_rdm2_no_list = natsorted(file_rdm2_no_list)
file_h_no_list = natsorted(file_h_no_list)
file_g_no_list = natsorted(file_g_no_list)

print(f"Found {len(file_n_list)} occupation files")
print(f"Found {len(file_rdm2_no_list)} 2-RDM files")
if pass_integrals:
    print(f"Found {len(file_h_no_list)} one-body integral files")
    print(f"Found {len(file_g_no_list)} two-body integral files")

n_data = np.array([np.load(fname) for fname in file_n_list])
rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

n_samples, norb, _, _, _ = rdm2_no_data.shape
assert n_data.shape[0] == n_samples, "X and y sample counts differ"
assert n_data.shape[1] == norb, "Occupations length must match norb"

if pass_integrals:
    _check_file_alignment(file_n_list, file_h_no_list, "One-body integral")
    _check_file_alignment(file_n_list, file_g_no_list, "Two-body integral")

    h_no_data = np.array([np.load(fname) for fname in file_h_no_list])
    g_no_data = np.array([np.load(fname) for fname in file_g_no_list])
    h_no_data = np.real_if_close(h_no_data, tol=1000)
    g_no_data = np.real_if_close(g_no_data, tol=1000)

    if np.iscomplexobj(h_no_data) or np.iscomplexobj(g_no_data):
        raise ValueError(
            "Integral data contains non-negligible imaginary components; "
            "PySR prediction inputs must be real."
        )

    expected_h_shape = (n_samples, norb, norb)
    expected_g_shape = (n_samples, norb, norb, norb, norb)
    assert h_no_data.shape == expected_h_shape, (
        f"One-body integral shape {h_no_data.shape} != {expected_h_shape}"
    )
    assert g_no_data.shape == expected_g_shape, (
        f"Two-body integral shape {g_no_data.shape} != {expected_g_shape}"
    )

    h_features, g_features = _select_integral_features(h_no_data, g_no_data, norb)
    integral_feature_names = _integral_feature_names(norb)
    assert h_features.shape[1] + g_features.shape[1] == len(integral_feature_names)

    n_data = np.concatenate([n_data, h_features, g_features], axis=1)
    print(f"One-body integral tensor shape: {h_no_data.shape}")
    print(f"Two-body integral tensor shape: {g_no_data.shape}")
    print(f"Symmetry-reduced h features: {h_features.shape}")
    print(f"Symmetry-reduced g features: {g_features.shape}")

print(f"Data shape: {n_samples} samples, {norb} orbitals, {n_data.shape[1]} inputs")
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
