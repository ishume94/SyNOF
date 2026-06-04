"""Plot E(FCI) vs the energy from the recovered full-tensor equation.

The per-element energy plot (energies_comparison.png) is driven by a Yhat_tensor:
a predicted 2-RDM at every geometry, contracted with the NO-basis integrals. This
script builds that Yhat_tensor from the single delta-gated law instead. It rebuilds
the exact (X) the regression saw via _full_tensor_dataset, evaluates the equation in
<mol>_calculations/full_tensor_equation.log on every (p,q,r,s) x geometry row (as
verify_full_tensor_equation.py does), reshapes the predictions into the 2-RDM tensor,
contracts to E(R) with compute_energy_from_predicted_2rdm, and plots it against E(FCI).

Writes <mol>_calculations/plots/full_tensor_energy.png. The per-element
energies_comparison.png is left untouched.

Usage:
  python plot_full_tensor_energy.py
"""
import os
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

from synof.utils import get_molecule_name
from synof.template import TEMPLATE
from synof.regression import load_regression_data, _full_tensor_dataset
from synof.analysis import (
    compute_energy_from_fci_2rdm,
    compute_energy_from_predicted_2rdm,
)


def _equation_to_tensor(eq_str, X, names, n_samples, norb):
    syms = sp.symbols(names)
    expr = sp.sympify(eq_str, locals=dict(zip(names, syms)))
    pred = sp.lambdify(syms, expr, "numpy")(*[X[:, i] for i in range(X.shape[1])])
    pred = np.broadcast_to(np.asarray(pred, dtype=float), (X.shape[0],))
    tensor = np.array(pred).reshape(norb, norb, norb, norb, n_samples)
    return np.moveaxis(tensor, -1, 0)


def main():
    n_data, rdm2_no_data, _ = load_regression_data()
    occ_mean = n_data.mean(0)
    X, _, names, _ = _full_tensor_dataset(n_data, rdm2_no_data, occ_mean)
    n_samples, norb = n_data.shape

    mol_name = get_molecule_name(TEMPLATE)
    log_path = os.path.join(f"{mol_name}_calculations", "full_tensor_equation.log")
    with open(log_path) as fh:
        eq_str = fh.read().strip().split("=", 1)[1].strip()

    Yhat_tensor = _equation_to_tensor(eq_str, X, names, n_samples, norb)

    R, E_fci_ref, _ = compute_energy_from_fci_2rdm()
    R_pred, E_pred = compute_energy_from_predicted_2rdm(Yhat_tensor)
    assert np.allclose(R, R_pred), "Inconsistent R grids."

    resid = np.abs(E_pred - E_fci_ref)
    print(f"equation: {eq_str}")
    print(f"max|E_pred - E_FCI|  = {resid.max():.3e} Ha")
    print(f"mean|E_pred - E_FCI| = {resid.mean():.3e} Ha")

    plots_dir = os.path.join(f"{mol_name}_calculations", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plt.figure()
    plt.plot(R, E_fci_ref, label="E(FCI)", linewidth=3)
    plt.plot(R, E_pred, "--", label="E(full-tensor eq.)", linewidth=3)
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.title(f"{mol_name}: energy from full-tensor equation")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(plots_dir, "full_tensor_energy.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
