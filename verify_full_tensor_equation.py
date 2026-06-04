"""Check the recovered full-tensor equation against the FCI 2-RDM.

Rebuilds the exact (X, y) the regression saw via _full_tensor_dataset, reads the
equation written to <mol>_calculations/full_tensor_equation.log, evaluates it over
every (index tuple, geometry) row, and prints max/mean |pred - D|. It just parses
and evaluates the string, so it works for any algebraic form PySR returns.

Usage:
  python verify_full_tensor_equation.py
"""
import os
import numpy as np
import sympy as sp

from synof.utils import get_molecule_name
from synof.template import TEMPLATE
from synof.regression import load_regression_data, _full_tensor_dataset


def main():
    n_data, rdm2_no_data, _ = load_regression_data()
    occ_mean = n_data.mean(0)
    X, y, names, _ = _full_tensor_dataset(n_data, rdm2_no_data, occ_mean)

    log_path = os.path.join(f"{get_molecule_name(TEMPLATE)}_calculations",
                            "full_tensor_equation.log")
    with open(log_path) as fh:
        eq_str = fh.read().strip().split("=", 1)[1].strip()

    syms = sp.symbols(names)
    expr = sp.sympify(eq_str, locals=dict(zip(names, syms)))
    pred = sp.lambdify(syms, expr, "numpy")(*[X[:, i] for i in range(X.shape[1])])
    pred = np.broadcast_to(np.asarray(pred, dtype=float), y.shape)

    resid = np.abs(pred - y)
    print(f"equation: {eq_str}")
    print(f"rows = {y.size}   nonzero D = {int((np.abs(y) > 1e-8).sum())}")
    print(f"max|pred - D|  = {resid.max():.3e}")
    print(f"mean|pred - D| = {resid.mean():.3e}")


if __name__ == "__main__":
    main()
