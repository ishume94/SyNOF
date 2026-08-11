"""Rebuild and plot tensors from an explicitly selected saved PySR run.

The molecular data and all outputs follow ``MOLECULE``/``BASIS`` in
``config.py``. The checkpoint path remains explicit because a PySR run cannot
be inferred safely from the basis name alone.
"""

import argparse
import os

import numpy as np

from synof.config import BASIS
from synof.regression import (
    best_equations_tensor,
    load_regression_data,
    predict_2rdm_tensor,
)
from synof.plotting import (
    plot_diagonal_rdm_elements_only,
    plot_energies_and_frobenius,
    plot_individual_rdm_elements,
)
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory


def main(run_directory):
    # Keep CLI help and module imports lightweight; PySR initializes Julia.
    from pysr import PySRRegressor

    model = PySRRegressor.from_file(run_directory=run_directory)

    print("\n" + "=" * 60)
    print("Loading saved symbolic-regression model...")
    print(f"PySR run: {run_directory}")
    print("=" * 60)

    n_data, _, norb = load_regression_data(basis=BASIS)
    calculation_dir = get_calculation_directory(TEMPLATE, basis=BASIS)
    Yhat_tensor = predict_2rdm_tensor(model, n_data, norb)
    eq_tensor = best_equations_tensor(model, norb)

    yhat_path = os.path.join(calculation_dir, "Yhat_tensor.npy")
    equations_path = os.path.join(calculation_dir, "eq_tensor.npy")
    equations_log_path = os.path.join(
        calculation_dir, "best_equations.log"
    )
    np.save(yhat_path, Yhat_tensor)
    np.save(equations_path, eq_tensor)
    with open(equations_log_path, "w", encoding="utf-8") as handle:
        for index in np.ndindex(eq_tensor.shape):
            handle.write(f"rdm2_no{index} = {eq_tensor[index]}\n")
    print(f"Saved: {yhat_path}")
    print(f"Saved: {equations_path}")
    print(f"Saved: {equations_log_path}")

    plot_energies_and_frobenius(Yhat_tensor, basis=BASIS)
    plot_diagonal_rdm_elements_only(
        Yhat_tensor, eq_tensor, basis=BASIS
    )
    plot_individual_rdm_elements(Yhat_tensor, eq_tensor, basis=BASIS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Load one saved PySR run and plot it against the dataset selected "
            "by MOLECULE and BASIS in config.py."
        )
    )
    parser.add_argument(
        "run_directory",
        help="PySR run directory containing the saved Hall of Fame",
    )
    arguments = parser.parse_args()
    main(arguments.run_directory)
