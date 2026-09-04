"""SyNOF pipeline: generate reference RDMs, then learn a symbolic 2-RDM model.

Both stages are selected in config.py:
  DATA_BACKEND     "pyscf_fci" (exact FCI) or "quantum_package" (CIPSI/TREXIO)
  REGRESSION_MODE  "element"   independent law per 2-RDM element (historical)
                   "jklblock"  symbolic laws for the off-diagonal J/K/L blocks

  python main.py
"""
from synof.config import *
from synof.calculations import run_files_organized
from synof.utils import normalize_data_backend, normalize_regression_mode


def _require_regression_dependencies():
    """Fail before an expensive scan when the SR environment is absent."""
    from importlib.util import find_spec

    missing = [name for name in ("natsort", "pysr") if find_spec(name) is None]
    if missing:
        raise RuntimeError(
            "The regression stage requires the symbolic-regression "
            f"environment. Missing packages: {', '.join(missing)}. Activate "
            "the 'synof' conda environment before running python main.py."
        )


def _run_elementwise_regression(backend):
    """Historical workflow: one symbolic law per symmetry-unique 2-RDM element."""
    import os
    import numpy as np

    from synof.plotting import (
        plot_diagonal_rdm_elements_only,
        plot_energies_and_frobenius,
        plot_individual_rdm_elements,
    )
    from synof.regression import run_regression
    from synof.template import TEMPLATE
    from synof.utils import get_calculation_directory

    model, Yhat_tensor, eq_tensor = run_regression()

    print("\nSaving regression results...")
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=MOLECULE, basis=BASIS, backend=backend
    )
    yhat_path = os.path.join(calculation_dir, "Yhat_tensor.npy")
    equations_path = os.path.join(calculation_dir, "eq_tensor.npy")
    equations_log_path = os.path.join(calculation_dir, "best_equations.log")
    np.save(yhat_path, Yhat_tensor)
    np.save(equations_path, eq_tensor)
    with open(equations_log_path, "w", encoding="utf-8") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    print(f"Saved: {yhat_path}")
    print(f"Saved: {equations_path}")
    print(f"Saved: {equations_log_path}")

    plot_energies_and_frobenius(Yhat_tensor, basis=BASIS)
    plot_diagonal_rdm_elements_only(Yhat_tensor, eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor, eq_tensor, basis=BASIS)
    return model, Yhat_tensor, eq_tensor


def _run_jkl_block_regression():
    """Fit the off-diagonal J/K/L block laws and reconstruct/diagnose them."""
    from plot_block_energy import run_jkl_block_postprocessing
    from synof.regression import run_jkl_block_discovery

    results = run_jkl_block_discovery(molecule=MOLECULE, basis=BASIS)
    for variant in ("raw", "clean"):
        run_jkl_block_postprocessing(
            results, molecule=MOLECULE, basis=BASIS, expression_variant=variant
        )
    return results


def main():
    backend = normalize_data_backend(DATA_BACKEND)
    mode = normalize_regression_mode(REGRESSION_MODE)

    print("=" * 60)
    print("RDM CALCULATION PIPELINE")
    print("=" * 60)
    print("Configuration:")
    print(f"  - Geometry points: {POINTS}")
    print(f"  - R range: {R_MIN} - {R_MAX} Angstrom")
    print(f"  - Basis set: {BASIS}")
    print(f"  - Molecule: {MOLECULE}")
    print(f"  - Data backend: {backend}")
    print(f"  - Regression mode: {mode}")
    print("=" * 60)

    _require_regression_dependencies()
    calculation_dir = run_files_organized(backend=backend)
    if calculation_dir:
        print(f"Dataset ready: {calculation_dir}")

    if mode == "jklblock":
        _run_jkl_block_regression()
    else:
        _run_elementwise_regression(backend)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
