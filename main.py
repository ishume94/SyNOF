from synof.config import *
from synof.calculations import run_files_organized


def _require_cumulant_dependencies():
    """Fail before an expensive QP scan when regression packages are absent."""
    from importlib.util import find_spec

    missing = [name for name in ("natsort", "pysr") if find_spec(name) is None]
    if missing:
        raise RuntimeError(
            "CUMULANT=True requires the symbolic-regression environment. "
            f"Missing packages: {', '.join(missing)}. Activate the 'synof' "
            "conda environment before running python main.py."
        )


def run_full_index_cumulant_discovery(**kwargs):
    """Import the PySR workflow only when cumulant mode actually runs."""
    from synof.full_index_cumulant_discovery import (
        run_full_index_cumulant_discovery as discover,
    )
    return discover(**kwargs)


def _run_legacy_elementwise_pipeline():
    """Run the historical independent-element regression workflow."""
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

    run_files_organized(backend=DATA_BACKEND)
    model, Yhat_tensor, eq_tensor = run_regression()

    print("\nSaving regression results...")
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=MOLECULE, basis=BASIS, backend=DATA_BACKEND
    )
    yhat_path = os.path.join(calculation_dir, "Yhat_tensor.npy")
    equations_path = os.path.join(calculation_dir, "eq_tensor.npy")
    equations_log_path = os.path.join(calculation_dir, "best_equations.log")
    np.save(yhat_path, Yhat_tensor)
    np.save(equations_path, eq_tensor)
    with open(equations_log_path, "w") as f:
        for idx in np.ndindex(eq_tensor.shape):
            f.write(f"rdm2_no{idx} = {eq_tensor[idx]}\n")
    print(f"Saved: {yhat_path}")
    print(f"Saved: {equations_path}")
    print(f"Saved: {equations_log_path}")

    plot_energies_and_frobenius(Yhat_tensor, basis=BASIS)
    plot_diagonal_rdm_elements_only(Yhat_tensor, eq_tensor, basis=BASIS)
    plot_individual_rdm_elements(Yhat_tensor, eq_tensor, basis=BASIS)
    return model, Yhat_tensor, eq_tensor


def _run_cumulant_pipeline():
    """Generate QP data and fit the 22-feature full-index cumulant law."""
    import json
    import os

    from synof.utils import normalize_basis_name

    _require_cumulant_dependencies()
    calculation_dir = run_files_organized(backend="quantum_package")
    print(f"Validated Quantum Package dataset: {calculation_dir}")
    result_path = os.path.join(
        calculation_dir,
        "index_discovery",
        FULL_INDEX_OUTPUT_SUBDIR,
        "global_mse",
        "full_index_cumulant_results.json",
    )
    if os.path.isfile(result_path):
        with open(result_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        reusable = (
            payload.get("status") == "complete"
            and payload.get("data_backend") == "quantum_package"
            and payload.get("geometry_mode") == str(MOLECULE)
            and normalize_basis_name(payload.get("basis", ""))
            == normalize_basis_name(BASIS)
            and payload.get("weighting", {}).get("mode") == "global_mse"
            and payload.get("feature_schema", {}).get("policy")
            == "exact_22_input_holes_cp_schema"
            and int(payload.get("feature_schema", {}).get("count", -1)) == 22
        )
        if reusable:
            print(f"Completed cumulant result already exists: {result_path}")
            return payload
        raise FileExistsError(
            "The cumulant output directory contains an incomplete or "
            f"incompatible run: {os.path.dirname(result_path)}"
        )
    return run_full_index_cumulant_discovery(
        molecule=MOLECULE,
        basis=BASIS,
        backend="quantum_package",
        weighting="global_mse",
        # Retain energy, trace, contraction, symmetry, and SDP diagnostics
        # without creating O(n_orb^4) individual plots twice per expression.
        compact_postprocessing=True,
    )


def main():
    print("=" * 60)
    print("RDM CALCULATION PIPELINE")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Geometry points: {POINTS}")
    print(f"  - R range: {R_MIN} - {R_MAX} Angstrom")
    print(f"  - Basis set: {BASIS}")
    print(f"  - Molecule: {MOLECULE}")
    effective_backend = "quantum_package" if CUMULANT else DATA_BACKEND
    print(f"  - Data backend: {effective_backend}")
    print(f"  - Cumulant mode: {bool(CUMULANT)}")
    print("=" * 60)
    if CUMULANT:
        _run_cumulant_pipeline()
    else:
        _run_legacy_elementwise_pipeline()

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
