"""Fit one joint off-diagonal J/K/|L| law with Kronecker deltas."""

import argparse

from synof.jkl_delta_cumulant_discovery import (
    run_jkl_delta_cumulant_discovery,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fit one scalar PySR law to both orientations of every p<q "
            "J/K/|L| cumulant pair using occupations and primitive "
            "Kronecker deltas. J and K remain signed; L is fitted as an "
            "absolute magnitude."
        )
    )
    parser.add_argument(
        "--molecule", default=None,
        help="molecule/geometry mode; default: MOLECULE from config.py",
    )
    parser.add_argument(
        "--basis", default=None,
        help="basis set; default: BASIS from config.py",
    )
    parser.add_argument(
        "--weighting", choices=("global_mse", "pair_context_relative_l2"),
        default=None,
        help="training objective; default: JKL_DELTA_WEIGHTING from config.py",
    )
    parser.add_argument(
        "--backend", choices=("quantum_package", "pyscf_fci"), default=None,
        help="reference-data backend; default: DATA_BACKEND from config.py",
    )
    parser.add_argument(
        "--model-selection", choices=("accuracy", "best", "score"),
        default=None,
        help="PySR equation selection; default: FULL_INDEX_MODEL_SELECTION",
    )
    parser.add_argument(
        "--early-stop-loss", type=float, default=None,
        help="override the PySR early-stop loss for this experiment",
    )
    parser.add_argument(
        "--skip-plots", action="store_true",
        help="save equations, predictions, and metrics without element plots",
    )
    args = parser.parse_args()
    run_jkl_delta_cumulant_discovery(
        molecule=args.molecule, basis=args.basis, weighting=args.weighting,
        backend=args.backend, model_selection=args.model_selection,
        early_stop_loss=args.early_stop_loss,
        make_plots=not args.skip_plots,
    )


if __name__ == "__main__":
    main()
