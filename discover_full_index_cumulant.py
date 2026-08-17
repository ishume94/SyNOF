"""Run label-free full-index molecular cumulant discovery."""

import argparse

from synof.full_index_cumulant_discovery import (
    run_full_index_cumulant_discovery,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fit one PySR expression to every ordered molecular cumulant "
            "element, including all-equal rows, using the exact 22-input "
            "n/s/delta/h/c schema; then use exact 2-RDM symmetry as a "
            "reconstruction safeguard."
        )
    )
    parser.add_argument(
        "--molecule", default=None,
        help="geometry mode; default: MOLECULE from config.py",
    )
    parser.add_argument(
        "--basis", default=None,
        help="basis set; default: BASIS from config.py",
    )
    parser.add_argument(
        "--backend", choices=("quantum_package", "pyscf_fci"),
        default=None,
        help="reference-data backend; default: DATA_BACKEND from config.py",
    )
    parser.add_argument(
        "--weighting",
        choices=("global_mse", "context_relative_l2"),
        default=None,
        help=(
            "training objective; when supplied, results are isolated in an "
            "objective-named child directory"
        ),
    )
    parser.add_argument(
        "--output-subdir", default=None,
        help=(
            "calculation-local experiment directory; default: "
            "FULL_INDEX_OUTPUT_SUBDIR from config.py"
        ),
    )
    parser.add_argument(
        "--model-selection", choices=("accuracy", "best", "score"),
        default=None,
        help="PySR candidate selection override",
    )
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument(
        "--early-stop-loss", type=float, default=None,
        help="override early stopping with loss < VALUE",
    )
    stopping.add_argument(
        "--no-early-stop", action="store_true",
        help="disable loss-based early stopping for a full-budget fit test",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="override FULL_INDEX_BATCH_SIZE while batching is enabled",
    )
    postprocessing = parser.add_mutually_exclusive_group()
    postprocessing.add_argument(
        "--skip-postprocessing", action="store_true",
        help="save the expression without tensors, certifications, or plots",
    )
    postprocessing.add_argument(
        "--compact-postprocessing", action="store_true",
        help=(
            "keep energy, trace, contraction, symmetry, and SDP diagnostics "
            "but skip tens of thousands of individual element plots"
        ),
    )
    args = parser.parse_args()
    run_full_index_cumulant_discovery(
        molecule=args.molecule,
        run_postprocessing=not args.skip_postprocessing,
        basis=args.basis,
        weighting=args.weighting,
        output_subdirectory=args.output_subdir,
        model_selection=args.model_selection,
        early_stop_loss=args.early_stop_loss,
        disable_early_stop=args.no_early_stop,
        batch_size=args.batch_size,
        compact_postprocessing=args.compact_postprocessing,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
