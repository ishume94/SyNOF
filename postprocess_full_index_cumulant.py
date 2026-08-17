"""Regenerate full-index molecular tensors, certifications, and plots."""

import argparse

from synof.full_index_cumulant_discovery import (
    rerun_full_index_cumulant_postprocessing,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Re-evaluate the saved full-index expression and regenerate "
            "fully learned tensors, diagnostics, and plots."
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
        help="loss-specific child directory containing the saved result",
    )
    parser.add_argument(
        "--output-subdir", default=None,
        help="experiment directory; default: FULL_INDEX_OUTPUT_SUBDIR",
    )
    parser.add_argument(
        "--compact-postprocessing", action="store_true",
        help="skip individual tensor-element plots",
    )
    args = parser.parse_args()
    payload = rerun_full_index_cumulant_postprocessing(
        molecule=args.molecule,
        basis=args.basis,
        weighting=args.weighting,
        output_subdirectory=args.output_subdir,
        compact_postprocessing=(
            True if args.compact_postprocessing else None
        ),
        backend=args.backend,
    )
    print(
        f"Full-index postprocessing complete for "
        f"{payload['geometry_mode']}:"
    )
    for variant, result in payload["postprocessing"].items():
        print(f"  {variant}:")
        for name, path in result.get("plots", {}).items():
            print(f"    {name}: {path}")
        for name, record in result.get("plot_directories", {}).items():
            print(
                f"    {name}: {record['path']} "
                f"({record['plots']} plots)"
            )
        for name, path in result.get("diagnostic_files", {}).items():
            print(f"    {name}: {path}")


if __name__ == "__main__":
    main()
