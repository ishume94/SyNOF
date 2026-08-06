"""Regenerate full-index molecular tensors, certifications, and plots."""

import argparse

from synof.full_index_cumulant_discovery import (
    rerun_full_index_cumulant_postprocessing,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Re-evaluate the saved full-index expression and regenerate "
            "hybrid-diagonal tensors, diagnostics, and plots."
        )
    )
    parser.add_argument(
        "--molecule", default=None,
        help="geometry mode; default: MOLECULE from config.py",
    )
    args = parser.parse_args()
    rerun_full_index_cumulant_postprocessing(molecule=args.molecule)


if __name__ == "__main__":
    main()
