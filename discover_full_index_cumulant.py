"""Run label-free full-index molecular cumulant discovery."""

import argparse

from synof.full_index_cumulant_discovery import (
    run_full_index_cumulant_discovery,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fit one unrestricted PySR expression to all ordered "
            "molecular cumulant elements, including all-equal rows, using "
            "occupations, individual orbital roles, and primitive Kronecker "
            "equalities. Optional normalized Coulomb crossings are selected "
            "by FULL_INDEX_COULOMB_DESCRIPTOR_MODE in config.py."
        )
    )
    parser.add_argument(
        "--molecule", default=None,
        help="geometry mode; default: MOLECULE from config.py",
    )
    parser.add_argument(
        "--test-fraction", type=float, default=None,
        help="whole-geometry test fraction; default: FULL_INDEX_TEST_FRACTION",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="split seed; default: RANDOM_STATE from config.py (or 0)",
    )
    parser.add_argument(
        "--skip-postprocessing", action="store_true",
        help="save the expression without tensors, certifications, or plots",
    )
    args = parser.parse_args()
    run_full_index_cumulant_discovery(
        molecule=args.molecule,
        test_fraction=args.test_fraction,
        split_seed=args.seed,
        run_postprocessing=not args.skip_postprocessing,
    )


if __name__ == "__main__":
    main()
