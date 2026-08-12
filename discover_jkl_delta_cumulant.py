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
        "--skip-plots", action="store_true",
        help="save equations, predictions, and metrics without element plots",
    )
    args = parser.parse_args()
    run_jkl_delta_cumulant_discovery(
        molecule=args.molecule, make_plots=not args.skip_plots,
    )


if __name__ == "__main__":
    main()
