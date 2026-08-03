"""Run generic learned-mask and data-driven J/K/L cumulant discovery."""

import argparse

from synof.staged_cumulant_discovery import run_staged_cumulant_discovery


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Learn or load Kronecker J/K/L masks, infer the molecule's "
            "observed pair regimes, and fit one data-driven cumulant template."
        )
    )
    parser.add_argument(
        "--molecule", default=None,
        help="molecule/geometry mode; default: MOLECULE from config.py",
    )
    parser.add_argument(
        "--validation-norb", type=int, default=4,
        help="orbital count for mask certification (default: 4)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help=(
            "whole-geometry split seed; default: RANDOM_STATE from config.py "
            "(or 0 when RANDOM_STATE is None)"
        ),
    )
    parser.add_argument(
        "--test-fraction", type=float, default=0.2,
        help="fraction of whole geometries held out (default: 0.2)",
    )
    parser.add_argument(
        "--active-policy", choices=("paired", "all"), default="paired",
        help="fit MI-paired orbitals only, or every orbital (default: paired)",
    )
    parser.add_argument(
        "--rediscover-masks", action="store_true",
        help="rerun PySR mask discovery instead of reusing a certified artifact",
    )
    parser.add_argument(
        "--skip-postprocessing", action="store_true",
        help="do not reconstruct the hybrid 2-RDM or generate plots",
    )
    parser.add_argument(
        "--plot-variant", choices=("raw", "clean", "both"), default="clean",
        help="expression variant to reconstruct and plot (default: clean)",
    )
    args = parser.parse_args()
    payload = run_staged_cumulant_discovery(
        molecule=args.molecule,
        validation_norb=args.validation_norb,
        seed=args.seed,
        test_fraction=args.test_fraction,
        active_policy=args.active_policy,
        rediscover_masks=args.rediscover_masks,
    )
    if not args.skip_postprocessing:
        from postprocess_staged_cumulant import (
            run_staged_cumulant_postprocessing,
        )

        variants = (
            ("raw", "clean")
            if args.plot_variant == "both" else (args.plot_variant,)
        )
        geometry_mode = payload["geometry_mode"]
        for variant in variants:
            run_staged_cumulant_postprocessing(
                molecule=geometry_mode,
                variant=variant,
                payload=payload,
            )


if __name__ == "__main__":
    main()
