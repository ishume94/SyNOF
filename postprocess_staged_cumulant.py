"""Reconstruct and plot a saved generic staged-cumulant result."""

import argparse
import json
import os

import numpy as np

from plot_block_energy import run_block_postprocessing
from synof import config as cfg
from synof.staged_cumulant_discovery import (
    block_equations_from_staged_payload,
)
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory


def run_staged_cumulant_postprocessing(
        molecule=None, variant="clean", payload=None, basis=None,
        tolerance=None):
    """Use learned leaves to run the shared hybrid-RDM diagnostics."""
    if variant not in {"raw", "clean"}:
        raise ValueError("variant must be 'raw' or 'clean'")
    geometry_mode = cfg.MOLECULE if molecule is None else str(molecule)
    requested_basis = cfg.BASIS if basis is None else str(basis)
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=geometry_mode, basis=requested_basis
    )
    artifact = os.path.join(
        calculation_dir, "index_discovery", "staged_generic",
        "staged_cumulant_results.json",
    )
    if payload is None:
        with open(artifact) as fh:
            payload = json.load(fh)
    if payload.get("status") != "complete":
        raise ValueError(
            f"staged result is not complete: {payload.get('status')!r}"
        )
    saved_mode = str(payload.get("geometry_mode"))
    if saved_mode != geometry_mode:
        raise ValueError(
            f"artifact geometry {saved_mode!r} does not match "
            f"requested {geometry_mode!r}"
        )
    pairing = payload.get("pairing", {})
    same_pair = np.asarray(pairing.get("same_pair"), dtype=float)
    sgn = np.asarray(pairing.get("sgn"), dtype=float)
    equations = block_equations_from_staged_payload(payload, variant)
    saved_basis = payload.get("basis")
    selected_basis = str(
        (requested_basis if saved_basis is None else saved_basis)
        if basis is None else basis
    )
    output_calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=geometry_mode, basis=selected_basis
    )
    tag = f"_staged_{variant}"
    tensor = run_block_postprocessing(
        results=equations,
        molecule=geometry_mode,
        same_pair=same_pair,
        sgn=sgn,
        output_tag=tag,
        basis=selected_basis,
        tolerance=tolerance,
    )
    print(
        f"Staged {variant} postprocessing complete: "
        f"{output_calculation_dir}/block_summary{tag}.json"
    )
    return tensor


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct the hybrid 2-RDM and plot energies/elements from "
            "a generic staged-cumulant artifact."
        )
    )
    parser.add_argument(
        "--molecule", default=None,
        help="molecule/geometry mode; default: MOLECULE from config.py",
    )
    parser.add_argument(
        "--variant", choices=("raw", "clean", "both"), default="clean",
        help="saved PySR or snapped expression (default: clean)",
    )
    parser.add_argument(
        "--basis", default=None,
        help="override the basis recorded in the staged artifact",
    )
    args = parser.parse_args()
    variants = ("raw", "clean") if args.variant == "both" else (args.variant,)
    for variant in variants:
        run_staged_cumulant_postprocessing(
            molecule=args.molecule,
            variant=variant,
            basis=args.basis,
        )


if __name__ == "__main__":
    main()
