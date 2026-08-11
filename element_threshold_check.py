import argparse
import os

import numpy as np

from synof.analysis import compute_energy_from_thresholded_fci_2rdm
from synof.config import BASIS
from synof.plotting import plot_thresholded_fci_energy_and_error, plot_thresholded_fci_pruning_fraction
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory


def _threshold_tag(threshold):
    return f"{threshold:.1e}".replace("+", "")


def _mode_tag(all_r):
    return "_all_r" if all_r else "_per_geometry"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check the effect of thresholding FullCI 2-RDM elements on the PES."
    )
    parser.add_argument(
        "threshold",
        type=float,
        help="Set FullCI 2-RDM elements to zero when abs(value) < threshold.",
    )
    parser.add_argument(
        "--basis",
        default=BASIS,
        help=f"Basis used for rebuilding integrals. Defaults to {BASIS}.",
    )
    parser.add_argument(
        "--all-r",
        action="store_true",
        help=(
            "Only zero a 2-RDM element if its absolute value is below the "
            "threshold for every geometry in the R grid."
        ),
    )
    args = parser.parse_args()

    threshold = float(args.threshold)
    if threshold < 0:
        raise ValueError("threshold must be >= 0.")
    mode_tag = _mode_tag(args.all_r)
    mode_label = "all-R pruning" if args.all_r else "per-geometry pruning"

    print("=" * 60)
    print("FULLCI 2-RDM ELEMENT THRESHOLD CHECK")
    print("=" * 60)
    print(f"Threshold: {threshold:.6e}")
    print(f"Basis: {args.basis}")
    print(f"Mode: {mode_label}")
    print("=" * 60)

    R_values, E_fci_ref, E_thresholded, zeroed_counts, total_counts = (
        compute_energy_from_thresholded_fci_2rdm(
            threshold, basis=args.basis, all_r=args.all_r
        )
    )
    abs_error = np.abs(E_fci_ref - E_thresholded)
    zeroed_fraction = zeroed_counts / total_counts
    calculation_dir = get_calculation_directory(TEMPLATE, basis=args.basis)
    plots_dir = os.path.join(calculation_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    energy_plot_path, error_plot_path = plot_thresholded_fci_energy_and_error(
        R_values, E_fci_ref, E_thresholded, threshold,
        plots_dir=plots_dir, output_tag=mode_tag
    )
    pruning_plot_path = plot_thresholded_fci_pruning_fraction(
        R_values, zeroed_fraction, threshold,
        plots_dir=plots_dir, output_tag=mode_tag
    )

    diag_path = os.path.join(
        plots_dir, f"threshold_cleanup_{_threshold_tag(threshold)}{mode_tag}.log"
    )
    with open(diag_path, "w") as f:
        f.write(f"# mode {mode_label}\n")
        f.write(
            "# geometry_index R_angstrom E_fci_ref E_thresholded abs_error "
            "zeroed_count total_count zeroed_fraction\n"
        )
        for i, (R, E_ref, E_thr, err, n_zero, n_total, frac_zero) in enumerate(
            zip(
                R_values,
                E_fci_ref,
                E_thresholded,
                abs_error,
                zeroed_counts,
                total_counts,
                zeroed_fraction,
            )
        ):
            f.write(
                f"{i:4d} {R: .10f} {E_ref: .12f} {E_thr: .12f} {err: .10e} "
                f"{n_zero:6d} {n_total:6d} {frac_zero: .10e}\n"
            )

    print(f"Saved: {energy_plot_path}")
    print(f"Saved: {error_plot_path}")
    print(f"Saved: {pruning_plot_path}")
    print(f"Saved: {diag_path}")
    print(
        f"Max |energy error| = {np.max(abs_error):.6e} Hartree, "
        f"mean |energy error| = {np.mean(abs_error):.6e} Hartree, "
        f"mean zeroed fraction = {100.0 * np.mean(zeroed_fraction):.6f}%"
    )
