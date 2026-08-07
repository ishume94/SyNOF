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
    args = parser.parse_args()
    payload = rerun_full_index_cumulant_postprocessing(
        molecule=args.molecule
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
