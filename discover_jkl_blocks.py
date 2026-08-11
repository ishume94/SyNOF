"""Discover and diagnose symbolic laws for the off-diagonal J/K/L blocks."""

from postprocess_jkl_blocks import run_jkl_block_postprocessing
from synof.regression import run_jkl_block_discovery


def main():
    results = run_jkl_block_discovery()
    run_jkl_block_postprocessing(results, expression_variant="raw")
    run_jkl_block_postprocessing(results, expression_variant="clean")


if __name__ == "__main__":
    main()
