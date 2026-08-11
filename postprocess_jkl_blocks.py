"""Postprocess saved raw and clean J/K/L block expressions."""

from plot_block_energy import run_jkl_block_postprocessing


def main():
    run_jkl_block_postprocessing(expression_variant="raw")
    run_jkl_block_postprocessing(expression_variant="clean")


if __name__ == "__main__":
    main()
