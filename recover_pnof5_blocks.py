"""Fit and diagnose signed laws for the off-diagonal J/K/L cumulant blocks.
Usage:
  python recover_pnof5_blocks.py
"""

from synof.regression import run_block_regression

if __name__ == "__main__":
    block_results = run_block_regression()
    from plot_block_energy import run_block_postprocessing
    run_block_postprocessing(block_results)
