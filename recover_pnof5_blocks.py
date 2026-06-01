"""Recover PNOF5's closed-form 2-RDM laws as one pooled expression per block.

Reads the FCI natural-orbital data under <molecule>_calculations/ (written by
the calculation pipeline / main.py) and fits a single symbolic expression for
each 2-RDM block instead of one per element:

  D[p,q,p,q]  transfer  (expected ~ sgn*sqrt(n_p*n_q))
  D[p,p,q,q]  direct    (expected ~ n_p*n_q)
  D[p,q,q,p]  exchange

Each block pools over all orbital pairs and geometries, with same-pair and sign
descriptors inferred from the transfer block. Writes <mol>_calculations/
block_equations.log.

Usage:
  python recover_pnof5_blocks.py
"""
from synof.regression import run_block_regression

if __name__ == "__main__":
    run_block_regression()
