"""Recover the entire FCI 2-RDM as ONE symbolic expression (all p,q,r,s).

Generalizes recover_pnof5_blocks.py: instead of one pooled law per 2-RDM block,
this pools every index tuple (p,q,r,s) and geometry into a single regression and
hands SR the index-coincidence flags, so one delta-gated expression reproduces
the whole Gamma_pqrs. For a 2-electron system (H2) Loewdin-Shull guarantees this
closed form exists and is exact. Reads <molecule>_calculations/ (written by the
calculation pipeline / main.py) and writes
<mol>_calculations/full_tensor_equation.log.

Usage:
  python recover_full_tensor.py
"""
from synof.regression import run_full_tensor_regression

if __name__ == "__main__":
    run_full_tensor_regression()
