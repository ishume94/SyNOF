"""Recover PNOF5's closed-form 2-RDM laws as one pooled expression per block.

Reads the FCI natural-orbital data under <molecule>_calculations/ (written by
the calculation pipeline / main.py) and fits a single symbolic expression for
each 2-RDM block instead of one per element:

  D[p,q,p,q]  transfer  ~ sgn*sqrt(same_pair*n_p*n_q)
  D[p,p,q,q]  direct    ~ (1-same_pair)*n_p*n_q   (0 for a single geminal)
  D[p,q,q,p]  exchange  ~ inter-pair only         (0 for a single geminal)

Each block pools over all orbital pairs and geometries. The same_pair and sign
descriptors come from the occupations plus the PNOF ansatz (config.PNOF_PAIRS),
never from the 2-RDM being fitted. Writes <mol>_calculations/block_equations.log.

Pass --overprovide to add red-herring features (R, orbital indices, a third
orbital's occupation) so you can check whether SR discards them; the result goes
to block_equations_overprovide.log.

Pass --discover to withhold the same_pair/sgn descriptors AND the orbital indices,
giving SR only the occupations (n_p, n_q) plus a 'sign' operator, so it has to
reconstruct the sign rule sign(n_p-1)*sign(n_q-1) from occupations alone; the
result goes to block_equations_discover.log. For a single geminal (e.g. H2) the
pairing is trivial, so success looks like sign(n_p-1)*sign(n_q-1)*sqrt(n_p*n_q)
for the pqpq block; genuine pairing discovery needs a multi-geminal molecule.

Usage:
  python recover_pnof5_blocks.py
  python recover_pnof5_blocks.py --overprovide
  python recover_pnof5_blocks.py --discover
"""
import sys

from synof.regression import run_block_regression

if __name__ == "__main__":
    overprovide = "--overprovide" in sys.argv
    discover = "--discover" in sys.argv
    run_block_regression(overprovide=overprovide, discover=discover)
