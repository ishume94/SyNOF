"""Recover one pooled symbolic law per J/K/L 2-RDM block cumulant (Delta =
Gamma - Gamma_HF), split into intra (same-geminal -> PNOF5) and inter (cross ->
beyond-PNOF5). Pairing from config.PNOF_PAIRS. Writes block_equations.log.

  python recover_pnof5_blocks.py           # config.MOLECULE
  python recover_pnof5_blocks.py --pool    # pooled over config.POOL_MOLECULES
  python recover_pnof5_blocks.py --loose   # no pairing at all -> block_equations_loose.log
  python recover_pnof5_blocks.py --int     # add NO-basis pair integrals as features
  python recover_pnof5_blocks.py --geminal # pairing from natural geminals -> _gem.log
  python recover_pnof5_blocks.py --abs     # fit |Delta| (form only) -> _abs.log
  python recover_pnof5_blocks.py --entanglement  # pairing from orbital mutual info -> _ent.log
"""
import sys

from synof.regression import run_block_regression

if __name__ == "__main__":
    pairing = ("geminal" if "--geminal" in sys.argv
               else "entanglement" if "--entanglement" in sys.argv
               else "pairhop")
    run_block_regression(pool="--pool" in sys.argv, loose="--loose" in sys.argv,
                         use_integrals="--int" in sys.argv, pairing=pairing,
                         use_abs="--abs" in sys.argv)
