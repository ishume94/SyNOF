"""Exact J/K/L blocks in the tracked natural-orbital basis.

Blocks use D = Gamma / 2 in PySCF chemist ordering.
Gamma is the spin-summed 2-RDM. The common pppp diagonal is counted in J
only when summing energies or reconstructing Gamma.
"""

import numpy as np


def extract_jkl(D):
    """Extract J=D_ppqq, K=D_pqqp and L=D_pqpq, including their diagonals.

    Accepts one D=Gamma/2 tensor or a batch with leading geometry axes.
    """
    D = np.asarray(D)
    return {
        "J": np.einsum("...ppqq->...pq", D),
        "K": np.einsum("...pqqp->...pq", D),
        "L": np.einsum("...pqpq->...pq", D),
    }


def reconstruct_jkl_rdm2(blocks):
    """Return spin-summed Gamma with exact J/K/L entries and zeros elsewhere.

    Blocks have shape (..., norb, norb) and use D=Gamma/2. The diagonal
    comes from J; no occupation-based approximation is applied to it.
    """
    J, K, L = (np.asarray(blocks[name]) for name in ("J", "K", "L"))
    norb = J.shape[-1]
    rdm2 = np.zeros(J.shape[:-2] + (norb,) * 4, dtype=np.result_type(J, K, L))
    p, q = np.indices((norb, norb))
    rdm2[..., p, p, q, q] = 2.0 * J
    offdiag = p != q
    p, q = p[offdiag], q[offdiag]
    rdm2[..., p, q, q, p] = 2.0 * K[..., p, q]
    rdm2[..., p, q, p, q] = 2.0 * L[..., p, q]
    return rdm2


def energy_from_jkl(E_nuc, h1_no, eri_no, rdm1_no, blocks):
    """Return J/K/L contributions and the total energy, in Hartree.

    All inputs must use the same NO basis; eri_no is in chemist ordering.
    E_J includes p=q, while E_K and E_L include only p!=q. Thus
    E_JKL = E_J + E_K + E_L = sum(eri_no * Gamma_JKL) / 2.
    E_total adds the supplied nuclear energy and exact one-electron term.
    Inputs may also have matching leading geometry axes.
    """
    J, K, L = (np.asarray(blocks[name]) for name in ("J", "K", "L"))
    offdiag = ~np.eye(J.shape[-1], dtype=bool)
    energies = {
        "E_J": np.einsum("...ppqq,...pq->...", eri_no, J),
        "E_K": np.einsum("...pqqp,...pq->...", eri_no, K * offdiag),
        "E_L": np.einsum("...pqpq,...pq->...", eri_no, L * offdiag),
        "E_one": np.einsum("...pq,...pq->...", h1_no, rdm1_no),
        "E_nuc": np.asarray(E_nuc),
    }
    energies["E_JKL"] = energies["E_J"] + energies["E_K"] + energies["E_L"]
    energies["E_total"] = energies["E_nuc"] + energies["E_one"] + energies["E_JKL"]
    return energies
