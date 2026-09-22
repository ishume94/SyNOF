"""DOCI (seniority-zero) solver, as a drop-in replacement for the FCI solve.

Why DOCI is a useful reference for SyNOF: a seniority-zero wavefunction has
EXACTLY zero cumulant outside the J/K/L blocks, in its own orbital basis. So
DOCI data removes the block-truncation error by construction, and whatever the
regression then fails to reproduce is purely a failure of expressing the blocks
as functions of the occupations.

Two flavours, selected by DOCI_ORBITALS:
  "oo" -- orbital-optimised DOCI (doci.CASSCF over the full orbital space).
          This is the meaningful one. Seniority is basis-dependent, so DOCI in
          canonical HF orbitals is an arbitrary wavefunction: for H2/cc-pVDZ it
          misses 9.4 mHa, even though DOCI must be EXACT for two electrons. The
          orbital optimisation recovers that (1.7e-08 Ha from FCI).
  "hf"  -- DOCI in the given (RHF) orbitals. Kept only as a control.

The returned CI vector is the DOCI solution embedded in the full FCI space
(civec[i, i] = doci_vec[i], zero elsewhere), so every downstream consumer that
expects an FCI vector -- the orbital-rotation transform, the orbital mutual
information -- works unchanged.
"""
import numpy as np

try:
    from pyscf.doci import doci_slow
    from pyscf.mcscf import mc1step
except ImportError as exc:                                      # pragma: no cover
    raise ImportError(
        "DATA_BACKEND='pyscf_doci' needs the PySCF DOCI extension:\n"
        "    pip install git+https://github.com/pyscf/doci"
    ) from exc

from pyscf import ao2mo
from pyscf.fci import cistring


def _embed_in_fci(doci_vec, norb, nelec):
    """DOCI vector -> full FCI vector. Seniority zero means alpha string == beta."""
    na = cistring.num_strings(norb, nelec // 2)
    civec = np.zeros((na, na))
    civec[np.arange(na), np.arange(na)] = doci_vec.ravel()
    return civec


def solve_doci(mol, mf, orbitals="oo", conv_tol=1e-12, max_cycle=500, verbose=0,
               mo_start=None):
    """Return (energy, mo_coeff, civec_fci, rdm1_mo, rdm2_mo).

    mo_start: orbitals to begin the optimisation from, normally the previous
    geometry's OPTIMISED orbitals projected onto this geometry. Without it the
    optimiser restarts from the SCF solution at every point and can fall into a
    different stationary point as a bond stretches: on LiH/STO-3G that happened
    for R >= 4.6 A and cost 380 mHa, with no convergence warning.

    mo_coeff is the basis the RDMs are expressed in -- for "oo" these are the
    optimised orbitals, NOT mf.mo_coeff, and the caller must use them for every
    later transform.  rdm1_mo/rdm2_mo follow PySCF's own conventions (spin
    summed, chemist ordering), identical to fci.direct_spin1.make_rdm12.
    """
    norb = mf.mo_coeff.shape[1]
    nelec = mol.nelectron
    if nelec % 2:
        raise ValueError("DOCI is defined for closed-shell (even) electron counts")

    if orbitals == "oo":
        # Multi-start, keeping the lower energy. The DOCI energy is variational
        # for a given orbital set, so "lower is better" is a safe criterion.
        # Neither start alone is reliable along a bond scan: starting from the
        # SCF orbitals every time, LiH/STO-3G fell into a different stationary
        # point for R >= 4.6 A (380 mHa, no convergence warning); seeding from
        # the previous geometry instead locks the whole scan onto whatever
        # branch the FIRST point picked (mean 85 mHa off).
        # NOTE: each start needs its OWN solver object. Calling kernel() twice
        # on one object silently continues from the orbitals the first call
        # produced, which is not a restart at all.
        best = None
        starts = [mf.mo_coeff] if mo_start is None else [mo_start, mf.mo_coeff]
        for start_mo in starts:
            mc = mc1step.CASSCF(mf, norb, nelec)
            mc.fcisolver = doci_slow.DOCI(mol)
            mc.internal_rotation = True      # in-space rotations change a DOCI energy
            mc.conv_tol = conv_tol
            mc.max_cycle_macro = max_cycle
            mc.verbose = verbose
            res = mc.kernel(start_mo)
            if not mc.converged:
                print("WARNING: oo-DOCI orbital optimisation did not converge")
            if best is None or res[0] < best[0]:
                best = (res[0], mc.mo_coeff.copy(), mc.ci.copy())
        energy, mo_coeff, doci_vec = best
    elif orbitals == "hf":
        mo_coeff = mf.mo_coeff
        h1 = mo_coeff.T @ mf.get_hcore() @ mo_coeff
        eri = ao2mo.restore(1, ao2mo.kernel(mol, mo_coeff), norb)
        energy, doci_vec = doci_slow.kernel(h1, eri, norb, nelec,
                                            ecore=mol.energy_nuc())
    else:
        raise ValueError(f"DOCI_ORBITALS must be 'oo' or 'hf', got {orbitals!r}")

    rdm1_mo, rdm2_mo = doci_slow.make_rdm12(doci_vec, norb, nelec)
    civec = _embed_in_fci(doci_vec, norb, nelec)
    return energy, mo_coeff, civec, rdm1_mo, rdm2_mo


def beyond_jkl(rdm1, rdm2, diagonalise=True):
    """max |cumulant| outside J/K/L+diagonal.

    diagonalise=True rotates to the natural-orbital basis first, which is the
    structural check: zero by construction for a seniority-zero state.
    diagonalise=False evaluates in the basis GIVEN, which is what makes the
    check falsifiable -- rotate away from the natural orbitals and the same
    quantity becomes nonzero. Without that option the rotation is undone by the
    diagonalisation and no control can ever fail.
    """
    U = np.linalg.eigh(rdm1)[1] if diagonalise else np.eye(rdm1.shape[0])
    G = np.einsum('pqrs,pi,qj,rk,sl->ijkl', rdm2, U, U, U, U)
    g = U.T @ rdm1 @ U
    D0 = 0.5 * np.einsum('pq,rs->pqrs', g, g) - 0.25 * np.einsum('ps,rq->pqrs', g, g)
    delta = G / 2 - D0
    p, q, r, s = np.indices(delta.shape)
    inside = ((p == q) & (r == s)) | ((p == s) & (q == r)) | ((p == r) & (q == s))
    return float(np.abs(delta[~inside]).max())
