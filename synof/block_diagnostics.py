"""Pure NumPy diagnostics for the pair-normalized J/K/L 2-RDM blocks."""

import numpy as np


BLOCK_PATTERNS = {
    "J": "ppqq",
    "K": "pqqp",
    "L": "pqpq",
}


def extract_jkl(D):
    """Return completed J, K and L matrices from a batch of D=Gamma/2 tensors.

    The input shape is (n_geometry,norb,norb,norb,norb). The returned arrays
    each have shape (n_geometry,norb,norb), including the physical p=q values.
    """
    D = np.asarray(D)
    if D.ndim != 5 or len(set(D.shape[1:])) != 1:
        raise ValueError(
            "D must have shape (n_geometry,norb,norb,norb,norb)."
        )
    return {
        "J": np.einsum("gppqq->gpq", D),
        "K": np.einsum("gpqqp->gpq", D),
        "L": np.einsum("gpqpq->gpq", D),
    }


def _min_hermitian_eigenvalue(matrix):
    herm = 0.5 * (matrix + matrix.conj().T)
    return float(np.linalg.eigvalsh(herm).min())


def block_positivity_diagnostics(D, tol=1e-8):
    """Diagnose standalone spectra and the physically required P subblocks.

    In P[(p,r),(q,s)]=D[p,q,r,s], L is a principal submatrix and must be
    positive semidefinite. J contains diagonal elements of P, so it must be
    entrywise nonnegative. K is constrained jointly with J through the 2x2
    principal sector spanned by (p,q) and (q,p). Standalone eig(J) and eig(K)
    are reported for exploration only; neither is an N-representability test.
    """
    blocks = extract_jkl(D)
    n_geometry, norb, _ = blocks["J"].shape
    result = {
        "standalone_J_min_eig": np.empty(n_geometry),
        "standalone_K_min_eig": np.empty(n_geometry),
        "L_min_eig": np.empty(n_geometry),
        "J_min_element": np.empty(n_geometry),
        "JK_sector_min_eig": np.empty(n_geometry),
    }

    for g in range(n_geometry):
        J, K, L = (blocks[name][g] for name in ("J", "K", "L"))
        result["standalone_J_min_eig"][g] = _min_hermitian_eigenvalue(J)
        result["standalone_K_min_eig"][g] = _min_hermitian_eigenvalue(K)
        result["L_min_eig"][g] = _min_hermitian_eigenvalue(L)
        result["J_min_element"][g] = float(np.min(np.real(J)))

        sector_mins = []
        for p in range(norb):
            for q in range(p + 1, norb):
                sector = np.array(
                    [[J[p, q], K[p, q]], [K[q, p], J[q, p]]]
                )
                sector_mins.append(_min_hermitian_eigenvalue(sector))
        result["JK_sector_min_eig"][g] = (
            min(sector_mins) if sector_mins else np.inf
        )

    result["J_entrywise_positive"] = result["J_min_element"] >= -tol
    result["L_positive"] = result["L_min_eig"] >= -tol
    result["JK_sector_positive"] = result["JK_sector_min_eig"] >= -tol
    result["physical_blocks_positive"] = (
        result["J_entrywise_positive"]
        & result["L_positive"]
        & result["JK_sector_positive"]
    )
    return result


def pnof5_limit_diagnostics(D, occupations, same_pair, sgn):
    """Compare completed D against the independent-pair PNOF5 block limit.

    occupations are spin-summed and are converted to n in [0,1]. For p!=q,
    the code-block cumulants Delta=D-D0 should approach

      intra: Delta_J=-2*n_p*n_q, Delta_K=n_p*n_q,
             Delta_L=sgn[p,q]*sqrt(n_p*n_q)
      inter: Delta_J=Delta_K=Delta_L=0.

    This Delta is the block cumulant used by SyNOF, not the auxiliary PNOF
    matrix customarily denoted by the same Greek letter.
    """
    D = np.asarray(D)
    occupations = np.asarray(occupations)
    same_pair = np.asarray(same_pair)
    sgn = np.asarray(sgn)
    if occupations.shape != D.shape[:2]:
        raise ValueError("occupations must have shape (n_geometry,norb).")
    norb = D.shape[1]
    if same_pair.shape != (norb, norb):
        raise ValueError("same_pair must have shape (norb,norb).")
    # sgn may be the legacy static (norb,norb) descriptor or per-geometry
    # Loewdin-Shull signs of shape (n_geometry,norb). The static form assigns
    # s_p from an occupation threshold, which cannot separate orbitals that
    # share an occupation, so it misstates the PNOF5 reference in larger bases.
    per_geometry = sgn.shape == D.shape[:2] and sgn.shape != (norb, norb)
    if not per_geometry and sgn.shape != (norb, norb):
        raise ValueError(
            "sgn must have shape (norb,norb) or (n_geometry,norb)."
        )

    n = 0.5 * occupations
    blocks = extract_jkl(D)
    residuals = {
        key: np.zeros(D.shape[0])
        for key in (
            "intra_J_max_abs",
            "intra_K_max_abs",
            "intra_L_max_abs",
            "inter_J_max_abs",
            "inter_K_max_abs",
            "inter_L_max_abs",
        )
    }
    intra_errors = {name: [] for name in ("J", "K", "L")}
    inter_errors = {name: [] for name in ("J", "K", "L")}

    for p in range(norb):
        for q in range(p + 1, norb):
            product = n[:, p] * n[:, q]
            delta = {
                "J": blocks["J"][:, p, q] - 2.0 * product,
                "K": blocks["K"][:, p, q] + product,
                "L": blocks["L"][:, p, q],
            }
            if same_pair[p, q] > 0.5:
                expected = {
                    "J": -2.0 * product,
                    "K": product,
                    "L": (sgn[:, p] * sgn[:, q] if per_geometry
                          else sgn[p, q]) * np.sqrt(np.maximum(product, 0.0)),
                }
                for name in ("J", "K", "L"):
                    intra_errors[name].append(np.abs(delta[name] - expected[name]))
            else:
                for name in ("J", "K", "L"):
                    inter_errors[name].append(np.abs(delta[name]))

    for regime, errors in (("intra", intra_errors), ("inter", inter_errors)):
        for name, values in errors.items():
            if values:
                residuals[f"{regime}_{name}_max_abs"] = np.max(values, axis=0)
            else:
                residuals[f"{regime}_{name}_max_abs"][:] = np.nan

    pair_sum_errors = []
    seen = set()
    for p in range(norb):
        group = tuple(np.flatnonzero(same_pair[p] > 0.5))
        if len(group) > 1 and group not in seen:
            seen.add(group)
            pair_sum_errors.append(np.abs(np.sum(n[:, group], axis=1) - 1.0))
    residuals["pair_sum_max_abs"] = (
        np.max(pair_sum_errors, axis=0)
        if pair_sum_errors
        else np.full(D.shape[0], np.nan)
    )
    return residuals
