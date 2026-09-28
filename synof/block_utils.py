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


def energy_from_nonjkl(eri_no, rdm2_no):
    """Split the non-JKL two-electron energy by index equality pattern.

    Inputs use the same NO basis and chemist ordering; rdm2_no is spin-summed
    Gamma. Different letters denote distinct orbitals. Each pattern includes
    its real 2-RDM symmetry equivalents, matching shared non-JKL regression.
    Every non-JKL tensor entry contributes once, with the energy factor 1/2.
    Matching leading geometry axes are supported; absent types return zero.
    """
    eri_no, rdm2_no = np.asarray(eri_no), np.asarray(rdm2_no)
    p, q, r, s = np.indices(rdm2_no.shape[-4:])
    non_jkl = ~(((p == q) & (r == s)) | ((p == s) & (q == r))
                | ((p == r) & (q == s)))
    three_equal = (((p == q) & (q == r)) | ((p == q) & (q == s))
                   | ((p == r) & (r == s)) | ((q == r) & (r == s)))
    repeated_pair = non_jkl & ~three_equal
    masks = {
        "aaab": non_jkl & three_equal,
        "aabc": repeated_pair & ((p == q) | (r == s)),
        "abac": repeated_pair & ((p == r) | (q == s)),
        "abbc": repeated_pair & ((p == s) | (q == r)),
        "abcd": ((p != q) & (p != r) & (p != s)
                 & (q != r) & (q != s) & (r != s)),
    }
    return {
        f"E_non_JKL_{pattern}": 0.5 * np.einsum(
            "...i,...i->...", eri_no[..., mask], rdm2_no[..., mask]
        )
        for pattern, mask in masks.items()
    }


# Orbital preparation and cumulant conventions from the JKL branch.
LS_SIGN_TOL = 1e-13

def _equivalent_indices(p, q, r, s):
    # Symmetries for spin-summed spatial 2-RDM in chemist's notation:
    # 1) swap within both pairs simultaneously: (p,q,r,s) -> (q,p,s,r)
    # 2) swap the pairs: (p,q,r,s) -> (r,s,p,q)
    return [
        (p, q, r, s),
        (q, p, s, r),
        (r, s, p, q),
        (s, r, q, p),
    ]

def hf_rdm2(n_data):
    """Mean-field part of the spin-summed 2-RDM in the NO basis, built from the
    FCI occupations. PySCF chemist ordering D[p,q,r,s] = <a_p+ a_r+ a_s a_q>:
    HF[p,q,r,s] = n_p n_r (d_pq d_rs - d_ps d_qr / 2).
    """
    d = np.eye(n_data.shape[1])
    coul = np.einsum("ap,ar,pq,rs->apqrs", n_data, n_data, d, d)
    exch = np.einsum("ap,ar,ps,qr->apqrs", n_data, n_data, d, d)
    return coul - 0.5 * exch

def _orbital_pairing(occ_mean, pairs=None):
    """Build same-subspace and strong/weak sign descriptors.

    s_p = +1 if occ_mean[p] >= 1 else -1; sgn[p,q] = s_p*s_q, diagonal +1.
    same_pair marks orbitals sharing a subspace, taken from `pairs`; with
    pairs=None at most one orbital may be strongly occupied, else ValueError.
    Returns (same_pair, sgn) as (norb, norb) float matrices.
    """
    norb = occ_mean.shape[0]
    s = np.where(occ_mean >= 1.0, 1.0, -1.0)
    sgn = np.outer(s, s)
    np.fill_diagonal(sgn, 1.0)

    same_pair = np.zeros((norb, norb))
    np.fill_diagonal(same_pair, 1.0)
    if pairs is not None:
        for group in pairs:
            for a in group:
                for b in group:
                    same_pair[a, b] = 1.0
    else:
        nstrong = int(np.count_nonzero(occ_mean >= 1.0))
        if nstrong <= 1:
            same_pair[:] = 1.0
        else:
            raise ValueError(
                f"{nstrong} strongly occupied orbitals require explicit "
                "mutual-information subspaces."
            )
    return same_pair, sgn

def _subspace_groups(same_pair):
    """Connected components of the same-subspace matrix (one per geminal)."""
    norb = same_pair.shape[0]
    seen, groups = set(), []
    for p in range(norb):
        if p in seen:
            continue
        stack, comp = [p], []
        while stack:
            a = stack.pop()
            if a in seen:
                continue
            seen.add(a)
            comp.append(a)
            stack.extend(q for q in range(norb)
                         if q not in seen and same_pair[a, q] > 0.5)
        groups.append(sorted(comp))
    return groups

def _ls_signs(n_data, rdm2_no_data, same_pair):
    """Per-geometry Loewdin-Shull orbital signs s_p in {-1,+1}.

    c_p = s_p*sqrt(n_p), so sign(Gamma_pqpq) = s_p*s_q; the sign is not a function
    of the occupations, so it is read off the 2-RDM per geometry. Each subspace's
    most occupied orbital anchors to +1, couplings below LS_SIGN_TOL stay +1.
    Returns (n_samples, norb) of +/-1.
    """
    n_samples, norb = n_data.shape
    signs = np.ones((n_samples, norb))
    for group in _subspace_groups(same_pair):
        if len(group) < 2:
            continue
        for s in range(n_samples):
            # Gate on the coupling, not the occupation: sqrt amplifies, so
            # n ~ 1e-8 still gives sqrt(n_p*n_q) ~ 5e-5 against a half-filled
            # partner, and an occupancy gate would leave that sign at +1.
            anchor = max(group, key=lambda p: n_data[s, p])
            for q in group:
                if q == anchor:
                    continue
                v = rdm2_no_data[s, anchor, q, anchor, q]
                if abs(v) > LS_SIGN_TOL:
                    signs[s, q] = 1.0 if v > 0.0 else -1.0
    return signs

def _ls_sign_consistency(n_data, rdm2_no_data, same_pair, ls_sign):
    """Count of pair signs that fail to factorise as s_p*s_q.

    Exact for two electrons; per-geminal it is PNOF5's ansatz. A mismatch means
    the folded target can remain negative rather than being a magnitude.
    """
    n_samples, norb = n_data.shape
    checked = bad = 0
    for group in _subspace_groups(same_pair):
        for s in range(n_samples):
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    v = rdm2_no_data[s, a, b, a, b]
                    if abs(v) <= LS_SIGN_TOL:
                        continue
                    checked += 1
                    if np.sign(v) != ls_sign[s, a] * ls_sign[s, b]:
                        bad += 1
    return bad, checked

def _block_equivalent_indices(pattern, p, q):
    """Return the unique tensor slots represented by one canonical p < q pair."""
    if not p < q:
        raise ValueError(f"block pairs must satisfy p < q; received ({p}, {q})")
    if pattern == "ppqq":
        representative = (p, p, q, q)
    elif pattern == "pqqp":
        representative = (p, q, q, p)
    elif pattern == "pqpq":
        representative = (p, q, p, q)
    else:
        raise ValueError(f"unknown block pattern '{pattern}'")
    return tuple(dict.fromkeys(_equivalent_indices(*representative)))

def _degenerate_blocks(occ_vec, rtol):
    order = np.argsort(-occ_vec)
    blocks = []
    cur = [int(order[0])]
    for p in order[1:]:
        p = int(p)
        if abs(occ_vec[p] - occ_vec[cur[0]]) <= rtol * max(abs(occ_vec[cur[0]]), 1e-12):
            cur.append(p)
        else:
            blocks.append(sorted(cur))
            cur = [p]
    blocks.append(sorted(cur))
    return [b for b in blocks if len(b) > 1]

def _pm_gauge(C, occ_vec, S_ovlp, ao_atom, rtol, sweeps=40):
    nmo = C.shape[1]
    natom = int(ao_atom.max()) + 1
    V = np.eye(nmo)
    SC = S_ovlp @ C
    Q = np.empty((natom, nmo, nmo))
    for A in range(natom):
        sel = ao_atom == A
        M = C[sel].T @ SC[sel]
        Q[A] = 0.5 * (M + M.T)
    blocks = _degenerate_blocks(occ_vec, rtol)
    for blk in blocks:
        for _ in range(sweeps):
            shift = 0.0
            for a in range(len(blk)):
                for b in range(a + 1, len(blk)):
                    i, j = blk[a], blk[b]
                    Qi, Qj, Qij = Q[:, i, i], Q[:, j, j], Q[:, i, j]
                    num = np.sum(Qij * (Qi - Qj))
                    den = np.sum(Qij ** 2 - 0.25 * (Qi - Qj) ** 2)
                    t = 0.25 * np.arctan2(num, -den)
                    if abs(t) < 1e-14:
                        continue
                    shift = max(shift, abs(t))
                    cth, sth = np.cos(t), np.sin(t)
                    Rj = np.eye(nmo)
                    Rj[i, i] = cth
                    Rj[j, j] = cth
                    Rj[i, j] = -sth
                    Rj[j, i] = sth
                    V = V @ Rj
                    Q = np.einsum("ai,Aab,bj->Aij", Rj, Q, Rj, optimize=True)
            if shift < 1e-12:
                break
    for blk in blocks:
        cen = []
        for i in blk:
            q = np.abs(np.array([Q[A][i, i] for A in range(natom)]))
            cen.append(float((np.arange(natom) * q).sum() / max(q.sum(), 1e-300)))
        order = [blk[t] for t in np.argsort(cen)]
        if order != blk:
            P = np.eye(nmo)
            eye = np.eye(nmo)
            for dst, src in zip(blk, order):
                P[:, dst] = eye[:, src]
            V = V @ P
    return V, blocks

def _perm_sign(seq):
    s = 1
    for a in range(len(seq)):
        for b in range(a + 1, len(seq)):
            if seq[a] > seq[b]:
                s = -s
    return s

def _mutual_information(ci, norb, nelec):
    from pyscf.fci import cistring as _cistring

    na, nb = nelec
    occ_a = _cistring.gen_occslst(range(norb), na)
    occ_b = _cistring.gen_occslst(range(norb), nb)
    masks, amps = [], []
    for ia, oa in enumerate(occ_a):
        for ib, ob in enumerate(occ_b):
            c = ci[ia, ib]
            if abs(c) < 1e-14:
                continue
            m = 0
            for o in oa:
                m |= 1 << int(o)
            for o in ob:
                m |= 1 << (norb + int(o))
            masks.append(m)
            amps.append(c)
    Ltot = 2 * norb
    occlists = [[m for m in range(Ltot) if (mask >> m) & 1] for mask in masks]

    def _ent(A):
        B = [m for m in range(Ltot) if m not in A]
        posn = dict((m, k) for k, m in enumerate(list(A) + B))
        bmap = dict()
        rows = []
        for mask, occ, c in zip(masks, occlists, amps):
            sgn = _perm_sign([posn[m] for m in occ])
            aidx = sum(1 << k for k, m in enumerate(A) if (mask >> m) & 1)
            bkey = tuple((mask >> m) & 1 for m in B)
            bmap.setdefault(bkey, len(bmap))
            rows.append((aidx, bmap[bkey], sgn * c))
        M = np.zeros((2 ** len(A), len(bmap)))
        for ai, bi, val in rows:
            M[ai, bi] += val
        w = np.linalg.eigvalsh(M @ M.T)
        w = w[w > 1e-12]
        return float(-np.sum(w * np.log(w)))

    s1 = [_ent([p, norb + p]) for p in range(norb)]
    I = np.zeros((norb, norb))
    for p in range(norb):
        for q in range(p + 1, norb):
            I[p, q] = I[q, p] = s1[p] + s1[q] - _ent([p, norb + p, q, norb + q])
    return I


def block_constraint_diagnostics(gamma, n_data):
    """Trace and PSD diagnostics for spin-summed Gamma, in the (p,r)|(q,s) matrix."""
    ns, norb = n_data.shape
    trace = np.einsum("gppqq->g", gamma)
    nelec = n_data.sum(axis=1)
    target = nelec * (nelec - 1.0)
    matrices = gamma.transpose(0, 1, 3, 2, 4).reshape(ns, norb*norb, norb*norb)
    minimum = np.linalg.eigvalsh(0.5 * (matrices + matrices.transpose(0, 2, 1)))[:, 0]
    return {"trace": trace, "trace_target": target, "trace_error": trace-target,
            "minimum_eigenvalue": minimum,
            "trace_penalty": float(np.mean((trace-target)**2)),
            "psd_penalty": float(np.mean(np.maximum(0.0, -minimum)))}
