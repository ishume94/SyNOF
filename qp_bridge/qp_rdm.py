"""Load Quantum Package MO-basis RDM dumps, rotate to the natural-orbital basis
in Python (a passive rotation of the *same* wavefunction, mirroring SyNOF), and
save SyNOF-convention (chemist) NO-basis arrays for plotting.

Runs after run_qp_scan.sh. For each geometry it reads
  mol.ezfio.1rdm.dat   spin-traced gamma(p,q), MO basis
  mol.ezfio.2rdm.dat   spin-traced Gamma(p,q,r,s), *physicist* notation, MO basis
then:
  1. diagonalize gamma -> natural occupations n_p and the MO->NO rotation U,
  2. rotate the 2-RDM into the NO basis,
  3. convert physicist -> chemist so elements match SyNOF's D[p,q,r,s].
Integral-free self-checks: occupations sum to N and lie in [0,2]; the 2-RDM
contracts to (N-1)*gamma. Saves qp_R.npy, qp_occ.npy, qp_rdm2_no_chem.npy.

Run in the SyNOF environment:
  python qp_bridge/qp_rdm.py <mol>_qp
"""
import os
import sys
import numpy as np


def _read_sparse(path, rank):
    m, idxs, vals = None, [], []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "matrix_dimension" in s:
                    m = int(s.split()[-1])
                continue
            parts = s.split()
            idxs.append(tuple(int(x) - 1 for x in parts[:rank]))  # QP is 1-based
            vals.append(float(parts[rank]))
    if m is None:
        raise ValueError(f"missing '# matrix_dimension' header in {path}")
    return m, idxs, vals


def load_mo_rdms(gdir, stem="mol.ezfio"):
    """Dense MO-basis (gamma, Gamma_physicist) from the QP .dat dumps."""
    m1, i1, v1 = _read_sparse(os.path.join(gdir, f"{stem}.1rdm.dat"), 2)
    m2, i2, v2 = _read_sparse(os.path.join(gdir, f"{stem}.2rdm.dat"), 4)
    if m1 != m2:
        raise ValueError(f"1-RDM dim {m1} != 2-RDM dim {m2} in {gdir}; this bridge "
                         "assumes all-electron (no frozen core).")
    g = np.zeros((m1, m1))
    for (p, q), v in zip(i1, v1):
        g[p, q] = v
    G = np.zeros((m2, m2, m2, m2))
    for (p, q, r, s), v in zip(i2, v2):
        G[p, q, r, s] = v
    return g, G


def to_natural_orbitals(g_mo, G_phys_mo):
    """Passive rotation to natural orbitals, occupations descending.

    Returns (occ, U, G_phys_no): occ = spin-summed natural occupations (0..2),
    U = MO->NO rotation (columns are NOs in the MO basis), G_phys_no = the 2-RDM
    rotated into the NO basis, still physicist notation.
    """
    w, U = np.linalg.eigh(0.5 * (g_mo + g_mo.T))
    order = np.argsort(w)[::-1]
    occ = w[order]
    U = U[:, order]
    G_phys_no = np.einsum("ijkl,ip,jq,kr,ls->pqrs", G_phys_mo, U, U, U, U,
                          optimize=True)
    return occ, U, G_phys_no


def physicist_to_chemist(G_phys):
    """D_chem[p,q,r,s] = Gamma_phys[p,r,q,s] (swap the two inner indices).

    Under this map SyNOF's chemist symmetries (within-pair swap D[p,q,r,s]=
    D[q,p,s,r]; pair exchange D[p,q,r,s]=D[r,s,p,q]) follow from the physicist
    RDM's Hermiticity and particle-exchange symmetries.
    """
    return np.transpose(G_phys, (0, 2, 1, 3))


def check_consistency(occ, G_phys_no):
    """Integral-free checks. Returns (N, occ_sum_dev, occ_range_dev, contract_dev)."""
    N = int(round(float(occ.sum())))
    contr = np.einsum("ijkj->ik", G_phys_no)      # sum_j Gamma[i,j,k,j]
    contract_dev = float(np.max(np.abs(contr - (N - 1) * np.diag(occ))))
    occ_range_dev = float(max(-occ.min(), occ.max() - 2.0, 0.0))
    return N, float(abs(occ.sum() - N)), occ_range_dev, contract_dev


def _read_manifest(base):
    rtags, Rs = [], []
    with open(os.path.join(base, "manifest.txt")) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rtag, R = s.split()[:2]
            rtags.append(rtag)
            Rs.append(float(R))
    order = np.argsort(Rs)
    return [rtags[i] for i in order], np.array(Rs)[order]


def build_dataset(base, stem="mol.ezfio"):
    rtags, Rs = _read_manifest(base)
    occ_list, D_list, kept_R = [], [], []
    print(f"{'R':>8}  {'N':>3}  {'|Σn-N|':>9}  {'occ∉[0,2]':>9}  {'contract':>9}")
    for rtag, R in zip(rtags, Rs):
        gdir = os.path.join(base, rtag)
        if not os.path.exists(os.path.join(gdir, f"{stem}.2rdm.dat")):
            print(f"{R:8.4f}  -- missing dumps, skipped")
            continue
        g_mo, G_phys_mo = load_mo_rdms(gdir, stem)
        occ, U, G_phys_no = to_natural_orbitals(g_mo, G_phys_mo)
        N, sdev, rdev, cdev = check_consistency(occ, G_phys_no)
        flag = "" if (sdev < 1e-6 and rdev < 1e-6 and cdev < 1e-5) else "  <-- CHECK"
        print(f"{R:8.4f}  {N:3d}  {sdev:9.1e}  {rdev:9.1e}  {cdev:9.1e}{flag}")
        occ_list.append(occ)
        D_list.append(physicist_to_chemist(G_phys_no))
        kept_R.append(R)

    if not D_list:
        raise SystemExit(f"no RDM dumps found under {base}; run run_qp_scan.sh first")
    Rs = np.array(kept_R)
    occ_arr = np.array(occ_list)
    D_arr = np.array(D_list)
    np.save(os.path.join(base, "qp_R.npy"), Rs)
    np.save(os.path.join(base, "qp_occ.npy"), occ_arr)
    np.save(os.path.join(base, "qp_rdm2_no_chem.npy"), D_arr)
    print(f"\nSaved qp_R.npy {Rs.shape}, qp_occ.npy {occ_arr.shape}, "
          f"qp_rdm2_no_chem.npy {D_arr.shape} under {base}")
    return Rs, occ_arr, D_arr


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python qp_bridge/qp_rdm.py <mol>_qp")
    build_dataset(sys.argv[1])
