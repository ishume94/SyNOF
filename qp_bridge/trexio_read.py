"""Read a TREXIO text export (the mol.h5/ *directory* written by
`qp run export_trexio` with backend=1/text and export_rdm=True). Standalone: numpy
only, no trexio library or HDF5 needed.

What it returns:
  gamma  (m,m)        spin-summed 1-RDM in the MO basis (rdm_1e in rdm.txt);
                      its eigenvalues are the natural occupations.
  D      (m,m,m,m)    spin-traced 2-RDM (rdm_2e.txt). TREXIO's rdm_2e is ALREADY
                      SyNOF's chemist D[p,q,r,s] = <a+_p a+_r a_s a_q>: verified to
                      satisfy the chemist permutation symmetries and to contract as
                      sum_k D[i,k,k,j] = (N-1)*gamma[i,j]. No transpose needed.

CLI (print the largest elements of one export):
  python qp_bridge/trexio_read.py <path>/mol.h5
"""
import os
import re
import sys
import numpy as np


def _mo_num(moldir):
    txt = open(os.path.join(moldir, "mo.txt")).read()
    return int(re.search(r"dims_mo_coefficient 0 (\d+)", txt).group(1))


def read_rdms(moldir):
    """(mo_num, gamma_mo, D_chem_mo) from a TREXIO text directory."""
    m = _mo_num(moldir)
    lines = open(os.path.join(moldir, "rdm.txt")).read().splitlines()
    i0 = lines.index("rdm_1e")
    g = np.array([float(x) for x in lines[i0 + 1: i0 + 1 + m * m]]).reshape(m, m)
    D = np.zeros((m, m, m, m))
    with open(os.path.join(moldir, "rdm_2e.txt")) as f:
        for ln in f:
            p = ln.split()
            if len(p) < 5:
                continue
            i, j, k, l = (int(x) for x in p[:4])
            D[i, j, k, l] = float(p[4])
    return m, g, D


def occupations(gamma):
    """Natural occupations (spin-summed, descending)."""
    return np.sort(np.linalg.eigvalsh(0.5 * (gamma + gamma.T)))[::-1]


def _self_check(g, D):
    N = int(round(float(g.trace())))
    dev = float(np.max(np.abs(np.einsum("ikkj->ij", D) - (N - 1) * g)))
    return N, dev


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python qp_bridge/trexio_read.py <path>/mol.h5")
    moldir = sys.argv[1]
    m, g, D = read_rdms(moldir)
    N, dev = _self_check(g, D)
    print(f"mo_num={m}  N={N}  contraction dev={dev:.1e}")
    print("occupations:", np.round(occupations(g), 4))
    order = np.argsort(np.abs(D), axis=None)[::-1]
    print("largest |D[p,q,r,s]|:")
    for flat in order[:12]:
        p, q, r, s = np.unravel_index(flat, D.shape)
        print(f"  D[{p},{q},{r},{s}] = {D[p, q, r, s]:+.6f}")
