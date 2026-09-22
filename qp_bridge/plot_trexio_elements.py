"""Per-element 2-RDM plots vs R from a TREXIO scan (qp run export_trexio, text
backend). For each geometry <base>/<rtag>/mol.h5/ it reads the chemist 2-RDM and
1-RDM (trexio_read), then writes one PNG per element, Gamma_pqrs vs R, in BOTH:
  plots/rdm_elements_mo/  canonical MO basis, exactly as exported
  plots/rdm_elements_no/  natural-orbital basis (1-RDM diagonalized, occ-sorted)
mirroring SyNOF's rdm_elements/ layout. Only the FCI (qp2) curve is drawn; the
symbolic-fit overlay + equation come from the separate SR step.

NO-basis caveat: orbitals are ordered by occupation per geometry (no cross-R
tracking), so near-degenerate NOs can swap labels and make a curve jump.

Run (numpy + matplotlib):
  python qp_bridge/plot_trexio_elements.py <base>
  python qp_bridge/plot_trexio_elements.py <base> --top 8
  python qp_bridge/plot_trexio_elements.py <base> --elements 0,0,0,0 0,0,1,1
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trexio_read import read_rdms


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


def _to_no(g, D):
    """Rotate the chemist 2-RDM into the natural-orbital basis; occ descending."""
    w, U = np.linalg.eigh(0.5 * (g + g.T))
    order = np.argsort(w)[::-1]
    occ = w[order]
    U = U[:, order]
    D_no = np.einsum("ijkl,ip,jq,kr,ls->pqrs", D, U, U, U, U, optimize=True)
    return occ, D_no


def _parse_elements(argv):
    if "--elements" not in argv:
        return None
    out = []
    for tok in argv[argv.index("--elements") + 1:]:
        if tok.startswith("--"):
            break
        out.append(tuple(int(x) for x in tok.split(",")))
    return out


def _auto_elements(D_stack, k):
    scores = np.max(np.abs(D_stack), axis=0)
    m = D_stack.shape[1]
    cand = sorted(((scores[p, q, r, s], (p, q, r, s))
                   for p in range(m) for q in range(m)
                   for r in range(m) for s in range(m)),
                  reverse=True)
    seen, chosen = set(), []
    for _, idx in cand:
        key = min(idx, (idx[1], idx[0], idx[3], idx[2]),
                  (idx[2], idx[3], idx[0], idx[1]))
        if key in seen:
            continue
        seen.add(key)
        chosen.append(idx)
        if len(chosen) >= k:
            break
    return chosen


def _plot_elements(R, D_stack, elements, outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    for (p, q, r, s) in elements:
        plt.figure()
        plt.plot(R, D_stack[:, p, q, r, s], linewidth=3, label="FCI (qp2)")
        plt.xlabel("R (Å)")
        plt.ylabel(rf"$\Gamma_{{{p}{q}{r}{s}}}$")
        plt.title(rf"$\Gamma_{{{p}{q}{r}{s}}}$   ({tag})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"rdm_element_{p}_{q}_{r}_{s}.png"), dpi=200)
        plt.close()
    return len(elements)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python qp_bridge/plot_trexio_elements.py <base> "
                         "[--top N] [--elements p,q,r,s ...]")
    base = sys.argv[1]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 6
    rtags, Rs = _read_manifest(base)

    Dmo_list, Dno_list, occ_list, kept_R = [], [], [], []
    for rtag, R in zip(rtags, Rs):
        moldir = os.path.join(base, rtag, "mol.h5")
        if not os.path.isdir(moldir):
            print(f"  R={R}: missing {moldir}, skipped")
            continue
        _, g, D = read_rdms(moldir)
        occ, D_no = _to_no(g, D)
        Dmo_list.append(D)
        Dno_list.append(D_no)
        occ_list.append(occ)
        kept_R.append(R)
    if not kept_R:
        raise SystemExit(f"no mol.h5 exports found under {base}; run the TREXIO scan first")

    R = np.array(kept_R)
    Dmo = np.array(Dmo_list)
    Dno = np.array(Dno_list)
    occ = np.array(occ_list)
    elements = _parse_elements(sys.argv)
    plots = os.path.join(base, "plots")
    os.makedirs(plots, exist_ok=True)

    plt.figure()
    for p in range(occ.shape[1]):
        plt.plot(R, occ[:, p], label=f"n{p}")
    plt.xlabel("R (Å)")
    plt.ylabel("occupation (0..2)")
    plt.title("natural occupations (qp2/FCI)")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(plots, "qp_occupations.png"), dpi=200)
    plt.close()

    n_mo = _plot_elements(R, Dmo, elements or _auto_elements(Dmo, top),
                          os.path.join(plots, "rdm_elements_mo"), "canonical MO")
    n_no = _plot_elements(R, Dno, elements or _auto_elements(Dno, top),
                          os.path.join(plots, "rdm_elements_no"), "natural orbital")
    print(f"{len(R)} geometries; wrote {n_mo} MO + {n_no} NO element PNGs")
    print(f"  {plots}/rdm_elements_mo/  and  {plots}/rdm_elements_no/")
    print(f"  {plots}/qp_occupations.png")


if __name__ == "__main__":
    main()
