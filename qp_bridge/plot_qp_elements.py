"""Plot natural occupations and NO-basis 2-RDM elements vs R from the qp2 bridge
(qp_rdm.py output), mirroring SyNOF's element plots.

Run in the SyNOF environment, after qp_rdm.py:
  python qp_bridge/plot_qp_elements.py <mol>_qp
  python qp_bridge/plot_qp_elements.py <mol>_qp --elements 6,7,6,7 4,6,4,6
Elements are chemist D[p,q,r,s], 0-based, matching SyNOF. With no --elements the
largest-magnitude off-diagonal blocks are chosen automatically.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def _parse_elements(argv):
    if "--elements" not in argv:
        return None
    out = []
    for tok in argv[argv.index("--elements") + 1:]:
        if tok.startswith("--"):
            break
        out.append(tuple(int(x) for x in tok.split(",")))
    return out


def _auto_elements(D, k=6):
    scores = np.max(np.abs(D), axis=0)
    m = D.shape[1]
    cand = sorted(
        ((scores[p, q, r, s], (p, q, r, s))
         for p in range(m) for q in range(m) for r in range(m) for s in range(m)
         if not (p == q == r == s)),
        reverse=True,
    )
    seen, chosen = set(), []
    for _, idx in cand:
        key = min(idx, (idx[1], idx[0], idx[3], idx[2]),
                  (idx[2], idx[3], idx[0], idx[1]))   # SyNOF-equivalent orbit
        if key in seen:
            continue
        seen.add(key)
        chosen.append(idx)
        if len(chosen) >= k:
            break
    return chosen


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python qp_bridge/plot_qp_elements.py <mol>_qp")
    base = sys.argv[1]
    R = np.load(os.path.join(base, "qp_R.npy"))
    occ = np.load(os.path.join(base, "qp_occ.npy"))
    D = np.load(os.path.join(base, "qp_rdm2_no_chem.npy"))
    mol = os.path.basename(base.rstrip("/")).replace("_qp", "")
    plots = os.path.join(base, "plots")
    os.makedirs(plots, exist_ok=True)

    plt.figure()
    for p in range(occ.shape[1]):
        plt.plot(R, occ[:, p], label=f"n{p}")
    plt.xlabel("R (Å)"); plt.ylabel("occupation (0..2)")
    plt.title(f"{mol} (qp2/FCI): natural occupations")
    plt.legend(fontsize=7, ncol=2); plt.tight_layout()
    p1 = os.path.join(plots, "qp_occupations.png")
    plt.savefig(p1, dpi=200); plt.close()

    elements = _parse_elements(sys.argv) or _auto_elements(D)
    plt.figure()
    for (p, q, r, s) in elements:
        plt.plot(R, D[:, p, q, r, s], label=f"D[{p},{q},{r},{s}]")
    plt.xlabel("R (Å)"); plt.ylabel("D (chemist, NO basis)")
    plt.title(f"{mol} (qp2/FCI): 2-RDM elements")
    plt.legend(fontsize=7, ncol=2); plt.tight_layout()
    p2 = os.path.join(plots, "qp_rdm2_elements.png")
    plt.savefig(p2, dpi=200); plt.close()
    print(f"Wrote {p1}\nWrote {p2}\nelements: {elements}")


if __name__ == "__main__":
    main()
