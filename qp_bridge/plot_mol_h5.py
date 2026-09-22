"""Plot the 2-RDM of ONE TREXIO export (mol.h5/ directory) as a heatmap.
Reshapes Gamma[p,q,r,s] into the matrix M[(p,q),(r,s)] and shows it.

  python qp_bridge/plot_mol_h5.py <path>/mol.h5
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trexio_read import read_rdms

moldir = sys.argv[1]
m, g, D = read_rdms(moldir)
M = D.reshape(m * m, m * m)

vmax = np.abs(M).max()
plt.figure(figsize=(6, 5))
plt.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
plt.colorbar(label=r"$\Gamma_{pq,rs}$")
plt.xlabel("(r, s)")
plt.ylabel("(p, q)")
plt.title(f"2-RDM heatmap  (mo_num={m})")
plt.tight_layout()
out = os.path.join(os.path.dirname(moldir.rstrip("/")) or ".", "rdm2_heatmap.png")
plt.savefig(out, dpi=200)
plt.close()
print("wrote", out)
