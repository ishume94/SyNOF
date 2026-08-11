"""SyFES-style search-trajectory plot for SyNOF (PLOT-ONLY).

This script performs NO symbolic regression. Training is done by the main
pipeline (a serial, logged PySR pass), which must write the following into the
configured molecule-and-basis calculation directory under
plots/search_trajectory/ :

  trajectory_manifest.json   index -> per element: pqrs, tag, npy, equation,
                             best_loss, n_candidates  (plus molecule, niter)
  traj_{tag}.npy             1-D array of every candidate's L1 loss in
                             evaluation order (the "number of mutations" axis).
                             This is the gray cloud + cumulative-min + red circle.

Given those files, this renders, per element: gray candidate cloud + blue
cumulative-min region + red circle on the rediscovered form, plus a combined
overview. It reuses exactly what was trained, so the plot can never diverge
from the run that produced it.

Usage:
  python make_trajectory_plot.py
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synof.template import TEMPLATE
from synof.utils import get_calculation_directory

BASE = get_calculation_directory(TEMPLATE)
OUTDIR = os.path.join(BASE, "plots", "search_trajectory")
MANIFEST = os.path.join(OUTDIR, "trajectory_manifest.json")


def draw(ax, pqrs, losses, eq):
    tiny = np.finfo(float).tiny
    yv = np.maximum(losses, tiny)
    x = np.arange(1, yv.size + 1)
    cummin = np.minimum.accumulate(yv)
    bi = int(np.argmin(yv))
    # Readable band: floor just below the rediscovered form, top at the bulk of
    # the cloud (ignore division-blowup outliers via a high percentile).
    ymin = max(yv.min() * 0.2, 1e-16)
    ymax = max(np.percentile(yv, 95) * 3.0, ymin * 1e3)

    ax.scatter(x, yv, s=7, c="0.6", alpha=0.35, edgecolors="none",
               rasterized=True, label="candidate forms")
    ax.fill_between(x, cummin, ymin, step="post", color="tab:blue", alpha=0.18,
                    label="cumulative-min error")
    ax.scatter([bi + 1], [yv[bi]], s=170, facecolors="none", edgecolors="red",
               linewidths=2.0, zorder=5, label="rediscovered form")
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Number of mutations")
    ax.set_ylabel(r"L1 error  $|\Gamma_{pqrs}-\widehat{\Gamma}|$")
    p, q, r, s = pqrs
    eq_short = eq if len(eq) <= 38 else eq[:35] + "..."
    ax.set_title(
        rf"$\Gamma_{{{p}{q}{r}{s}}}$   best: {eq_short}   (@ {bi + 1} muts)",
        fontsize=10,
    )
    ax.grid(True, which="both", alpha=0.2)


def plot():
    if not os.path.exists(MANIFEST):
        raise FileNotFoundError(
            f"No manifest at '{MANIFEST}'. Run the training pipeline (main) first "
            "so it writes trajectory_manifest.json + traj_*.npy here."
        )
    with open(MANIFEST) as f:
        manifest = json.load(f)

    entries = manifest["elements"]
    results = []
    for e in entries:
        losses = np.load(os.path.join(OUTDIR, e["npy"]))
        pqrs = tuple(e["pqrs"])
        results.append((pqrs, losses, e["equation"]))

        fig, ax = plt.subplots(figsize=(7, 5))
        draw(ax, pqrs, losses, e["equation"])
        ax.legend(fontsize=9, loc="upper right")
        plt.tight_layout()
        path = os.path.join(OUTDIR, f"search_trajectory_{e['tag']}.png")
        plt.savefig(path, dpi=200)
        plt.close()
        print(f"Saved: {path}")

    # Combined overview
    n = len(results)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4.6 * nrows),
                             squeeze=False)
    for i, (pqrs, losses, eq) in enumerate(results):
        draw(axes[i // ncols][i % ncols], pqrs, losses, eq)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    overview = os.path.join(OUTDIR, "search_trajectory_overview.png")
    plt.savefig(overview, dpi=200)
    plt.close()
    print(f"Saved overview: {overview}")


if __name__ == "__main__":
    plot()
