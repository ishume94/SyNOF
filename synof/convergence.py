"""Record block-search losses and plot convergence without importing Julia eagerly."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass
class ConvergenceLoggerSpec:
    """PySR logger_spec interface; record full-dataset retained candidates.

    The interval is in average iterations per population, matching NITERATIONS.
    The first and final observed search states are also saved. Julia writes and
    closes each snapshot so completed snapshots survive an interrupted search.
    Julia multiprocessing also needs ``worker_imports=['SyNOFConvergence']``.
    """

    path: str
    interval: int = 1

    def create_logger(self):
        from pysr.julia_import import jl

        # PySR serializes the runtime logger type when dispatching work. Make
        # its Julia module importable on the head and on newly spawned workers.
        module_dir = str(Path(__file__).with_name("julia").resolve())
        julia_path = os.environ.get("JULIA_LOAD_PATH", "")
        if module_dir not in julia_path.split(os.pathsep):
            os.environ["JULIA_LOAD_PATH"] = module_dir + os.pathsep + julia_path
        jl.seval("directory -> (directory in LOAD_PATH || pushfirst!(LOAD_PATH, directory))")(module_dir)
        jl.seval("using SyNOFConvergence")
        path = Path(self.path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("iteration,population_iterations,complexity,loss,equation\n",
                        encoding="utf-8")
        return jl.SyNOFConvergence.HistoryLogger(str(path), self.interval, -1, None)

    def write_hparams(self, logger, hparams):
        pass

    def close(self, logger):
        from pysr.julia_import import jl

        # Also capture a timeout/early-stop state between regular snapshots.
        jl.seval("SyNOFConvergence.write_snapshot!")(logger)
        logger.snapshot = None


def plot_block_convergence(output_dir, fits=None):
    """Save PNG/SVG loss histories, one per fit, using only saved CSV data.

    Gray points are the retained candidates at each recorded snapshot, not all
    attempted mutations. The shaded step curve is the minimum loss observed so
    far. Losses are the actual search objective, including weights/penalties.
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from synof.utils import PLOT_STYLE

    output_dir = Path(output_dir)
    history_dir = output_dir/"convergence"
    paths = (sorted(history_dir.glob("*.csv")) if fits is None else
             [history_dir/f"{key}.csv" for key in fits])
    plots = output_dir/"plots"
    written = []
    for path in paths:
        data = pd.read_csv(path)
        required = {"iteration", "complexity", "loss", "equation"}
        if not required.issubset(data.columns):
            raise ValueError(f"Missing convergence columns in {path}: {required-set(data.columns)}")
        for column in ("iteration", "loss", "complexity"):
            data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
        data = data[np.isfinite(data["iteration"]) & np.isfinite(data["loss"])].copy()
        if data.empty:
            continue
        if (data["loss"] < 0).any():
            raise ValueError(f"Logarithmic convergence plots require nonnegative losses: {path}")
        data = data.sort_values(["iteration", "loss", "complexity"], kind="stable")
        minima = data.groupby("iteration", sort=True)["loss"].min().cummin()
        positive = data.loc[data["loss"] > 0, "loss"]
        smallest = positive.min() if len(positive) else 1e-15
        floor = max(float(smallest) / 10, np.nextafter(0.0, 1.0))
        has_zero = bool((data["loss"] == 0).any())
        bottom = max(floor / 2, np.nextafter(0.0, 1.0)) if has_zero else floor
        plotted = data["loss"].clip(lower=floor)
        curve = minima.clip(lower=floor)
        best = data.loc[data["loss"].idxmin()]
        best_y = max(float(best["loss"]), floor)

        with plt.rc_context({**PLOT_STYLE, "axes.linewidth": 1.3}):
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.scatter(data["iteration"], plotted, color="0.76", s=20,
                       alpha=0.75, edgecolors="none", label="Retained candidates", zorder=3)
            ax.fill_between(minima.index, bottom, curve, step="post",
                            color="#d9eaf3", label="Best so far", zorder=1)
            ax.step(minima.index, curve, where="post", color="#6999b4", lw=1.4, zorder=2)
            ax.scatter([best["iteration"]], [best_y], s=180, facecolors="none",
                       edgecolors="red", linewidths=2.5, zorder=5)
            ax.annotate(f"Minimum recorded loss: {best['loss']:.3g}\n"
                        f"Complexity: {int(best['complexity'])}",
                        xy=(best["iteration"], best_y), xytext=(0.36, 0.3),
                        textcoords="axes fraction", fontsize=14,
                        arrowprops={"arrowstyle": "->", "color": "black",
                                    "connectionstyle": "arc3,rad=0.15"})
            ax.set_yscale("log")
            ax.set_ylim(bottom=bottom)
            ax.set_xlim(left=0, right=max(float(data["iteration"].max()) * 1.03, 1.0))
            ax.set_xlabel("Number of iterations")
            ax.set_ylabel("Loss")
            ax.set_title(f"Block-search convergence: {path.stem}")
            ax.legend(loc="upper right", frameon=False)
            if has_zero:
                ax.text(0.02, 0.02, f"Zero losses shown at {floor:.1e}",
                        transform=ax.transAxes, fontsize=12)
            fig.tight_layout()
            plots.mkdir(parents=True, exist_ok=True)
            for extension in ("png", "svg"):
                destination = plots/f"convergence_{path.stem}.{extension}"
                fig.savefig(destination, dpi=300)
                written.append(destination)
            plt.close(fig)
    return written


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plot saved SyNOF block-search loss histories.")
    parser.add_argument("output_dir", type=Path, help="Block run directory containing convergence/*.csv")
    args = parser.parse_args()
    paths = plot_block_convergence(args.output_dir)
    if not paths:
        parser.error("No recorded convergence data found; enable BLOCK_CONVERGENCE for a new fit.")
    for path in paths:
        print(path)
