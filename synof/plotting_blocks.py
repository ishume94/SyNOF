"""Exact and regressed block diagnostics."""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from synof.config import BASIS
from synof.template import TEMPLATE
from synof.utils import PLOT_STYLE, get_molecule_name
from synof.block_utils import energy_from_jkl, energy_from_nonjkl, reconstruct_jkl_rdm2
from synof.calculations import _build_integrals_no


@plt.rc_context(PLOT_STYLE)
def plot_jkl_diagnosis(basis=BASIS):
    """Plot exact J/K/L and non-JKL contributions and their total-energy errors.

    Reads saved D=Gamma/2 blocks and uses the exact FCI 1-RDM and geometry.
    The common pppp diagonal belongs to E_J only. E_JKL is the two-electron
    contribution; E_total also includes the one-electron and nuclear terms.
    Non-JKL entries come from the full FCI 2-RDM minus its JKL reconstruction.
    Adding their energy gives E_total_full, labeled JKL+non-JKL in the plots.
    Also resolves the non-JKL energy into aaab, aabc, abac, abbc and abcd
    contributions, including their symmetry equivalents. Saves four plots
    as PNG and SVG and a CSV in the calculation's plots folder.
    Returns the energy table in Hartree.
    """
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"
    rows = []
    for root, _, files in os.walk(base):
        if f"{mol_name}_jkl_blocks.npz" not in files:
            continue
        prefix = os.path.join(root, mol_name)
        with open(prefix + "_geometry.json") as f:
            R = json.load(f)["R"]
        C_no = np.load(prefix + "_C_no.npy")
        rdm1_no = np.load(prefix + "_rdm1_no.npy")
        rdm2_no = np.load(prefix + "_rdm2_no.npy")
        E_nuc, h1_no, eri_no = _build_integrals_no(
            R, C_no, mol_name, basis, geometry_folder=root
        )
        with np.load(prefix + "_jkl_blocks.npz") as blocks:
            energies = energy_from_jkl(E_nuc, h1_no, eri_no, rdm1_no, blocks)
            rdm2_non_jkl = rdm2_no - reconstruct_jkl_rdm2(blocks)
        energies.update(energy_from_nonjkl(eri_no, rdm2_no))
        energies["E_non_JKL"] = 0.5 * np.einsum("pqrs,pqrs->", eri_no, rdm2_non_jkl)
        energies["E_JKL_plus_non_JKL"] = energies["E_JKL"] + energies["E_non_JKL"]
        energies["E_total_full"] = energies["E_total"] + energies["E_non_JKL"]
        rows.append({
            "R": R,
            **{name: float(value) for name, value in energies.items()},
            "E_FCI": float(np.load(prefix + "_energies.npy")[1]),
        })
    if not rows:
        raise FileNotFoundError(
            f"No saved J/K/L blocks under '{base}'. Generate the data first."
        )

    data = pd.DataFrame(rows).sort_values("R").reset_index(drop=True)
    data["E_total_minus_FCI"] = data["E_total"] - data["E_FCI"]
    data["E_total_full_minus_FCI"] = data["E_total_full"] - data["E_FCI"]
    plots_dir = os.path.join(base, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    data.to_csv(os.path.join(plots_dir, "jkl_energies.csv"), index=False)

    plt.figure()
    plt.plot(data["R"], data["E_J"], label="J (including diagonal)")
    plt.plot(data["R"], data["E_K"], label="K (off-diagonal)")
    plt.plot(data["R"], data["E_L"], label="L (off-diagonal)")
    plt.plot(data["R"], data["E_JKL"], "k--", linewidth=2, label="J + K + L")
    plt.plot(data["R"], data["E_non_JKL"], label="non-JKL")
    plt.plot(data["R"], data["E_JKL_plus_non_JKL"], ":", linewidth=2, label="JKL+non-JKL")
    plt.xlabel("R (Å)")
    plt.ylabel("Two-electron energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "jkl_contributions.png"), dpi=300)
    plt.savefig(os.path.join(plots_dir, "jkl_contributions.svg"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(data["R"], data["E_FCI"], label="FCI", linewidth=3)
    plt.plot(data["R"], data["E_total"], "--", label="Exact J/K/L approximation", linewidth=3)
    plt.plot(data["R"], data["E_total_full"], ":", label="JKL+non-JKL", linewidth=3)
    plt.xlabel("R (Å)")
    plt.ylabel("Total energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "jkl_energies.png"), dpi=300)
    plt.savefig(os.path.join(plots_dir, "jkl_energies.svg"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(data["R"], data["E_total_minus_FCI"], label="E(exact J/K/L) − E(FCI)")
    plt.plot(data["R"], data["E_total_full_minus_FCI"], "--", label="E(JKL+non-JKL) − E(FCI)")
    plt.axhline(0.0, color="gray", linestyle=":")
    plt.xlabel("R (Å)")
    plt.ylabel("Energy difference (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "jkl_energy_error.png"), dpi=300)
    plt.savefig(os.path.join(plots_dir, "jkl_energy_error.svg"), dpi=300)
    plt.close()

    patterns = ("aaab", "aabc", "abac", "abbc", "abcd")
    columns = [f"E_non_JKL_{pattern}" for pattern in patterns] + ["E_non_JKL"]
    labels = [rf"$\Gamma_{{{pattern}}}$" for pattern in patterns] + ["Sum of all five types"]
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6A51A3", "#222222")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for ax, column, label, color in zip(axes.flat, columns, labels, colors):
        energy = 1000.0 * data[column]
        ax.plot(data["R"], energy, color=color, linewidth=2)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(label, color=color)
        ax.set_ylabel("Energy contribution (mEh)")
        ax.grid(alpha=0.25)
        ax.text(0.03, 0.05, f"max |E| = {energy.abs().max():.3g} mEh",
                transform=ax.transAxes, fontsize=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    for group in (axes.ravel()[:4], axes.ravel()[4:]):
        limits = (min(ax.get_ylim()[0] for ax in group),
                  max(ax.get_ylim()[1] for ax in group))
        for ax in group:
            ax.set_ylim(limits)
    for ax in axes[-1]:
        ax.set_xlabel("R (Å)")
    fig.suptitle(f"{mol_name}: exact non-JKL energy contributions")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for extension in ("png", "svg"):
        fig.savefig(os.path.join(plots_dir, f"nonjkl_type_contributions.{extension}"), dpi=300)
    plt.close(fig)
    print(f"Saved exact J/K/L energy diagnostics in '{plots_dir}'")
    return data


@plt.rc_context(PLOT_STYLE)
def plot_block_regression(results, basis=BASIS):
    """Compare raw/clean block reconstructions, energies, trace and PSD margins."""
    from synof.analysis import compute_energy_from_fci_2rdm, compute_energy_from_predicted_2rdm

    output_dir = results["output_dir"]
    plots = os.path.join(output_dir, "plots")
    os.makedirs(plots, exist_ok=True)
    R, E_fci, E_rdm = compute_energy_from_fci_2rdm(basis=basis)
    table = {"R": R, "E_FCI": E_fci, "E_FCI_RDM": E_rdm}
    for variant in ("raw", "clean"):
        gamma = np.load(os.path.join(output_dir, f"Gamma_{variant}.npy"))
        grid, energy = compute_energy_from_predicted_2rdm(gamma, basis=basis)
        if not np.allclose(grid, R):
            raise ValueError("Block regression and reference geometry grids differ.")
        table[f"E_{variant}"] = energy
        table[f"error_{variant}"] = energy-E_fci
        table[f"trace_error_{variant}"] = results[variant]["trace_error"]
        table[f"minimum_eigenvalue_{variant}"] = results[variant]["minimum_eigenvalue"]
    data = pd.DataFrame(table)
    data.to_csv(os.path.join(plots, "block_diagnostics.csv"), index=False)
    plt.figure()
    plt.plot(R, E_fci, label="FCI", linewidth=3)
    label = "JKL+non-JKL" if results["mode"] == "jkl_nonjkl" else "JKL"
    for variant in ("raw", "clean"):
        plt.plot(R, data[f"E_{variant}"], "--", label=f"{label} ({variant})")
    plt.xlabel("R (Å)")
    plt.ylabel("Total energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots, "block_energies.png"), dpi=300)
    plt.savefig(os.path.join(plots, "block_energies.svg"), dpi=300)
    plt.close()
    for quantity, ylabel in (("error", "Energy difference from FCI (Hartree)"),
                              ("trace_error", "Tr(Γ) − N(N−1)"),
                              ("minimum_eigenvalue", "Minimum eigenvalue of Γ")):
        plt.figure()
        for variant in ("raw", "clean"):
            plt.plot(R, data[f"{quantity}_{variant}"], label=variant)
        plt.axhline(0.0, color="gray", linestyle=":")
        plt.xlabel("R (Å)")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots, f"block_{quantity}.png"), dpi=300)
        plt.savefig(os.path.join(plots, f"block_{quantity}.svg"), dpi=300)
        plt.close()
    return data
