import plotly.graph_objects as go
import numpy as np
from config import BASIS
import os

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 

from config import BASIS
from analysis import compute_energy_from_fci_2rdm, compute_energy_from_predicted_2rdm, compute_frobenius_diff
from template import TEMPLATE
from utils import get_molecule_name

def plot_energies_and_frobenius(Yhat_tensor, basis=BASIS):
    """
    Produces:
      (1) E_FCI(R), E_from_FCI_2RDM(R), E_from_pred_2RDM(R)
      (2) Frobenius norm difference vs R
    Saves all plots in the molecule's calculations folder.
    """
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)
    
    # Get molecule name and create plots subdirectory
    mol_name = get_molecule_name(TEMPLATE)
    plots_dir = os.path.join(f"{mol_name}_calculations", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    R_fci, E_fci_ref, E_from_2rdm = compute_energy_from_fci_2rdm(basis=basis)
    R_pred, E_pred = compute_energy_from_predicted_2rdm(Yhat_tensor, basis=basis)
    R_frob, frob = compute_frobenius_diff(Yhat_tensor)

    # Basic consistency check (same grid)
    assert np.allclose(R_fci, R_pred) and np.allclose(R_fci, R_frob), \
        "Inconsistent R grids between datasets."

    # Plot 1: energies
    plt.figure()
    plt.plot(R_fci, E_fci_ref, label="E(FCI) from PySCF")
    #plt.plot(R_fci, E_from_2rdm, "--", label="E from FCI 2-RDM (NO)")
    plt.plot(R_fci, E_pred, "*", label="E from predicted 2-RDM")
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "energies_comparison.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

    # Plot 2: Frobenius norm
    plt.figure()
    plt.plot(R_frob, frob)
    plt.xlabel("R (Å)")
    plt.ylabel(r"$\|\Gamma_{\mathrm{FCI}} - \Gamma_{\mathrm{pred}}\|_F$")
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "frobenius_comparison.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

    # Plot 3: Sanity Check (2RDM from FCI in NO calculated energy vs FCI energy)
    plt.figure()
    plt.plot(R_fci, E_fci_ref, label="E(FCI) from PySCF")
    plt.plot(R_fci, E_from_2rdm, "--", label="E from FCI 2-RDM (NO)")
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "Sanity_Check.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

    # Plot 4: Prediction errors
    plt.figure()
    plt.plot(R_fci, np.abs(E_fci_ref-E_pred), label="|E(FCI) - E(pred)|")
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "Errors.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

    # Plot 5: Sanity check errors
    plt.figure()
    plt.plot(R_fci, np.abs(E_fci_ref-E_from_2rdm), label="|E(FCI) - E(2RDM_{NO})|")
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "Error-Sanity.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")
    
    print(f"All plots generated successfully in '{plots_dir}'!")




def plot_interactive_equations(Yhat_tensor, eq_tensor, basis=BASIS):
    """
    Create an interactive plot showing equations on hover.
    Each point shows a summary of equations for that geometry.
    """
    
    print("\n" + "=" * 60)
    print("Generating interactive plot with equations...")
    print("=" * 60)
    
    mol_name = get_molecule_name(TEMPLATE)
    plots_dir = os.path.join(f"{mol_name}_calculations", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    R_fci, E_fci_ref, E_from_2rdm = compute_energy_from_fci_2rdm(basis=basis)
    R_pred, E_pred = compute_energy_from_predicted_2rdm(Yhat_tensor, basis=basis)
    
    # Create hover text with sample equations for each R point
    hover_texts = []
    for i, R in enumerate(R_fci):
        # Get a few example equations for this geometry
        norb = eq_tensor.shape[0]
        text = f"<b>R = {R:.4f} Å</b><br>"
        text += f"E(FCI) = {E_fci_ref[i]:.6f} Ha<br>"
        text += f"E(pred) = {E_pred[i]:.6f} Ha<br>"
        text += f"Error = {abs(E_fci_ref[i] - E_pred[i]):.2e} Ha<br><br>"
        text += "<b>Sample equations:</b><br>"
        
        # Show a few representative equations (e.g., diagonal elements)
        for p in range(min(3, norb)):
            eq = str(eq_tensor[p, p, p, p])
            # Truncate if too long
            if len(eq) > 50:
                eq = eq[:47] + "..."
            text += f"Γ[{p},{p},{p},{p}] = {eq}<br>"
        
        if norb > 3:
            text += f"<i>... and {norb**4 - 3} more equations</i>"
        
        hover_texts.append(text)
    
    # Create interactive plot
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=R_fci,
        y=E_fci_ref,
        mode='lines+markers',
        name='E(FCI)',
        line=dict(color='blue', width=2),
        marker=dict(size=8),
        hovertext=hover_texts,
        hoverinfo='text'
    ))
    
    fig.add_trace(go.Scatter(
        x=R_pred,
        y=E_pred,
        mode='lines+markers',
        name='E(predicted)',
        line=dict(color='red', width=2, dash='dash'),
        marker=dict(size=8),
        hovertext=hover_texts,
        hoverinfo='text'
    ))
    
    fig.update_layout(
        title=f"{mol_name} Energy Curve with Symbolic Equations",
        xaxis_title="R (Å)",
        yaxis_title="Energy (Hartree)",
        hovermode='closest',
        width=1000,
        height=600
    )
    
    plot_path = os.path.join(plots_dir, "interactive_equations.html")
    fig.write_html(plot_path)
    print(f"Saved: {plot_path}")
    print("Open this HTML file in a browser to see equations on hover!")