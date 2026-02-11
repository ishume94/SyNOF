import plotly.graph_objects as go
import numpy as np
from synof.config import BASIS, RDM2_SDP_TOL
import os

import pandas as pd
import matplotlib.pyplot as plt
from synof.analysis import compute_energy_from_fci_2rdm, compute_energy_from_predicted_2rdm, compute_frobenius_diff
from synof.template import TEMPLATE
from synof.utils import get_molecule_name


def _rdm2_is_sdp(rdm2, tol):
    """
    Direct PSD check on the 2-RDM reshaped as a (pq, rs) matrix.
    No symmetry-mitigation is applied before diagonalization.
    Returns: (is_sdp, min_eig, max_imag)
    """
    norb = rdm2.shape[0]
    mat = rdm2.reshape(norb * norb, norb * norb)
    eigvals = np.linalg.eigvals(mat)
    max_imag = float(np.max(np.abs(eigvals.imag)))
    min_eig = float(np.min(eigvals.real))
    is_sdp = (max_imag <= tol) and (min_eig >= -tol)
    return is_sdp, min_eig, max_imag


def plot_predicted_energy_sdp(Yhat_tensor, basis=BASIS, tol=RDM2_SDP_TOL):
    """
    Plot E(predicted 2-RDM) vs R, colored by SDP status.
    Green points: SDP, Red points: not SDP.
    """
    print("\n" + "=" * 60)
    print("Generating SDP check plot for predicted 2-RDM...")
    print("=" * 60)

    mol_name = get_molecule_name(TEMPLATE)
    plots_dir = os.path.join(f"{mol_name}_calculations", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    R_pred, E_pred = compute_energy_from_predicted_2rdm(Yhat_tensor, basis=basis)

    sdp_flags = []
    min_eigs = []
    max_imags = []
    for i in range(Yhat_tensor.shape[0]):
        ok, min_eig, max_imag = _rdm2_is_sdp(Yhat_tensor[i], tol)
        sdp_flags.append(ok)
        min_eigs.append(min_eig)
        max_imags.append(max_imag)
    sdp_flags = np.array(sdp_flags, dtype=bool)

    plt.figure()
    plt.scatter(R_pred[sdp_flags], E_pred[sdp_flags], c="green", label="SDP", s=20)
    plt.scatter(R_pred[~sdp_flags], E_pred[~sdp_flags], c="red", label="Not SDP", s=20)
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.title("Predicted 2-RDM Energy with SDP Status")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "predicted_energy_sdp.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

    diag_path = os.path.join(plots_dir, "sdp_diagnostics.log")
    with open(diag_path, "w") as f:
        f.write("# geometry_index R_angstrom max_imag min_eig is_sdp\n")
        for i, (R, max_imag, min_eig, is_sdp) in enumerate(zip(R_pred, max_imags, min_eigs, sdp_flags)):
            f.write(f"{i:4d} {R: .10f} {max_imag: .10e} {min_eig: .10e} {int(is_sdp)}\n")
    print(f"Saved: {diag_path}")

def plot_individual_rdm_elements(Yhat_tensor, eq_tensor=None, basis=BASIS):
    """
    Generate individual plots for each 2-RDM element with equations.
    """
    print("\n" + "=" * 60)
    print("Generating individual plots for each 2-RDM element...")
    print("=" * 60)
    
    from natsort import natsorted
    
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"
    
    # Load FCI 2-RDM data
    rdm2_files = []
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith("_rdm2_no.npy"):
                rdm2_files.append(os.path.join(root, f))
    
    rdm2_files = natsorted(rdm2_files)
    rdm2_fci = np.array([np.load(f) for f in rdm2_files])
    
    # Parse R values from folder names
    from .analysis import _parse_R_from_folder
    R_values = []
    for f in rdm2_files:
        folder = os.path.basename(os.path.dirname(f))
        R = _parse_R_from_folder(folder, mol_name)
        R_values.append(R)
    R_values = np.array(R_values)
    
    # Create subdirectory for element plots
    elements_dir = os.path.join(base, "plots", "rdm_elements")
    os.makedirs(elements_dir, exist_ok=True)
    
    n_samples, norb, _, _, _ = Yhat_tensor.shape
    total_elements = norb ** 4
    
    print(f"Plotting {total_elements} 2-RDM elements...")
    print(f"Shape: ({norb}, {norb}, {norb}, {norb})")
    if eq_tensor is not None:
        print("  Including symbolic equations")
    
    # Plot each element
    count = 0
    for p in range(norb):
        for q in range(norb):
            for r in range(norb):
                for s in range(norb):
                    count += 1
                    
                    # Extract values across all geometries
                    fci_values = rdm2_fci[:, p, q, r, s]
                    pred_values = Yhat_tensor[:, p, q, r, s]
                    
                    # Get equation if available
                    if eq_tensor is not None:
                        equation = str(eq_tensor[p, q, r, s])
                        if len(equation) > 80:
                            equation_short = equation[:77] + "..."
                        else:
                            equation_short = equation
                    else:
                        equation_short = None
                    
                    # Create plot
                    if equation_short:
                        fig, ax = plt.subplots(figsize=(10, 7))
                    else:
                        fig, ax = plt.subplots(figsize=(8, 6))
                    
                    ax.plot(R_values, fci_values, '-', label='FCI', linewidth=4)
                    ax.plot(R_values, pred_values, '--', label='SyNOF', linewidth=4)
                    ax.set_xlabel('R (Å)', fontsize=12)
                    ax.set_ylabel(f'$\\Gamma_{{{p}{q}{r}{s}}}$', fontsize=14)
                    
                    
                    if equation_short:
                        title = f'$\\Gamma_{{{p}{q}{r}{s}}}$\n{equation_short}'
                        ax.set_title(title, fontsize=10, pad=15)
                    else:
                        ax.set_title(f'2-RDM Element $\\Gamma_{{{p}{q}{r}{s}}}$', fontsize=14)
                    
                    ax.legend(fontsize=11)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    
                    # Save
                    filename = f"rdm_element_{p}_{q}_{r}_{s}.png"
                    filepath = os.path.join(elements_dir, filename)
                    plt.savefig(filepath, dpi=150, bbox_inches='tight')
                    plt.close()
                    
                    # Save full equation
                    if eq_tensor is not None:
                        eq_file = os.path.join(elements_dir, f"rdm_element_{p}_{q}_{r}_{s}_equation.txt")
                        with open(eq_file, 'w') as f:
                            f.write(f"Γ[{p},{q},{r},{s}] = {equation}\n")

                            
                    
                    # Progress indicator
                    if count % 10 == 0 or count == total_elements:
                        print(f"  Progress: {count}/{total_elements} elements plotted")
    
    print(f"\n✓ All {total_elements} plots saved in: {elements_dir}")


def plot_diagonal_rdm_elements_only(Yhat_tensor, eq_tensor=None, basis=BASIS):
    """
    Generate plots only for diagonal 2-RDM elements (Γ[p,p,p,p]).
    If eq_tensor is provided, shows the symbolic equation in the title.
    """
    print("\n" + "=" * 60)
    print("Generating plots for diagonal 2-RDM elements...")
    print("=" * 60)
    
    from natsort import natsorted
    
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"
    
    # Load FCI 2-RDM data
    rdm2_files = []
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith("_rdm2_no.npy"):
                rdm2_files.append(os.path.join(root, f))
    
    rdm2_files = natsorted(rdm2_files)
    rdm2_fci = np.array([np.load(f) for f in rdm2_files])
    
    # Parse R values
    from .analysis import _parse_R_from_folder
    R_values = []
    for f in rdm2_files:
        folder = os.path.basename(os.path.dirname(f))
        R = _parse_R_from_folder(folder, mol_name)
        R_values.append(R)
    R_values = np.array(R_values)
    
    # Create subdirectory
    elements_dir = os.path.join(base, "plots", "rdm_diagonal_elements")
    os.makedirs(elements_dir, exist_ok=True)
    
    n_samples, norb, _, _, _ = Yhat_tensor.shape
    
    print(f"Plotting {norb} diagonal 2-RDM elements...")
    if eq_tensor is not None:
        print("  Including symbolic equations in titles")
    
    # Plot diagonal elements only
    for p in range(norb):
        fci_values = rdm2_fci[:, p, p, p, p]
        pred_values = Yhat_tensor[:, p, p, p, p]
        
        # Get equation if available
        if eq_tensor is not None:
            equation = str(eq_tensor[p, p, p, p])
            # Truncate if too long for title
            if len(equation) > 80:
                equation_short = equation[:77] + "..."
            else:
                equation_short = equation
        else:
            equation_short = None
        
        # Create figure with extra space for equation
        if equation_short:
            fig, ax = plt.subplots(figsize=(10, 7))
        else:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(R_values, fci_values, '-', label='FCI', linewidth=4)
        ax.plot(R_values, pred_values, '--', label='SyNOF', linewidth=4)
        ax.set_xlabel('R (Å)', fontsize=12)
        ax.set_ylabel(f'$\\Gamma_{{{p}{p}{p}{p}}}$', fontsize=14)
        
        # Title with equation
        if equation_short:
            title = f'$\\Gamma_{{{p}{p}{p}{p}}}$\n{equation_short}'
            ax.set_title(title, fontsize=11, pad=15)
        else:
            ax.set_title(f'Diagonal 2-RDM Element $\\Gamma_{{{p}{p}{p}{p}}}$', fontsize=14)
        
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f"rdm_diagonal_{p}_{p}_{p}_{p}.png"
        filepath = os.path.join(elements_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Plotted Γ[{p},{p},{p},{p}]")
        
        # Also save full equation to text file if available
        if eq_tensor is not None:
            eq_file = os.path.join(elements_dir, f"rdm_diagonal_{p}_{p}_{p}_{p}_equation.txt")
            with open(eq_file, 'w') as f:
                f.write(f"Γ[{p},{p},{p},{p}] = {equation}\n")
    
    print(f"\n✓ All {norb} diagonal plots saved in: {elements_dir}")
    if eq_tensor is not None:
        print(f"  Full equations saved as .txt files alongside plots")


def plot_selected_rdm_elements(Yhat_tensor, element_indices=None, basis=BASIS):
    """
    Plot specific 2-RDM elements.
    
    Parameters:
    -----------
    element_indices : list of tuples
        List of (p,q,r,s) indices to plot. If None, plots diagonals + a few off-diagonals.
    """
    print("\n" + "=" * 60)
    print("Generating plots for selected 2-RDM elements...")
    print("=" * 60)
    
    from natsort import natsorted
    
    mol_name = get_molecule_name(TEMPLATE)
    base = f"{mol_name}_calculations"
    
    # Load FCI 2-RDM data
    rdm2_files = []
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith("_rdm2_no.npy"):
                rdm2_files.append(os.path.join(root, f))
    
    rdm2_files = natsorted(rdm2_files)
    rdm2_fci = np.array([np.load(f) for f in rdm2_files])
    
    # Parse R values
    from .analysis import _parse_R_from_folder
    R_values = []
    for f in rdm2_files:
        folder = os.path.basename(os.path.dirname(f))
        R = _parse_R_from_folder(folder, mol_name)
        R_values.append(R)
    R_values = np.array(R_values)
    
    # Create subdirectory
    elements_dir = os.path.join(base, "plots", "rdm_selected_elements")
    os.makedirs(elements_dir, exist_ok=True)
    
    n_samples, norb, _, _, _ = Yhat_tensor.shape
    
    # Default: plot diagonals and some off-diagonals
    if element_indices is None:
        element_indices = []
        # All diagonals
        for p in range(norb):
            element_indices.append((p, p, p, p))
        # Some off-diagonals
        for p in range(norb):
            for q in range(p+1, norb):
                element_indices.append((p, q, p, q))
                if len(element_indices) >= 20:  # Limit to 20 plots
                    break
            if len(element_indices) >= 20:
                break
    
    print(f"Plotting {len(element_indices)} selected 2-RDM elements...")
    
    for p, q, r, s in element_indices:
        fci_values = rdm2_fci[:, p, q, r, s]
        pred_values = Yhat_tensor[:, p, q, r, s]
        
        plt.figure(figsize=(8, 6))
        plt.plot(R_values, fci_values, '-', label='FCI', linewidth=4)
        plt.plot(R_values, pred_values, '--', label='SyNOF', linewidth=4)
        plt.xlabel('R (Å)', fontsize=12)
        plt.ylabel(f'$\\Gamma_{{{p}{q}{r}{s}}}$', fontsize=14)
        plt.title(f'2-RDM Element $\\Gamma_{{{p}{q}{r}{s}}}$', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f"rdm_element_{p}_{q}_{r}_{s}.png"
        filepath = os.path.join(elements_dir, filename)
        plt.savefig(filepath, dpi=200)
        plt.close()
        
        print(f"  ✓ Plotted Γ[{p},{q},{r},{s}]")
    
    print(f"\n✓ All {len(element_indices)} plots saved in: {elements_dir}")

def plot_energies_and_frobenius(Yhat_tensor, eq_tensor=None, basis=BASIS, plot_all_elements=True):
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
    
    print("\n" + "-" * 60)
    
    # plot_individual_rdm_elements(Yhat_tensor, eq_tensor=eq_tensor, basis=basis)
    plot_diagonal_rdm_elements_only(Yhat_tensor, eq_tensor=eq_tensor, basis=BASIS)

    # Plot 1: energies
    plt.figure()
    plt.plot(R_fci, E_fci_ref, label="E(FCI)", linewidth=3)
    plt.plot(R_fci, E_pred, "--", label="E(SyNOF)", linewidth=3)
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
    plt.plot(R_fci, E_fci_ref, label="E(FCI) from PySCF", linewidth=3)
    plt.plot(R_fci, E_from_2rdm, "--", label="E from FCI 2-RDM (NO)", linewidth=3)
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
    plt.plot(R_fci, np.abs(E_fci_ref-E_pred), label="|E(FCI) - E(SyNOF)|")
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
    
    # Plot 6: SDP status for predicted 2-RDM
    plot_predicted_energy_sdp(Yhat_tensor, basis=basis, tol=RDM2_SDP_TOL)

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
