import plotly.graph_objects as go
import numpy as np
from .config import BASIS
import os

import plotly.graph_objects as go
import numpy as np
import os

def plot_interactive_equations(Yhat_tensor, eq_tensor, basis=BASIS):
    """
    Create an interactive plot showing equations on hover.
    Each point shows a summary of equations for that geometry.
    """
    from .template import TEMPLATE
    from .utils import get_molecule_name
    from .analysis import compute_energy_from_fci_2rdm, compute_energy_from_predicted_2rdm
    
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
