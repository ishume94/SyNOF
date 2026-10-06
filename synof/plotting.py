import plotly.graph_objects as go
import numpy as np
from synof.config import BASIS, RDM2_SDP_TOL, PASS_INTEGRALS
import os
import re

import pandas as pd
import matplotlib.pyplot as plt
from synof import config as cfg
from synof.analysis import (
    compute_energy_from_fci_2rdm,
    compute_energy_from_predicted_2rdm,
    compute_frobenius_diff,
)
from synof.template import TEMPLATE
from synof.utils import PLOT_STYLE, get_molecule_name



def _one_body_integral_indices(norb):
    return [(i, j) for i in range(norb) for j in range(i, norb)]


def _two_body_integral_indices(norb):
    pair_indices = _one_body_integral_indices(norb)
    return [
        (p, q, r, s)
        for pair_pos, (p, q) in enumerate(pair_indices)
        for r, s in pair_indices[pair_pos:]
    ]


def _integral_display_name_map(norb):
    display_names = {
        f"h_{i}_{j}": f"⟨{i}|h|{j}⟩"
        for i, j in _one_body_integral_indices(norb)
    }
    display_names.update(
        {
            f"g_{p}_{q}_{r}_{s}": f"⟨{p}{r}|{q}{s}⟩"
            for p, q, r, s in _two_body_integral_indices(norb)
        }
    )
    return display_names


def _format_equation_for_plot(equation, norb):
    if not PASS_INTEGRALS:
        return equation

    display_names = _integral_display_name_map(norb)
    names = sorted(display_names, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])("
        + "|".join(re.escape(name) for name in names)
        + r")(?![A-Za-z0-9_])"
    )
    return pattern.sub(lambda match: display_names[match.group(0)], equation)


def _threshold_tag(threshold):
    return f"{threshold:.1e}".replace("+", "")


def _rdm2_is_sdp(rdm2, tol):
    """
    SDP check for a PySCF-style 2-RDM.
    PySCF ordering is D[p,q,r,s] = <a_p^+ a_r^+ a_s a_q>.
    The SDP matrix is M[(p,r),(q,s)] = D[p,q,r,s].
    Returns: (is_sdp, min_eig, max_antiherm)
    """
    norb = rdm2.shape[0]
    mat = rdm2.transpose(0, 2, 1, 3).reshape(norb * norb, norb * norb)
    max_antiherm = float(np.max(np.abs(mat - mat.conj().T)))
    mat_herm = 0.5 * (mat + mat.conj().T)
    eigvals = np.linalg.eigvalsh(mat_herm)
    min_eig = float(np.min(eigvals))
    is_sdp = (max_antiherm <= tol) and (min_eig >= -tol)
    return is_sdp, min_eig, max_antiherm


def _collect_fci_energy_and_rdm2_from_files(mol_name):
    """
    Load FCI energies and FCI 2-RDM tensors directly from pipeline output files.
    Returns arrays sorted by geometry R:
      R_fci, E_fci_ref, rdm2_fci
    """
    from .analysis import _parse_R_from_folder

    base = f"{mol_name}_calculations"
    rows = []

    for root, _, files in os.walk(base):
        rdm2_file = None
        energies_file = None
        for filename in files:
            full_path = os.path.join(root, filename)
            if filename.endswith("_rdm2_no.npy"):
                rdm2_file = full_path
            elif filename.endswith("_energies.npy"):
                energies_file = full_path

        if rdm2_file is None or energies_file is None:
            continue

        folder = os.path.basename(root)
        R = _parse_R_from_folder(folder, mol_name)
        E_fci = float(np.load(energies_file)[1])  # [E_rhf, E_fci]
        rdm2_fci = np.load(rdm2_file)
        rows.append((R, E_fci, rdm2_fci))

    if not rows:
        raise FileNotFoundError(
            f"No geometry folders with both '*_energies.npy' and '*_rdm2_no.npy' found in '{base}'."
        )

    rows.sort(key=lambda t: t[0])
    R_fci = np.array([row[0] for row in rows], dtype=float)
    E_fci_ref = np.array([row[1] for row in rows], dtype=float)
    rdm2_fci = np.array([row[2] for row in rows])
    return R_fci, E_fci_ref, rdm2_fci


def _compute_sdp_diagnostics(rdm2_tensor, tol):
    """
    Compute SDP status and eig diagnostics for each 2-RDM in a tensor batch.
    Returns:
      sdp_flags (bool array), min_eigs (float array), max_antiherms (float array)
    """
    sdp_flags = []
    min_eigs = []
    max_antiherms = []
    for i in range(rdm2_tensor.shape[0]):
        ok, min_eig, max_antiherm = _rdm2_is_sdp(rdm2_tensor[i], tol)
        sdp_flags.append(ok)
        min_eigs.append(min_eig)
        max_antiherms.append(max_antiherm)
    return (
        np.array(sdp_flags, dtype=bool),
        np.array(min_eigs, dtype=float),
        np.array(max_antiherms, dtype=float),
    )


def _rdm2_trace(rdm2):
    """
    Trace of the 2-RDM in SDP-matrix ordering M[(p,r),(q,s)] = D[p,q,r,s]:
      Tr(M) = sum_{p,r} D[p,p,r,r]
    """
    return float(np.real(np.einsum("pprr->", rdm2)))


def _collect_trace_targets_from_occ_files(mol_name):
    """
    Build trace targets N(N-1) from spin-summed occupations for each geometry.
    Returns arrays sorted by geometry R:
      R_occ, trace_targets, n_electrons
    """
    from natsort import natsorted
    from .analysis import _parse_R_from_folder

    base = f"{mol_name}_calculations"
    occ_files = []

    for root, _, files in os.walk(base):
        for filename in files:
            if filename.endswith("_occ_spin_summed.npy"):
                occ_files.append(os.path.join(root, filename))

    if not occ_files:
        raise FileNotFoundError(f"No '*_occ_spin_summed.npy' files found in '{base}'.")

    rows = []
    for occ_file in natsorted(occ_files):
        folder = os.path.basename(os.path.dirname(occ_file))
        R = _parse_R_from_folder(folder, mol_name)
        occ = np.load(occ_file)
        n_electrons = float(np.sum(occ))
        trace_target = n_electrons * (n_electrons - 1.0)
        rows.append((R, trace_target, n_electrons))

    rows.sort(key=lambda t: t[0])
    R_occ = np.array([row[0] for row in rows], dtype=float)
    trace_targets = np.array([row[1] for row in rows], dtype=float)
    n_electrons = np.array([row[2] for row in rows], dtype=float)
    return R_occ, trace_targets, n_electrons


def _compute_trace_diagnostics(rdm2_tensor, trace_targets, tol):
    """
    Compute trace diagnostics for each 2-RDM in a tensor batch.
    Returns:
      trace_flags (bool array), traces (float array), abs_errors (float array)
    """
    traces = np.array([_rdm2_trace(rdm2_tensor[i]) for i in range(rdm2_tensor.shape[0])], dtype=float)
    trace_targets = np.asarray(trace_targets, dtype=float)
    if trace_targets.shape != traces.shape:
        raise ValueError(
            f"Trace target shape {trace_targets.shape} does not match trace values {traces.shape}."
        )
    abs_errors = np.abs(traces - trace_targets)
    trace_flags = abs_errors <= tol
    return trace_flags, traces, abs_errors


@plt.rc_context(PLOT_STYLE)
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

    pred_sdp_flags, pred_min_eigs, pred_max_antiherms = _compute_sdp_diagnostics(Yhat_tensor, tol)

    plt.figure()
    plt.scatter(R_pred[pred_sdp_flags], E_pred[pred_sdp_flags], c="green", label="SDP", s=20)
    plt.scatter(R_pred[~pred_sdp_flags], E_pred[~pred_sdp_flags], c="red", label="Not SDP", s=20)
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.title("SyNOF 2-RDM Energy with SDP Status")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "predicted_energy_sdp.png")
    plt.savefig(plot_path, dpi=300)
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

    diag_path = os.path.join(plots_dir, "sdp_diagnostics.log")
    with open(diag_path, "w") as f:
        f.write("# geometry_index R_angstrom max_antiherm min_eig is_sdp\n")
        for i, (R, max_antiherm, min_eig, is_sdp) in enumerate(
            zip(R_pred, pred_max_antiherms, pred_min_eigs, pred_sdp_flags)
        ):
            f.write(f"{i:4d} {R: .10f} {max_antiherm: .10e} {min_eig: .10e} {int(is_sdp)}\n")
    print(f"Saved: {diag_path}")

    # FullCI reference data (loaded directly from pipeline files)
    R_fci, E_fci_ref, rdm2_fci = _collect_fci_energy_and_rdm2_from_files(mol_name)
    fci_sdp_flags, fci_min_eigs, fci_max_antiherms = _compute_sdp_diagnostics(rdm2_fci, tol)

    plt.figure()
    plt.scatter(R_fci[fci_sdp_flags], E_fci_ref[fci_sdp_flags], c="green", label="SDP", s=20)
    plt.scatter(R_fci[~fci_sdp_flags], E_fci_ref[~fci_sdp_flags], c="red", label="Not SDP", s=20)
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.title("FullCI 2-RDM Energy with SDP Status")
    plt.legend()
    plt.tight_layout()
    fci_plot_path = os.path.join(plots_dir, "fci_energy_sdp.png")
    plt.savefig(fci_plot_path, dpi=300)
    plt.savefig(os.path.splitext(fci_plot_path)[0] + ".svg", dpi=300)
    plt.close()
    print(f"Saved: {fci_plot_path}")

    fci_diag_path = os.path.join(plots_dir, "fci_sdp_diagnostics.log")
    with open(fci_diag_path, "w") as f:
        f.write("# geometry_index R_angstrom max_antiherm min_eig is_sdp\n")
        for i, (R, max_antiherm, min_eig, is_sdp) in enumerate(
            zip(R_fci, fci_max_antiherms, fci_min_eigs, fci_sdp_flags)
        ):
            f.write(f"{i:4d} {R: .10f} {max_antiherm: .10e} {min_eig: .10e} {int(is_sdp)}\n")
    print(f"Saved: {fci_diag_path}")

    # Trace condition diagnostics for predicted 2-RDM + FullCI reference trace
    if not np.allclose(R_pred, R_fci):
        raise ValueError("Inconsistent R grids between predicted and FullCI datasets.")

    R_occ, trace_targets, n_electrons = _collect_trace_targets_from_occ_files(mol_name)
    if not np.allclose(R_pred, R_occ):
        raise ValueError("Inconsistent R grids between predicted tensors and occupation files.")

    pred_trace_flags, pred_traces, pred_trace_abs_errors = _compute_trace_diagnostics(
        Yhat_tensor, trace_targets, tol
    )
    _, fci_traces, fci_trace_abs_errors = _compute_trace_diagnostics(
        rdm2_fci, trace_targets, tol
    )

    trace_diag_path = os.path.join(plots_dir, "trace_diagnostics.log")
    with open(trace_diag_path, "w") as f:
        f.write(
            "# geometry_index R_angstrom N_electrons trace_target pred_trace pred_abs_error "
            "is_trace_ok fci_trace fci_abs_error\n"
        )
        for i, (R, n_e, target, pred_trace, pred_abs_err, is_ok, fci_trace, fci_abs_err) in enumerate(
            zip(
                R_pred,
                n_electrons,
                trace_targets,
                pred_traces,
                pred_trace_abs_errors,
                pred_trace_flags,
                fci_traces,
                fci_trace_abs_errors,
            )
        ):
            f.write(
                f"{i:4d} {R: .10f} {n_e: .10f} {target: .10e} {pred_trace: .10e} "
                f"{pred_abs_err: .10e} {int(is_ok)} {fci_trace: .10e} {fci_abs_err: .10e}\n"
            )
    print(f"Saved: {trace_diag_path}")


@plt.rc_context(PLOT_STYLE)
def plot_thresholded_fci_energy_and_error(
    R_values, E_fci_ref, E_thresholded, threshold, plots_dir=None, output_tag=""
):
    """
    Plot the FullCI PES and the threshold-pruned FullCI PES, and also save
    a separate absolute energy error plot.
    """
    R_values = np.asarray(R_values, dtype=float)
    E_fci_ref = np.asarray(E_fci_ref, dtype=float)
    E_thresholded = np.asarray(E_thresholded, dtype=float)
    abs_error = np.abs(E_fci_ref - E_thresholded)
    abs_error_plot = np.maximum(abs_error, np.finfo(float).tiny)

    if plots_dir is None:
        mol_name = get_molecule_name(TEMPLATE)
        plots_dir = os.path.join(f"{mol_name}_calculations", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plt.figure()
    plt.plot(R_values, E_fci_ref, label="E(FCI)", linewidth=3)
    plt.plot(
        R_values,
        E_thresholded,
        "--",
        label=f"E(FCI, |Γ| >= {threshold:.1e})",
        linewidth=3,
    )
    plt.xlabel("R (Å)")
    plt.ylabel("Energy (Hartree)")
    plt.legend()
    plt.tight_layout()
    energy_plot_path = os.path.join(
        plots_dir,
        f"threshold_cleanup_{_threshold_tag(threshold)}{output_tag}_energies.png",
    )
    plt.savefig(energy_plot_path, dpi=300)
    plt.savefig(os.path.splitext(energy_plot_path)[0] + ".svg", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(
        R_values,
        abs_error_plot,
        label=f"|E(FCI) - E(FCI, |Γ| >= {threshold:.1e})|",
    )
    plt.xlabel("R (Å)")
    plt.ylabel("Error (Hartree)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    error_plot_path = os.path.join(
        plots_dir,
        f"threshold_cleanup_{_threshold_tag(threshold)}{output_tag}_errors.png",
    )
    plt.savefig(error_plot_path, dpi=300)
    plt.savefig(os.path.splitext(error_plot_path)[0] + ".svg", dpi=300)
    plt.close()
    return energy_plot_path, error_plot_path


@plt.rc_context(PLOT_STYLE)
def plot_thresholded_fci_pruning_fraction(
    R_values, zeroed_fraction, threshold, plots_dir=None, output_tag=""
):
    """
    Plot the fraction of zeroed FullCI 2-RDM elements along the PES.
    """
    R_values = np.asarray(R_values, dtype=float)
    zeroed_fraction = np.asarray(zeroed_fraction, dtype=float)

    if plots_dir is None:
        mol_name = get_molecule_name(TEMPLATE)
        plots_dir = os.path.join(f"{mol_name}_calculations", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plt.figure()
    plt.plot(R_values, zeroed_fraction)
    plt.xlabel("R (Å)")
    plt.ylabel("Zeroed fraction")
    plt.tight_layout()
    plot_path = os.path.join(
        plots_dir,
        f"threshold_cleanup_{_threshold_tag(threshold)}{output_tag}_fraction.png",
    )
    plt.savefig(plot_path, dpi=300)
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
    plt.close()
    return plot_path


def _initialize_plot_worker(rc_params):
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(rc_params)


@plt.rc_context(PLOT_STYLE)
def _render_rdm_element(indices, R_values, fci_values, pred_values, equation,
                       elements_dir, diagonal=False):
    p, q, r, s = indices
    equation_short = equation
    if equation is not None and len(equation) > 80:
        equation_short = equation[:77] + "..."
    fig, ax = plt.subplots(figsize=(10, 7) if equation_short else (8, 6))
    try:
        ax.plot(R_values, fci_values, '-', label='FCI', linewidth=4)
        ax.plot(R_values, pred_values, '--', label='SyNOF', linewidth=4)
        ax.set_xlabel('R (Å)')
        ax.set_ylabel(f'$\\Gamma_{{{p}{q}{r}{s}}}$')
        if equation_short:
            ax.set_title(f'$\\Gamma_{{{p}{q}{r}{s}}}$\n{equation_short}',
                         fontsize=14, pad=15)
        else:
            label = 'Diagonal 2-RDM Element' if diagonal else '2-RDM Element'
            ax.set_title(f'{label} $\\Gamma_{{{p}{q}{r}{s}}}$')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        prefix = 'rdm_diagonal' if diagonal else 'rdm_element'
        stem = f"{prefix}_{p}_{q}_{r}_{s}"
        fig.savefig(os.path.join(elements_dir, stem + '.png'),
                    dpi=200 if diagonal else 150, bbox_inches='tight')
        if equation is not None:
            with open(os.path.join(elements_dir, stem + '_equation.txt'), 'w') as f:
                f.write(f"Γ[{p},{q},{r},{s}] = {equation}\n")
    finally:
        plt.close(fig)
    return indices


def _plot_worker_count(total):
    from joblib import cpu_count

    workers = cfg.PROCS
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("PROCS must be a positive integer for plotting.")
    return min(int(workers), cpu_count(), total)


def _render_rdm_elements(indices, total, R_values, rdm2_fci, Yhat_tensor,
                         eq_tensor, elements_dir, diagonal=False):
    """Yield completed indices, keeping at most two tasks per plotting worker."""
    workers = _plot_worker_count(total)
    print(f"  Plotting workers: {workers}")
    norb = Yhat_tensor.shape[1]

    def tasks():
        for index in indices:
            equation = None if eq_tensor is None else _format_equation_for_plot(
                str(eq_tensor[index]), norb)
            # Copy only these curves, never send the full tensors to a worker.
            values = (slice(None),) + index
            yield (index, R_values, rdm2_fci[values].copy(),
                   Yhat_tensor[values].copy(), equation, elements_dir, diagonal)

    if workers <= 1:
        for task in tasks():
            yield _render_rdm_element(*task)
        return

    from concurrent.futures import FIRST_COMPLETED, wait
    from itertools import islice
    from joblib.externals.loky import ProcessPoolExecutor

    worker_env = dict.fromkeys((
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    ), "1")
    worker_env["MPLBACKEND"] = "Agg"
    rc_params = {key: value for key, value in plt.rcParams.items()
                 if key != "backend"}
    pool = ProcessPoolExecutor(max_workers=workers, env=worker_env,
                               initializer=_initialize_plot_worker, initargs=(rc_params,))
    complete = False
    try:
        task_iter = iter(tasks())
        pending = {pool.submit(_render_rdm_element, *task)
                   for task in islice(task_iter, 2 * workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                task = next(task_iter, None)
                if task is not None:
                    pending.add(pool.submit(_render_rdm_element, *task))
        complete = True
    finally:
        pool.shutdown(wait=True, kill_workers=not complete)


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
    
    completed = _render_rdm_elements(
        np.ndindex((norb,) * 4), total_elements, R_values, rdm2_fci,
        Yhat_tensor, eq_tensor, elements_dir)
    for count, _ in enumerate(completed, 1):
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
    
    completed = _render_rdm_elements(
        ((p, p, p, p) for p in range(norb)), norb, R_values, rdm2_fci,
        Yhat_tensor, eq_tensor, elements_dir, diagonal=True)
    for p, _, _, _ in completed:
        print(f"  ✓ Plotted Γ[{p},{p},{p},{p}]")

    print(f"\n✓ All {norb} diagonal plots saved in: {elements_dir}")
    if eq_tensor is not None:
        print(f"  Full equations saved as .txt files alongside plots")


@plt.rc_context(PLOT_STYLE)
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
        plt.xlabel('R (Å)')
        plt.ylabel(f'$\\Gamma_{{{p}{q}{r}{s}}}$')
        plt.title(f'2-RDM Element $\\Gamma_{{{p}{q}{r}{s}}}$')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f"rdm_element_{p}_{q}_{r}_{s}.png"
        filepath = os.path.join(elements_dir, filename)
        plt.savefig(filepath, dpi=200)
        plt.close()
        
        print(f"  ✓ Plotted Γ[{p},{q},{r},{s}]")
    
    print(f"\n✓ All {len(element_indices)} plots saved in: {elements_dir}")

@plt.rc_context(PLOT_STYLE)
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
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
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
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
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
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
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
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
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
    plt.savefig(os.path.splitext(plot_path)[0] + ".svg", dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")
    
    # Plot 6: SDP status for predicted 2-RDM
    plot_predicted_energy_sdp(Yhat_tensor, basis=basis, tol=RDM2_SDP_TOL)

    print(f"All plots generated successfully in '{plots_dir}'!")
