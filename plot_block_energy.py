"""Reconstruct and diagnose the 2-RDM after fitting the J/K/L block laws.

The fitted blocks (transfer Gamma[p,q,p,q], direct Gamma[p,p,q,q], exchange
Gamma[p,q,q,p], p!=q) are rebuilt as mean-field + 2*Delta. Each law is evaluated
once for p < q and copied to every tensor-equivalent slot.

config.JKL_RECONSTRUCTION selects what fills the rest of the tensor:
  "pnof"   the PNOF ansatz -- analytic n_p*h_p diagonal and zero outside the
           J/K/L patterns, so the energy is a genuine functional prediction that
           borrows no reference values. Exact for two electrons; beyond that the
           neglected elements are a real approximation.
  "hybrid" reference (FCI/QP) values outside the fitted blocks, which isolates
           the block laws but reports an energy that is not a prediction.

The post-processing checks tensor symmetry, pair-normalized trace, contraction,
D/P positivity, energies and Frobenius error, and writes per-element 2-RDM and
cumulant plots for the saved raw and clean expressions.

  python -B postprocess_jkl_blocks.py
"""
import json
import os
import math
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

from synof.utils import get_calculation_directory, get_calculation_name
from synof.template import TEMPLATE
from synof import config as cfg
from synof.regression import (load_regression_data, _orbital_pairing,
                              _ls_signs,
                              _active_orbitals, hf_rdm2,
                              _mutual_information_pairing,
                              _block_equivalent_indices,
                              check_rdm2_symmetry,
                              get_jkl_block_output_directory)
from synof.analysis import (
    compute_energy_from_fci_2rdm,
    compute_energy_from_predicted_2rdm,
    compute_frobenius_diff,
)
from synof.block_diagnostics import (
    block_positivity_diagnostics,
    pnof5_limit_diagnostics,
)


def _sdp_diagnostics(Yhat, tol):
    """Return D/P-positivity flags, minimum eigenvalues and anti-Hermiticity."""
    norb = Yhat.shape[1]
    flags, mins, antiherm = [], [], []
    for i in range(Yhat.shape[0]):
        mat = Yhat[i].transpose(0, 2, 1, 3).reshape(norb * norb, norb * norb)
        max_antiherm = float(np.max(np.abs(mat - mat.conj().T)))
        me = float(np.linalg.eigvalsh(0.5 * (mat + mat.conj().T)).min())
        mins.append(me)
        antiherm.append(max_antiherm)
        flags.append(max_antiherm <= tol and me >= -tol)
    return (np.array(flags, dtype=bool), np.array(mins, dtype=float),
            np.array(antiherm, dtype=float))


def _sdp_spectrum(Yhat):
    """Per-geometry D-matrix spectrum plus the closed-form per-block margins.

    D[(p,r),(q,s)] = Gamma_pqrs must be positive semidefinite. Each J/K/L pattern
    occupies a 2x2 sector of D, so each has a closed form:
      J/K, basis {|pq>,|qp>} : [[J,K],[K,J]] -> eigenvalues J +/- K -> J >= |K|
      L,   basis {|pp>,|qq>} : [[d_p,L],[L,d_q]]    -> sqrt(d_p d_q) >= |L|
      diagonal                                       -> d_p >= 0
    These are necessary, not sufficient, so min_eig of the full D is kept too.
    """
    ns, norb = Yhat.shape[0], Yhat.shape[1]
    out = []
    for i in range(ns):
        mat = Yhat[i].transpose(0, 2, 1, 3).reshape(norb * norb, norb * norb)
        w = np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))
        jk = np.inf
        lb = np.inf
        dg = np.inf
        for p in range(norb):
            dg = min(dg, float(Yhat[i, p, p, p, p]))
            for q in range(norb):
                if p == q:
                    continue
                J = float(Yhat[i, p, p, q, q])
                K = float(Yhat[i, p, q, q, p])
                L = float(Yhat[i, p, q, p, q])
                jk = min(jk, J - abs(K))
                dp = float(Yhat[i, p, p, p, p])
                dq = float(Yhat[i, q, q, q, q])
                lb = min(lb, math.sqrt(max(dp * dq, 0.0)) - abs(L))
        out.append({
            "min_eig": float(w.min()),
            "max_eig": float(w.max()),
            "relative_min_eig": float(w.min() / w.max()) if w.max() else float("nan"),
            "n_negative_beyond_floor": int(np.count_nonzero(w < -norb * cfg.RDM2_TRUNCATION_TOL)),
            "margin_J_minus_absK": float(jk),
            "margin_sqrt_dd_minus_absL": float(lb),
            "margin_diagonal": float(dg),
            "eigenvalues_smallest_10": [float(x) for x in np.sort(w)[:10]],
        })
    return out


def _read_block_eqs(log_path, expression_variant="raw"):
    if expression_variant not in {"raw", "clean"}:
        raise ValueError("expression_variant must be 'raw' or 'clean'")
    prefix = "Delta[" if expression_variant == "raw" else "Delta_clean["
    eqs = {}
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith(prefix) or "=" not in line:
                continue
            head, rhs = line.split("=", 1)
            key = head[head.index("[") + 1:head.index("]")]
            eqs[key] = rhs.strip()
    return eqs


def _pick_eq(eqs, pattern, p, q, same_pair):
    """Select the intra/inter law for one mutual-information subspace pair."""
    regime = "intra" if same_pair[p, q] > 0.5 else "inter"
    return eqs.get(f"{pattern}|{regime}")


def _eval_block(eq_str, p, q, n_data, same_pair, sgn, n_samples):
    n_p = n_data[:, p] / 2.0
    n_q = n_data[:, q] / 2.0
    env = {
        "n_p": n_p,
        "n_q": n_q,
        "h_p": 1.0 - n_p,
        "h_q": 1.0 - n_q,
        "same_pair": np.full(n_samples, np.nan if same_pair is None else same_pair[p, q]),
        "sgn": np.full(n_samples, np.nan if sgn is None else sgn[p, q]),
    }
    syms = {nm: sp.Symbol(nm) for nm in env}
    expr = sp.sympify(eq_str, locals=syms)
    free = sorted(str(s) for s in expr.free_symbols)
    if not free:
        return np.full(n_samples, float(expr))
    f = sp.lambdify([sp.Symbol(s) for s in free], expr, "numpy")
    vals = f(*[env[s] for s in free])
    return np.broadcast_to(np.asarray(vals, dtype=float), (n_samples,))


def _equations_from_results(results, expression_variant="raw"):
    if expression_variant not in {"raw", "clean"}:
        raise ValueError("expression_variant must be 'raw' or 'clean'")
    tuple_index = 0 if expression_variant == "raw" else 1
    equations = {}
    for key, value in results.items():
        if isinstance(value, (tuple, list)):
            value = value[tuple_index]
        equations[key] = str(value)
    return equations


def _reconstruct_block_2rdm(eqs, n_data, rdm2_no_data, same_pair, sgn, active,
                            ansatz="pnof", ls_sign=None):
    """Evaluate each p < q law once and copy it to all equivalent block slots.

    ansatz="pnof" keeps the reconstruction self-contained: the PNOF 2-RDM is
    nonzero only in the J/K/L patterns, and the mean field already has exactly
    that structure, so seeding from it sets every non-J/K/L element to zero
    instead of borrowing the reference value. The p==q diagonal takes its
    analytic cumulant n_p*h_p, which is exact for two electrons. Unlearned
    p != q pairs keep the mean field, i.e. zero cumulant.

    ansatz="hybrid" seeds from the reference 2-RDM, so every element outside the
    fitted blocks stays FCI/QP-exact. That isolates the block laws for
    diagnosis, but its energy is not a functional prediction.
    """
    n_samples, norb = n_data.shape
    hf = hf_rdm2(n_data)
    if ansatz == "pnof":
        n = n_data / 2.0
        Yhat = np.array(hf, dtype=float)
        for p in range(norb):
            Yhat[:, p, p, p, p] = (
                hf[:, p, p, p, p] + 2.0 * n[:, p] * (1.0 - n[:, p])
            )
    elif ansatz == "hybrid":
        Yhat = np.array(rdm2_no_data, dtype=float)
    else:
        raise ValueError(f"unknown reconstruction ansatz '{ansatz}'")
    active_indices = (list(range(norb)) if active is None else sorted(active))
    for offset, p in enumerate(active_indices):
        for q in active_indices[offset + 1:]:
            for pattern in ("ppqq", "pqqp", "pqpq"):
                eq = _pick_eq(eqs, pattern, p, q, same_pair)
                if eq is None:
                    continue
                delta = _eval_block(
                    eq, p, q, n_data, same_pair, sgn, n_samples
                )
                if pattern == "pqpq" and ls_sign is not None \
                        and "sgn" not in eq:
                    # The pqpq law was trained on the sign-folded magnitude, so
                    # the Loewdin-Shull sign is reapplied here. Equations that
                    # still reference `sgn` come from a pre-fold run and have it
                    # baked in already -- reapplying would cancel it.
                    delta = delta * ls_sign[:, p] * ls_sign[:, q]
                for idx in _block_equivalent_indices(pattern, p, q):
                    Yhat[(slice(None),) + idx] = (
                        hf[(slice(None),) + idx] + 2.0 * delta
                    )
    return Yhat, hf


def _plot_blocks(R, Yhat, Gfci, hf, active, plots_dir, mol_name, suffix=""):
    """Per-element plots of the fitted blocks, predicted vs FCI, for both the raw
    2-RDM element Gamma and the cumulant Delta = (Gamma - Gamma_HF)/2. One PNG per
    significant J/K/L element under plots/block_2rdm/ and plots/block_delta/."""
    order = np.argsort(R)
    idx = list(active) if active is not None else list(range(Yhat.shape[1]))
    slots = {"J": lambda G, p, q: G[:, p, p, q, q],
             "K": lambda G, p, q: G[:, p, q, q, p],
             "L": lambda G, p, q: G[:, p, q, p, q]}
    for kind, is_delta in (("2rdm", False), ("delta", True)):
        d = os.path.join(plots_dir, f"block_{kind}{suffix}")
        os.makedirs(d, exist_ok=True)
        sym = "\\Gamma" if not is_delta else "\\Delta"
        for tag, sl in slots.items():
            for a, p in enumerate(idx):
                for q in idx[a + 1:]:
                    gp, gf, gh = sl(Yhat, p, q), sl(Gfci, p, q), sl(hf, p, q)
                    if is_delta:
                        gp, gf = 0.5 * (gp - gh), 0.5 * (gf - gh)
                    plt.figure()
                    plt.plot(R[order], gf[order], "-", lw=3, label="FCI")
                    plt.plot(R[order], gp[order], "--", lw=2, label="block law")
                    plt.xlabel("R (Å)")
                    plt.ylabel(fr"${sym}^{{{tag}}}_{{{p}{q}}}$")
                    plt.legend()
                    plt.title(f"{mol_name}: {tag} block ({p},{q})")
                    plt.tight_layout()
                    plt.savefig(os.path.join(d, f"{tag}_{p}_{q}.png"), dpi=200)
                    plt.close()


def _positivity_summary(diagnostics):
    """Compact JSON-safe summary of the physically meaningful block tests."""
    n = len(diagnostics["L_positive"])
    return {
        "geometries": n,
        "J_entrywise_failures": int(
            np.count_nonzero(~diagnostics["J_entrywise_positive"])
        ),
        "J_worst_element": float(diagnostics["J_min_element"].min()),
        "JK_sector_failures": int(
            np.count_nonzero(~diagnostics["JK_sector_positive"])
        ),
        "JK_worst_min_eigenvalue": float(
            diagnostics["JK_sector_min_eig"].min()
        ),
        "L_failures": int(np.count_nonzero(~diagnostics["L_positive"])),
        "L_worst_min_eigenvalue": float(diagnostics["L_min_eig"].min()),
        "all_physical_block_failures": int(
            np.count_nonzero(~diagnostics["physical_blocks_positive"])
        ),
        "standalone_J_worst_min_eigenvalue_diagnostic_only": float(
            diagnostics["standalone_J_min_eig"].min()
        ),
        "standalone_K_worst_min_eigenvalue_diagnostic_only": float(
            diagnostics["standalone_K_min_eig"].min()
        ),
    }


def _fit_losses_from_disk(output_dir):
    """Per-block fit losses, which live in the discovery log rather than in the
    equations dict handed to post-processing."""
    path = os.path.join(output_dir, "jkl_block_results.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh).get("jobs", {}) or {}
    except (ValueError, OSError):
        return {}


def _write_quantity_log(path, title, what, threshold, thr_source, R,
                        pred, fci, lower_is_ok=True):
    """One quantity per file: value, FCI comparison, threshold, verdict.

    The FCI column is the exact 2-RDM put through the identical computation, so
    it is the floor: anything at or below its magnitude is numerical rather than
    a real violation, whatever the configured threshold happens to say.
    """
    fci = np.asarray(fci, dtype=float)
    pred = np.asarray(pred, dtype=float)
    floor = float(np.max(np.abs(fci))) if fci.size else float("nan")
    with open(path, "w") as fh:
        fh.write(f"# {title}\n")
        fh.write(f"# {what}\n")
        fh.write(f"# threshold          : {threshold:.6e}   (source: {thr_source})\n")
        fh.write(f"# FCI worst magnitude: {floor:.6e}   "
                 "<- the exact 2-RDM through the same computation\n")
        fh.write("#\n")
        fh.write("# A value inside the FCI column's magnitude is numerical, not\n")
        fh.write("# physical, regardless of the threshold. Judge both.\n")
        fh.write("#\n")
        fh.write(f"# {'R':>12} {'predicted':>16} {'fci':>16} "
                 f"{'pred/fci_floor':>15} {'passes_thresh':>14}\n")
        for i in range(len(R)):
            ratio = (abs(pred[i]) / floor) if floor > 0 else float("nan")
            ok = (pred[i] >= -threshold) if lower_is_ok else (abs(pred[i]) <= threshold)
            fh.write(f"{R[i]:14.6f} {pred[i]:16.6e} {fci[i]:16.6e} "
                     f"{ratio:15.3e} {int(bool(ok)):14d}\n")
    return path


def _write_all_quantity_logs(logs_dir, R, tol, spectrum_pred, spectrum_fci,
                             block_pred, block_fci, E_pred, E_fci,
                             E_from_fci, jobs):
    """Separate .log per quantity, so each can be read and judged on its own."""
    os.makedirs(logs_dir, exist_ok=True)
    written = []
    QS = [
        ("dp_min_eigenvalue.log", "Full D/P minimum eigenvalue",
         "min eig of P[(p,r),(q,s)] = D[p,q,r,s]; must be >= -threshold",
         [g["min_eig"] for g in spectrum_pred], [g["min_eig"] for g in spectrum_fci], True),
        ("block_J_entrywise_min.log", "J block, smallest element",
         "J sits on the diagonal of P, so every entry must be >= 0",
         block_pred["J_min_element"], block_fci["J_min_element"], True),
        ("block_JK_sector_min_eig.log", "J/K coupled 2x2 sector, min eigenvalue",
         "sector [[J_pq,K_pq],[K_qp,J_qp]] has eigenvalues J +/- K, so J >= |K|",
         block_pred["JK_sector_min_eig"], block_fci["JK_sector_min_eig"], True),
        ("block_L_min_eig.log", "L block, minimum eigenvalue",
         "L is a principal submatrix of P and must be positive semidefinite",
         block_pred["L_min_eig"], block_fci["L_min_eig"], True),
    ]
    for fname, title, what, pv, fv, low in QS:
        written.append(_write_quantity_log(
            os.path.join(logs_dir, fname), title, what, tol,
            "cfg.RDM2_SDP_TOL", R, pv, fv, low))

    # Energy is not a positivity test; the "threshold" is chemical accuracy, and
    # the reference column is the floor of this contraction: the EXACT FCI 2-RDM
    # put through the same integrals still misses E_FCI by a small amount
    # (truncation + integral rebuild), so no reconstruction can beat it.
    written.append(_write_quantity_log(
        os.path.join(logs_dir, "energy_error.log"),
        "Energy from the reconstructed 2-RDM",
        "E(predicted) - E(FCI) in Hartree; fci column is E(from FCI 2-RDM) - E(FCI)",
        1.6e-3, "chemical accuracy, 1 kcal/mol",
        R, np.asarray(E_pred) - np.asarray(E_fci),
        np.asarray(E_from_fci) - np.asarray(E_fci), lower_is_ok=False))

    # per-block fit residual: one row per block, not per geometry
    path = os.path.join(logs_dir, "block_fit_residual.log")
    with open(path, "w") as fh:
        fh.write("# Per-block L1 residual of the fitted law against the target\n")
        fh.write("# raw = as PySR returned it, clean = after constant snapping\n")
        fh.write("#\n")
        fh.write(f"# {'block':>12} {'raw_L1':>14} {'clean_L1':>14} "
                 f"{'target_mean_abs':>16} {'rows':>7}\n")
        for k in sorted(jobs):
            d = jobs[k] or {}
            def g(x):
                v = d.get(x)
                return float("nan") if v is None else float(v)
            fh.write(f"{k:>14} {g('raw_l1_loss'):14.6e} {g('clean_l1_loss'):14.6e} "
                     f"{g('target_mean_abs'):16.6e} {int(d.get('training_rows', 0)):7d}\n")
    written.append(path)
    return written


def _write_block_positivity_outputs(R, pred, fci, plots_dir, tag, tol):
    """Write per-geometry block spectra and a compact comparison plot."""
    path = os.path.join(plots_dir, f"block_positivity{tag}.log")
    order = np.argsort(R)
    with open(path, "w") as fh:
        fh.write(
            "# J and K standalone eigenvalues are diagnostic only. "
            "Physical tests: J entrywise, coupled JK sectors, completed L.\n"
        )
        fh.write(
            "# R pred_J_min pred_JK_min_eig pred_L_min_eig "
            "pred_J_standalone_min_eig pred_K_standalone_min_eig "
            "pred_blocks_positive fci_J_min fci_JK_min_eig "
            "fci_L_min_eig fci_blocks_positive\n"
        )
        for k in order:
            fh.write(
                f"{R[k]: .10f} {pred['J_min_element'][k]: .10e} "
                f"{pred['JK_sector_min_eig'][k]: .10e} "
                f"{pred['L_min_eig'][k]: .10e} "
                f"{pred['standalone_J_min_eig'][k]: .10e} "
                f"{pred['standalone_K_min_eig'][k]: .10e} "
                f"{int(pred['physical_blocks_positive'][k])} "
                f"{fci['J_min_element'][k]: .10e} "
                f"{fci['JK_sector_min_eig'][k]: .10e} "
                f"{fci['L_min_eig'][k]: .10e} "
                f"{int(fci['physical_blocks_positive'][k])}\n"
            )

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    for ax, key, label in (
        (axes[0], "L_min_eig", r"$\lambda_{\min}(L)$"),
        (axes[1], "JK_sector_min_eig", r"$\min_{p<q}\lambda_{\min}(B^{JK}_{pq})$"),
    ):
        ax.axhline(0.0, color="k", lw=0.8)
        ax.axhline(-tol, color="0.5", lw=0.8, ls=":", label="-tolerance")
        ax.plot(R[order], fci[key][order], lw=2, label="FCI")
        ax.plot(R[order], pred[key][order], "--", lw=2, label="block law")
        ax.set_ylabel(label)
        ax.legend()
    axes[-1].set_xlabel("R (Angstrom)")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"block_positivity{tag}.png"), dpi=250)
    plt.close(fig)
    return path


def _write_pnof5_limit_outputs(R, pred, fci, plots_dir, tag):
    """Write asymptotic independent-pair residuals for rectangular H4 scans."""
    keys = (
        "intra_J_max_abs", "intra_K_max_abs", "intra_L_max_abs",
        "inter_J_max_abs", "inter_K_max_abs", "inter_L_max_abs",
        "pair_sum_max_abs",
    )
    order = np.argsort(R)
    path = os.path.join(plots_dir, f"block_pnof5_limit{tag}.log")
    with open(path, "w") as fh:
        fh.write("# R " + " ".join(f"pred_{key} fci_{key}" for key in keys) + "\n")
        for k in order:
            fields = [f"{R[k]: .10f}"]
            for key in keys:
                fields.extend((f"{pred[key][k]: .10e}", f"{fci[key][k]: .10e}"))
            fh.write(" ".join(fields) + "\n")

    floor = np.finfo(float).tiny
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 7))
    for ax, regime in zip(axes, ("intra", "inter")):
        for block in ("J", "K", "L"):
            key = f"{regime}_{block}_max_abs"
            ax.plot(R[order], np.maximum(pred[key][order], floor),
                    label=f"pred {block}")
            ax.plot(R[order], np.maximum(fci[key][order], floor), ":",
                    label=f"FCI {block}")
        ax.set_yscale("log")
        ax.set_ylabel(f"max |{regime} residual|")
        ax.legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("R (Angstrom)")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"block_pnof5_limit{tag}.png"), dpi=250)
    plt.close(fig)
    return path


def run_jkl_block_postprocessing(
        results=None, *, molecule=None, same_pair=None, sgn=None,
        output_tag="", basis=None, tolerance=None,
        expression_variant="raw", ansatz=None, eqs_override=None,
        output_dir=None):
    """Reconstruct fitted blocks for an explicit dataset and generate plots.

    ansatz="pnof" (default, from cfg.JKL_RECONSTRUCTION) makes the reconstructed
    2-RDM a genuine functional prediction: mean field plus learned cumulant, with
    every non-J/K/L element zero. ansatz="hybrid" keeps the reference values
    outside the fitted blocks, which isolates the block laws but reports an
    energy that is not a prediction."""
    if ansatz is None:
        ansatz = str(getattr(cfg, "JKL_RECONSTRUCTION", "pnof"))
    if ansatz not in {"pnof", "hybrid"}:
        raise ValueError("ansatz must be 'pnof' or 'hybrid'")
    geometry_mode = cfg.MOLECULE if molecule is None else str(molecule)
    basis = cfg.BASIS if basis is None else str(basis)
    tol = cfg.RDM2_SDP_TOL if tolerance is None else float(tolerance)
    if eqs_override is None and expression_variant not in {"raw", "clean"}:
        raise ValueError("expression_variant must be 'raw' or 'clean'")
    if (output_tag and not output_tag.startswith("_")) or any(
            token in output_tag for token in ("/", "\\", "..")):
        raise ValueError(
            "output_tag must be empty or a simple underscore-prefixed suffix"
        )

    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=geometry_mode, basis=basis
    )
    if (same_pair is None) != (sgn is None):
        raise ValueError("same_pair and sgn must be supplied together")
    if same_pair is None:
        occ_mean = n_data.mean(0)
        pairs = _mutual_information_pairing(
            n_data, molecule=geometry_mode, basis=basis
        )
        print(f"auto-derived orbital subspaces (mutual information): {pairs}")
        same_pair, sgn = _orbital_pairing(occ_mean, pairs)
    else:
        same_pair = np.asarray(same_pair, dtype=float)
        sgn = np.asarray(sgn, dtype=float)
        expected = (norb, norb)
        if same_pair.shape != expected or sgn.shape != expected:
            raise ValueError(
                f"same_pair and sgn must both have shape {expected}"
            )
        if not np.all(np.isfinite(same_pair)) or not np.all(np.isfinite(sgn)):
            raise ValueError("same_pair and sgn must be finite")
        if not np.allclose(same_pair, same_pair.T):
            raise ValueError("same_pair must be symmetric")
        if not np.allclose(sgn, sgn.T):
            raise ValueError("sgn must be symmetric")
        print("using saved training-derived same_pair and sgn descriptors")
    active = _active_orbitals(same_pair)
    inactive = sorted(set(range(norb)) - set(active))
    if inactive:
        print(
            "WARNING: orbitals without an MI-subspace partner remain FCI-exact "
            f"in the hybrid reconstruction: {inactive}"
        )

    mol_name = get_calculation_name(TEMPLATE, molecule=geometry_mode)
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=geometry_mode, basis=basis
    )
    # output_dir redirects reads AND writes; pair it with the same override on
    # run_jkl_block_discovery so a test run never touches the real results.
    output_dir = output_dir or get_jkl_block_output_directory(
        molecule=geometry_mode, basis=basis
    )
    output_dir = os.fspath(output_dir)
    log_path = os.path.join(output_dir, "jkl_block_equations.log")
    legacy_log_path = os.path.join(calculation_dir, "block_equations_ent.log")
    if results is None and not os.path.isfile(log_path) and os.path.isfile(legacy_log_path):
        print(f"Using legacy block-equation log: {legacy_log_path}")
        log_path = legacy_log_path
    # eqs_override lets a caller supply equations re-selected from the saved
    # Pareto fronts under a different criterion. expression_variant is then only
    # a folder label, so the output lands beside the raw/clean runs instead of
    # overwriting them.
    eqs = (dict(eqs_override) if eqs_override is not None
           else (_read_block_eqs(log_path, expression_variant) if results is None
                 else _equations_from_results(results, expression_variant)))
    if not eqs:
        raise ValueError("No fitted block equations are available for reconstruction.")
    active_indices = (list(range(norb)) if active is None else sorted(active))
    regimes = {
        "intra" if same_pair[p, q] > 0.5 else "inter"
        for offset, p in enumerate(active_indices)
        for q in active_indices[offset + 1:]
    }
    required_keys = {
        f"{pattern}|{regime}"
        for pattern in ("ppqq", "pqqp", "pqpq")
        for regime in regimes
    }
    missing_keys = sorted(required_keys - set(eqs))
    # Whether inter laws exist is decided by the run, not by a flag: with
    # JKL_JOINT_INTER = "auto" the gate chooses, and JKL_ZERO_INTER forces the
    # 3-block fit. The output folder records the outcome, so read it there.
    _no_inter_jobs = (
        (bool(getattr(cfg, "JKL_JOINT_LOSS", False))
         and not os.path.basename(output_dir).endswith("_inter"))
        or str(getattr(cfg, "JKL_TARGET", "element")).lower() == "blockinvariant"
    )
    if missing_keys and _no_inter_jobs:
        # Neither the joint loss nor the block-invariant target fits inter laws.
        # The block sum already IS the intra law (the inter pairs contribute
        # zero to it), and the joint template fits only the three intra blocks.
        # A missing inter equation therefore means "zero cumulant", which
        # _pick_eq delivers by leaving those pairs at the mean field -- exactly
        # PNOF5's inter = 0. Only a missing INTRA law is a real failure.
        dropped = [k for k in missing_keys if k.endswith("|inter")]
        missing_keys = [k for k in missing_keys if not k.endswith("|inter")]
        if dropped:
            reason = ("joint loss" if getattr(cfg, "JKL_JOINT_LOSS", False)
                      else "block-invariant target")
            print(f"inter-subspace laws absent ({len(dropped)}, {reason}): "
                  "those pairs keep the mean field, i.e. zero cumulant")
    if missing_keys:
        raise ValueError(
            "Missing fitted block equations: " + ", ".join(missing_keys)
        )

    print(f"reconstruction ansatz: {ansatz}")
    ls_sign = _ls_signs(n_data, rdm2_no_data, same_pair)
    Yhat, hf = _reconstruct_block_2rdm(
        eqs, n_data, rdm2_no_data, same_pair, sgn, active, ansatz=ansatz,
        ls_sign=ls_sign
    )

    R, E_fci_ref, E_from_fci_rdm = compute_energy_from_fci_2rdm(
        basis=basis, molecule=geometry_mode
    )
    R_pred, E_pred = compute_energy_from_predicted_2rdm(
        Yhat, basis=basis, molecule=geometry_mode
    )
    assert np.allclose(R, R_pred), "Inconsistent R grids."
    R_frob, frob = compute_frobenius_diff(
        Yhat, molecule=geometry_mode, basis=basis
    )
    assert np.allclose(R, R_frob), "Inconsistent Frobenius R grid."

    resid = np.abs(E_pred - E_fci_ref)
    sanity_resid = np.abs(E_from_fci_rdm - E_fci_ref)
    block_vs_fci_rdm_resid = np.abs(E_pred - E_from_fci_rdm)
    for pattern, eq in eqs.items():
        print(f"Delta[{pattern}] = {eq}")
    print(f"max|E_pred - E_FCI|  = {resid.max():.3e} Ha")
    print(f"mean|E_pred - E_FCI| = {resid.mean():.3e} Ha")
    print(f"max|E(FCI RDMs) - E_FCI| = {sanity_resid.max():.3e} Ha")
    print(
        "max|E_pred - E(FCI RDMs)| = "
        f"{block_vs_fci_rdm_resid.max():.3e} Ha"
    )

    electron_counts = n_data.sum(axis=1)
    trace_target = 0.5 * electron_counts * (electron_counts - 1.0)
    tr_pred = 0.5 * np.einsum("giijj->g", Yhat)
    tr_fci = 0.5 * np.einsum("giijj->g", rdm2_no_data)
    trace_error = np.abs(tr_pred - trace_target)
    trace_fci_error = np.abs(tr_fci - trace_target)
    trace_ok = trace_error <= tol
    print(f"pair-normalized trace target N(N-1)/2={trace_target.mean():.6f}; "
          f"max|pred-target|={trace_error.max():.3e}, "
          f"failures={np.count_nonzero(~trace_ok)}/{len(trace_ok)}")

    Dhat = 0.5 * Yhat
    Dfci = 0.5 * rdm2_no_data
    contraction_pred = np.einsum("gpqrr->gpq", Dhat)
    contraction_fci = np.einsum("gpqrr->gpq", Dfci)
    n_per_spin = 0.5 * n_data
    contraction_target = (
        (electron_counts[:, None, None] - 1.0)
        * n_per_spin[:, :, None]
        * np.eye(norb)[None, :, :]
    )
    contraction_error = np.max(
        np.abs(contraction_pred - contraction_target), axis=(1, 2)
    )
    contraction_fci_error = np.max(
        np.abs(contraction_fci - contraction_target), axis=(1, 2)
    )
    contraction_ok = contraction_error <= tol
    print(f"pair-normalized contraction max error={contraction_error.max():.3e}; "
          f"failures={np.count_nonzero(~contraction_ok)}/{len(contraction_ok)}")

    symmetry_ok, symmetry_stats = check_rdm2_symmetry(Yhat)
    print("2-RDM symmetry: "
          f"{'PASSED' if symmetry_ok else 'FAILED'} "
          f"(pair_swap={symmetry_stats['pair_swap']:.3e}, "
          f"pair_exchange={symmetry_stats['pair_exchange']:.3e})")

    plots_dir = os.path.join(output_dir, "plots", expression_variant)
    os.makedirs(plots_dir, exist_ok=True)
    tensors_dir = os.path.join(output_dir, "tensors")
    os.makedirs(tensors_dir, exist_ok=True)
    tag = output_tag
    order = np.argsort(R)
    gamma_path = os.path.join(
        tensors_dir,
        f"Gamma_{ansatz}_with_learned_jkl_{expression_variant}{tag}.npy",
    )
    d_path = os.path.join(
        tensors_dir,
        f"D_{ansatz}_with_learned_jkl_{expression_variant}{tag}.npy",
    )
    np.save(gamma_path, Yhat)
    np.save(d_path, Dhat)
    print(f"Wrote {gamma_path}")
    print(f"Wrote {d_path}")

    spectrum_pred = _sdp_spectrum(Yhat)
    sdp_flags, min_eigs, max_antiherm = _sdp_diagnostics(
        Dhat, tol
    )
    fci_sdp_flags, fci_min_eigs, fci_max_antiherm = _sdp_diagnostics(
        Dfci, tol
    )
    n_bad = int((~sdp_flags).sum())
    print(f"D/P positivity (tol={tol:.0e}): worst min-eig "
          f"{min_eigs.min():.3e}, non-PSD geometries {n_bad}/{len(Yhat)}")

    block_pred = block_positivity_diagnostics(Dhat, tol)
    block_fci = block_positivity_diagnostics(Dfci, tol)
    block_pred_strict = block_positivity_diagnostics(Dhat, 1e-8)
    block_fci_strict = block_positivity_diagnostics(Dfci, 1e-8)
    pred_block_summary = _positivity_summary(block_pred)
    print(
        "physical J/K/L subblocks "
        f"(tol={tol:.0e}): "
        f"J entry failures={pred_block_summary['J_entrywise_failures']}, "
        f"JK-sector failures={pred_block_summary['JK_sector_failures']}, "
        f"L failures={pred_block_summary['L_failures']}"
    )
    positivity_path = _write_block_positivity_outputs(
        R, block_pred, block_fci, plots_dir, tag, tol
    )
    print(f"Wrote {positivity_path}")

    # One quantity per file. The multi-column positivity log above is hard to
    # read; these carry the same numbers split out, each with its own FCI
    # reference and threshold so the threshold itself can be judged.
    spectrum_fci = _sdp_spectrum(rdm2_no_data)
    for path in _write_all_quantity_logs(
            os.path.join(plots_dir, "logs"), R, tol,
            spectrum_pred, spectrum_fci, block_pred, block_fci,
            E_pred, E_fci_ref, E_from_fci_rdm,
            _fit_losses_from_disk(output_dir)):
        print(f"Wrote {path}")

    pnof5_pred = pnof5_fci = None
    if mol_name in {"H4_square_to_2H2", "H4_2H2"}:
        pnof5_pred = pnof5_limit_diagnostics(Dhat, n_data, same_pair, ls_sign)
        pnof5_fci = pnof5_limit_diagnostics(Dfci, n_data, same_pair, ls_sign)
        pnof5_path = _write_pnof5_limit_outputs(
            R, pnof5_pred, pnof5_fci, plots_dir, tag
        )
        print(f"Wrote {pnof5_path}")

    summary = {
        "schema_version": 1,
        "dataset": mol_name,
        "geometry_mode": geometry_mode,
        "basis": basis,
        "expression_variant": expression_variant,
        "geometries": int(len(R)),
        "tolerance": float(tol),
        "output_tag": tag,
        "reconstruction_policy": {
            "scope": "off-diagonal active-orbital J/K/L slots only",
            "fitted_pair_order": "p < q; copied to tensor-equivalent slots",
            "ansatz": ansatz,
            "remaining_slots": (
                "retained from the FCI 2-RDM" if ansatz == "hybrid"
                else "zero (mean field); the diagonal takes its analytic cumulant"
            ),
        },
        "energy": {
            "mean_abs_energy_error_hartree": float(resid.mean()),
            "max_abs_energy_error_hartree": float(resid.max()),
            "mean_abs_energy_error_millihartree": float(1e3 * resid.mean()),
            "max_abs_energy_error_millihartree": float(1e3 * resid.max()),
            "fci_rdm_sanity_max_abs_error_hartree": float(sanity_resid.max()),
            "predicted_vs_fci_rdm_mean_abs_error_hartree": float(
                block_vs_fci_rdm_resid.mean()
            ),
            "predicted_vs_fci_rdm_max_abs_error_hartree": float(
                block_vs_fci_rdm_resid.max()
            ),
        },
        "trace": {
            "max_abs_error": float(trace_error.max()),
            "failures": int(np.count_nonzero(~trace_ok)),
        },
        "contraction": {
            "max_abs_error": float(contraction_error.max()),
            "failures": int(np.count_nonzero(~contraction_ok)),
        },
        "full_P_positivity": {
            "predicted_worst_min_eigenvalue": float(min_eigs.min()),
            "predicted_failures": int(np.count_nonzero(~sdp_flags)),
            "fci_worst_min_eigenvalue": float(fci_min_eigs.min()),
            "fci_failures": int(np.count_nonzero(~fci_sdp_flags)),
            "predicted_worst_antihermiticity": float(max_antiherm.max()),
            "fci_worst_antihermiticity": float(fci_max_antiherm.max()),
        },
        "physical_block_positivity": {
            "configured_tolerance": {
                "predicted": pred_block_summary,
                "fci": _positivity_summary(block_fci),
            },
            "strict_tolerance_1e-8": {
                "predicted": _positivity_summary(block_pred_strict),
                "fci": _positivity_summary(block_fci_strict),
            },
        },
    }
    if pnof5_pred is not None:
        endpoint = int(np.argmax(R))
        keys = sorted(pnof5_pred)
        endpoint_occ = 0.5 * n_data[endpoint]
        offdiag = ~np.eye(norb, dtype=bool)
        occupation_gaps = np.abs(
            endpoint_occ[:, None] - endpoint_occ[None, :]
        )[offdiag]
        min_occupation_gap = float(occupation_gaps.min())
        gauge_ambiguous = min_occupation_gap < 1e-6
        summary["pnof5_limit_at_largest_R"] = {
            "R_angstrom": float(R[endpoint]),
            "predicted": {key: float(pnof5_pred[key][endpoint]) for key in keys},
            "fci": {key: float(pnof5_fci[key][endpoint]) for key in keys},
            "natural_orbital_gauge": {
                "occupations_per_spin": endpoint_occ.tolist(),
                "minimum_pairwise_occupation_gap": min_occupation_gap,
                "degenerate_at_1e-6": gauge_ambiguous,
                "warning": (
                    "Degenerate occupations permit rotations within the natural-"
                    "orbital subspace; elementwise PNOF5 residuals may be gauge "
                    "dependent."
                    if gauge_ambiguous else None
                ),
            },
        }
        if gauge_ambiguous:
            print(
                "WARNING: asymptotic natural occupations are degenerate; "
                "PNOF5 element residuals may depend on the NO gauge."
            )
    summary_path = os.path.join(
        output_dir, f"jkl_block_summary_{expression_variant}{tag}.json"
    )
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    print(f"Wrote {summary_path}")

    # Full D-condition spectrum, per geometry, in its own file. The pass/fail
    # flag alone hides the margin; this lets the check be audited rather than
    # trusted. derived_floor is the truncation-induced bound norb*RDM2_TRUNCATION_TOL
    # below which a negative eigenvalue is numerical rather than physical.
    derived_floor = float(norb * cfg.RDM2_TRUNCATION_TOL)
    spectrum_path = os.path.join(
        output_dir, f"sdp_spectrum_{expression_variant}{tag}.json"
    )
    with open(spectrum_path, "w") as fh:
        json.dump({
            "dataset": get_calculation_name(TEMPLATE, molecule=geometry_mode),
            "basis": basis,
            "norb": int(norb),
            "expression_variant": expression_variant,
            "ansatz": ansatz,
            "tolerance_used": float(tol),
            "rdm2_truncation_tol": float(cfg.RDM2_TRUNCATION_TOL),
            "derived_floor_norb_times_truncation": derived_floor,
            "condition_definitions": {
                "D": "D[(p,r),(q,s)] = Gamma_pqrs must be PSD",
                "margin_J_minus_absK": "2x2 sector {|pq>,|qp>}: eigenvalues J +/- K, needs J >= |K|",
                "margin_sqrt_dd_minus_absL": "2x2 sector {|pp>,|qq>}: needs sqrt(G_pppp G_qqqq) >= |L|",
                "margin_diagonal": "Gamma_pppp >= 0",
            },
            "R": [float(x) for x in R],
            "predicted": spectrum_pred,
            "fci": spectrum_fci,
        }, fh, indent=2)
    print(f"Wrote {spectrum_path}")

    R = np.asarray(R)
    plt.figure()
    plt.scatter(R[sdp_flags], E_pred[sdp_flags], c="green", s=25,
                label="D/P positive")
    plt.scatter(R[~sdp_flags], E_pred[~sdp_flags], c="red", s=25,
                label="fails D/P positivity")
    plt.xlabel("R (Å)"); plt.ylabel("Energy (Hartree)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"block_energy_sdp{tag}.png"), dpi=200)
    plt.close()

    diag_path = os.path.join(plots_dir, f"block_diagnostics{tag}.log")
    with open(diag_path, "w") as fh:
        fh.write(f"# ansatz={ansatz}\n")
        fh.write(f"# inactive_orbitals={inactive}\n")
        fh.write(
            f"# symmetry_ok={int(symmetry_ok)} "
            f"pair_swap={symmetry_stats['pair_swap']:.10e} "
            f"pair_exchange={symmetry_stats['pair_exchange']:.10e}\n"
        )
        fh.write(
            "# R N trace_target_D trace_pred_D trace_fci_D trace_abs_error "
            "trace_fci_abs_error trace_ok contraction_max_error "
            "contraction_fci_max_error "
            "contraction_ok min_eig_D max_antiherm_D dp_positive energy_abs_error "
            "fci_rdm_energy_abs_error pred_vs_fci_rdm_energy_abs_error "
            "frobenius_Gamma\n"
        )
        for k in order:
            fh.write(
                f"{R[k]: .10f} {electron_counts[k]: .10f} "
                f"{trace_target[k]: .10e} {tr_pred[k]: .10e} "
                f"{tr_fci[k]: .10e} {trace_error[k]: .10e} "
                f"{trace_fci_error[k]: .10e} {int(trace_ok[k])} "
                f"{contraction_error[k]: .10e} "
                f"{contraction_fci_error[k]: .10e} "
                f"{int(contraction_ok[k])} {min_eigs[k]: .10e} "
                f"{max_antiherm[k]: .10e} {int(sdp_flags[k])} "
                f"{resid[k]: .10e} {sanity_resid[k]: .10e} "
                f"{block_vs_fci_rdm_resid[k]: .10e} {frob[k]: .10e}\n"
            )
    print(f"Wrote {diag_path}")

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 6),
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(R[order], E_fci_ref[order], label="FCI", linewidth=3)
    ax1.plot(R[order], E_pred[order], "--", label="block law", linewidth=3)
    ax1.set_ylabel("Energy (Hartree)")
    ax1.legend()
    ax2.axhline(0.0, color="k", linewidth=0.6)
    ax2.plot(R[order], 1e3 * (E_pred - E_fci_ref)[order], color="C3")
    ax2.set_ylabel(r"$E_{pred}-E_{FCI}$ (mHa)")
    ax2.set_xlabel("R (Å)")
    fig.tight_layout()
    out = os.path.join(plots_dir, f"block_energy{tag}.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")

    plt.figure()
    plt.plot(R[order], frob[order])
    plt.xlabel("R (Å)")
    plt.ylabel(r"$\|\Gamma_{\mathrm{FCI}}-\Gamma_{\mathrm{blocks}}\|_F$")
    plt.tight_layout()
    frob_path = os.path.join(plots_dir, f"block_frobenius{tag}.png")
    plt.savefig(frob_path, dpi=300)
    plt.close()
    print(f"Wrote {frob_path}")

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    floor = np.finfo(float).tiny
    ax1.plot(R[order], np.maximum(trace_error[order], floor), label="trace")
    ax1.set_yscale("log")
    ax1.set_ylabel("trace error")
    ax1.legend()
    ax2.plot(R[order], np.maximum(contraction_error[order], floor),
             label="contraction", color="C3")
    ax2.set_yscale("log")
    ax2.set_ylabel("max contraction error")
    ax2.set_xlabel("R (Å)")
    ax2.legend()
    fig.tight_layout()
    constraints_path = os.path.join(
        plots_dir, f"block_constraints{tag}.png"
    )
    fig.savefig(constraints_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {constraints_path}")

    _plot_blocks(R, Yhat, rdm2_no_data, hf, active, plots_dir, mol_name, suffix=tag)
    print(f"Wrote element plots under {plots_dir}/block_2rdm{tag} and block_delta{tag}")
    return Yhat


def run_block_postprocessing(*args, **kwargs):
    return run_jkl_block_postprocessing(*args, **kwargs)


def main():
    run_jkl_block_postprocessing(expression_variant="raw")
    run_jkl_block_postprocessing(expression_variant="clean")


if __name__ == "__main__":
    main()
