"""Joint symbolic discovery of off-diagonal J/K/L cumulant blocks."""

from datetime import datetime, timezone
import json
import os
import time

import numpy as np

from synof import config as cfg
from synof.full_index_cumulant_discovery import (
    _best_model_record,
    _capture_search_sigterm,
    _effective_pysr_settings,
    _model_run_directory,
    _save_pareto_front,
    infer_constant_electron_count,
)
from synof.index_discovery import (
    KRONECKER_FEATURE_NAMES,
    _kronecker_features,
    evaluate_index_expression,
)
from synof.regression import (
    _block_equivalent_indices,
    _fit_symbolic_regression,
    _recover_best_equation,
    _snap_equation,
    hf_rdm2,
    load_regression_data,
)
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory, get_calculation_name


FEATURE_NAMES = (
    "n_p", "n_q", "h_p", "h_q", "sgn",
    *KRONECKER_FEATURE_NAMES,
)
BLOCKS = (
    ("J", "ppqq", lambda p, q: (p, p, q, q)),
    ("K", "pqqp", lambda p, q: (p, q, q, p)),
    ("L", "pqpq", lambda p, q: (p, q, p, q)),
)
H2_REFERENCE = (
    "(d_ij*d_kl*(1-d_ik))*(-2*n_p*n_q)"
    "+(d_il*d_jk*(1-d_ij))*(n_p*n_q)"
    "+(d_ik*d_jl*(1-d_ij))*(sgn*sqrt(n_p*n_q))"
)
H2_REFERENCE_TOLERANCE = 1e-9
def _output_subdirectory():
    value = str(getattr(
        cfg, "JKL_DELTA_OUTPUT_SUBDIR", "jkl_delta_blocks"
    )).strip()
    if (
        not value
        or value in {".", ".."}
        or os.path.isabs(value)
        or os.path.basename(value) != value
    ):
        raise ValueError(
            "JKL_DELTA_OUTPUT_SUBDIR must be one non-empty directory name"
        )
    return value


def _block_rows(norb):
    rows = []
    for p in range(int(norb)):
        for q in range(p + 1, int(norb)):
            for first, second in ((p, q), (q, p)):
                for selector, pattern, representative in BLOCKS:
                    rows.append({
                        "selector": selector,
                        "pattern": pattern,
                        "p": first,
                        "q": second,
                        "representative": representative(first, second),
                        "equivalent_slots": _block_equivalent_indices(
                            pattern, p, q
                        ),
                    })
    return rows


def build_jkl_delta_dataset(n_data, rdm2_no_data, role_threshold=1.0):
    n_data = np.asarray(n_data, dtype=float)
    rdm2_no_data = np.asarray(rdm2_no_data, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries,norb)")
    n_geometry, norb = n_data.shape
    if norb < 2:
        raise ValueError("J/K/L discovery requires at least two orbitals")
    if not np.isfinite(role_threshold):
        raise ValueError("role_threshold must be finite")
    expected = (n_geometry, norb, norb, norb, norb)
    if rdm2_no_data.shape != expected:
        raise ValueError(
            f"rdm2_no_data has shape {rdm2_no_data.shape}; expected {expected}"
        )
    if not np.all(np.isfinite(n_data)) or not np.all(np.isfinite(rdm2_no_data)):
        raise ValueError("occupations and 2-RDM targets must be finite")
    infer_constant_electron_count(n_data)

    n_unclipped = 0.5 * n_data
    occupation_tolerance = 1e-10
    if (
        np.min(n_unclipped) < -occupation_tolerance
        or np.max(n_unclipped) > 1.0 + occupation_tolerance
    ):
        raise ValueError("per-spin occupations must lie in [0,1]")
    n = np.clip(n_unclipped, 0.0, 1.0)
    mean_occupations = n_data.mean(axis=0)
    roles = np.where(mean_occupations >= float(role_threshold), 1.0, -1.0)
    sgn = np.multiply.outer(roles, roles)
    delta = 0.5 * (rdm2_no_data - hf_rdm2(n_data))
    rows = _block_rows(norb)
    index_table = np.asarray(
        [row["representative"] for row in rows], dtype=int
    )
    delta_features = _kronecker_features(index_table)

    X = np.empty((n_geometry * len(rows), len(FEATURE_NAMES)), dtype=float)
    y = np.empty(n_geometry * len(rows), dtype=float)
    geometry_index = np.empty(len(y), dtype=int)
    pair = np.empty((len(y), 2), dtype=int)
    selector = np.empty(len(y), dtype="<U1")
    tensor_index = np.empty((len(y), 4), dtype=int)
    max_symmetry_error = 0.0

    cursor = 0
    for geometry in range(n_geometry):
        for row_index, row in enumerate(rows):
            p, q = row["p"], row["q"]
            slots = row["equivalent_slots"]
            values = np.asarray([
                delta[(geometry,) + tuple(slot)] for slot in slots
            ])
            symmetry_error = float(np.max(np.abs(values - values[0])))
            max_symmetry_error = max(max_symmetry_error, symmetry_error)
            if symmetry_error > float(cfg.RDM2_SYM_TOL):
                raise ValueError(
                    f"Delta[{row['pattern']}] symmetry mismatch for "
                    f"geometry {geometry}, pair ({p},{q}): "
                    f"{symmetry_error:.3e}"
                )
            X[cursor] = (
                n[geometry, p], n[geometry, q],
                1.0 - n[geometry, p], 1.0 - n[geometry, q],
                sgn[p, q], *delta_features[row_index],
            )
            y[cursor] = float(np.mean(values))
            geometry_index[cursor] = geometry
            pair[cursor] = (p, q)
            selector[cursor] = row["selector"]
            tensor_index[cursor] = row["representative"]
            cursor += 1

    expected_delta_signatures = {
        "J": (1, 0, 0, 0, 0, 1),
        "K": (0, 0, 1, 1, 0, 0),
        "L": (0, 1, 0, 0, 1, 0),
    }
    observed_delta_signatures = {}
    for label in ("J", "K", "L"):
        signature_rows = np.unique(
            X[selector == label, -len(KRONECKER_FEATURE_NAMES):], axis=0
        )
        if len(signature_rows) != 1:
            raise AssertionError(f"{label} has more than one delta signature")
        signature = tuple(map(int, signature_rows[0]))
        if signature != expected_delta_signatures[label]:
            raise AssertionError(
                f"{label} delta signature {signature} differs from "
                f"{expected_delta_signatures[label]}"
            )
        observed_delta_signatures[label] = list(signature)

    metadata = {
        "geometry_index": geometry_index,
        "pair": pair,
        "selector": selector,
        "tensor_index": tensor_index,
        "index_table": index_table,
        "orbital_roles": roles,
        "mean_occupations_spin_summed": mean_occupations,
        "delta_signatures": observed_delta_signatures,
        "equivalent_slot_max_abs_error": max_symmetry_error,
        "rows_per_geometry": len(rows),
        "orientation_policy": "both (p,q) and (q,p) for every p<q pair",
    }
    return X, y, list(FEATURE_NAMES), metadata


def _metrics(prediction, target):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    if prediction.shape != target.shape or not len(target):
        raise ValueError("prediction and target must be non-empty equal vectors")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(target)):
        raise ValueError("prediction and target must be finite")
    error = prediction - target
    rmse = float(np.sqrt(np.mean(error * error)))
    target_rms = float(np.sqrt(np.mean(target * target)))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": rmse,
        "normalized_rmse": rmse / max(target_rms, 1e-15),
        "max_abs_error": float(np.max(np.abs(error))),
        "target_rms": target_rms,
    }


def _group_metrics(prediction, target, labels):
    labels = np.asarray(labels).astype(str)
    return {
        label: _metrics(prediction[labels == label], target[labels == label])
        for label in sorted(set(labels))
    }


def _result_metrics(prediction, target, metadata):
    pair_labels = np.asarray([
        f"p{p}_q{q}" for p, q in metadata["pair"]
    ])
    block_pair_labels = np.asarray([
        f"{block}_p{p}_q{q}"
        for block, (p, q) in zip(metadata["selector"], metadata["pair"])
    ])
    geometry_labels = metadata["geometry_index"].astype(str)
    return {
        "full": _metrics(prediction, target),
        "by_block": _group_metrics(
            prediction, target, metadata["selector"]
        ),
        "by_pair": _group_metrics(prediction, target, pair_labels),
        "by_block_pair": _group_metrics(
            prediction, target, block_pair_labels
        ),
        "by_geometry": _group_metrics(
            prediction, target, geometry_labels
        ),
    }


def _no_delta_identifiability_floor(target):
    target = np.asarray(target, dtype=float).reshape(-1)
    if len(target) % 3:
        raise ValueError("J/K/L target rows must occur in complete triplets")
    triplets = target.reshape(-1, 3)
    shared_prediction = np.repeat(
        np.mean(triplets, axis=1, keepdims=True), 3, axis=1
    ).reshape(-1)
    result = _metrics(shared_prediction, target)
    median_prediction = np.repeat(
        np.median(triplets, axis=1, keepdims=True), 3, axis=1
    ).reshape(-1)
    result["mse_floor"] = result["rmse"] ** 2
    result["mae_at_mse_optimum"] = result.pop("mae")
    result["mae_floor"] = float(np.mean(np.abs(
        median_prediction - target
    )))
    result["interpretation"] = (
        "optimistic exact MSE/RMSE lower bound for a scalar model without "
        "delta inputs: "
        "J, K, and L have identical occupation/sign descriptors within each "
        "geometry and orbital pair, so all three must receive one value"
    )
    return result


def _pair_context_relative_l2_weights(
        X, target, pair, rms_floor_relative=0.02):
    X = np.asarray(X, dtype=float)
    target = np.asarray(target, dtype=float).reshape(-1)
    pair = np.asarray(pair, dtype=int)
    if X.shape != (len(target), len(FEATURE_NAMES)):
        raise ValueError("feature matrix shape is inconsistent with target")
    if pair.shape != (len(target), 2):
        raise ValueError("pair metadata must have shape (n_rows,2)")
    if (
        not np.isfinite(rms_floor_relative)
        or not 0.0 < float(rms_floor_relative) <= 1.0
    ):
        raise ValueError("rms_floor_relative must lie in (0,1]")

    unordered_pair = np.sort(pair, axis=1)
    delta_columns = X[:, -len(KRONECKER_FEATURE_NAMES):].astype(int)
    contexts = np.column_stack((delta_columns, unordered_pair))
    unique_contexts, inverse, counts = np.unique(
        contexts, axis=0, return_inverse=True, return_counts=True
    )
    context_rms = np.sqrt(np.bincount(
        inverse, weights=target * target, minlength=len(counts)
    ) / counts)
    global_rms = float(np.sqrt(np.mean(target * target)))
    absolute_floor = float(rms_floor_relative) * global_rms
    scales = np.maximum(context_rms, absolute_floor)
    raw_weights = 1.0 / (counts[inverse] * scales[inverse] ** 2)
    weights = raw_weights / float(np.mean(raw_weights))
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("pair-context weighting produced invalid weights")
    summary = {
        "mode": "pair_context_relative_l2",
        "source": (
            "six primitive delta values and unordered orbital-pair identity; "
            "targets set only the per-context RMS scale"
        ),
        "formula": (
            "equal-context mean squared relative error with "
            "scale=max(context_RMS,rms_floor_relative*global_RMS)"
        ),
        "contexts": int(len(unique_contexts)),
        "global_target_rms": global_rms,
        "rms_floor_relative": float(rms_floor_relative),
        "rms_floor_absolute": absolute_floor,
        "floor_capped_contexts": int(np.count_nonzero(
            context_rms < absolute_floor
        )),
        "context_rms_min": float(np.min(context_rms)),
        "context_rms_max": float(np.max(context_rms)),
        "training_weight_min": float(np.min(weights)),
        "training_weight_max": float(np.max(weights)),
        "training_weight_mean": float(np.mean(weights)),
        "effective_training_rows": float(
            np.sum(weights) ** 2 / np.sum(weights * weights)
        ),
        "pysr_fit_weights_supplied": True,
    }
    return weights, summary


def _reversed_pair_features(X):
    X = np.asarray(X, dtype=float)
    reversed_X = X.copy()
    reversed_X[:, 0] = X[:, 1]
    reversed_X[:, 1] = X[:, 0]
    reversed_X[:, 2] = X[:, 3]
    reversed_X[:, 3] = X[:, 2]
    return reversed_X


def _block_matrices(prediction, metadata, n_geometry, norb):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if len(prediction) != len(metadata["selector"]):
        raise ValueError("prediction length is inconsistent with metadata")
    independent = {
        block: np.full((n_geometry, norb, norb), np.nan)
        for block in ("J", "K", "L")
    }
    for value, geometry, block, (p, q) in zip(
        prediction, metadata["geometry_index"], metadata["selector"],
        metadata["pair"],
    ):
        independent[str(block)][int(geometry), int(p), int(q)] = value
    symmetric = {
        block: values.copy() for block, values in independent.items()
    }
    for block, values in independent.items():
        for p in range(norb):
            for q in range(p + 1, norb):
                average = 0.5 * (values[:, p, q] + values[:, q, p])
                symmetric[block][:, p, q] = average
                symmetric[block][:, q, p] = average
    return independent, symmetric


def _canonical_block_matrices(independent):
    required = {"J", "K", "L"}
    if set(independent) != required:
        raise ValueError("independent block matrices must contain J, K, and L")
    result = {block: np.asarray(values, dtype=float).copy()
              for block, values in independent.items()}
    shapes = {values.shape for values in result.values()}
    if len(shapes) != 1:
        raise ValueError("independent block matrices must have equal shapes")
    _, norb, second_norb = next(iter(shapes))
    if norb != second_norb:
        raise ValueError("block matrices must be square")
    for block, values in independent.items():
        for p in range(norb):
            for q in range(p + 1, norb):
                result[block][:, p, q] = values[:, p, q]
                result[block][:, q, p] = values[:, p, q]
    return result


def _assemble_jkl_projected_gamma(n_data, delta_blocks):
    n_data = np.asarray(n_data, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries,norb)")
    n_geometry, norb = n_data.shape
    electron_count, _ = infer_constant_electron_count(n_data)
    required = {"J", "K", "L"}
    if set(delta_blocks) != required:
        raise ValueError("delta_blocks must contain exactly J, K, and L")
    for block in required:
        values = np.asarray(delta_blocks[block], dtype=float)
        if values.shape != (n_geometry, norb, norb):
            raise ValueError(
                f"Delta {block} has shape {values.shape}; expected "
                f"{(n_geometry, norb, norb)}"
            )
        off_diagonal = ~np.eye(norb, dtype=bool)
        if not np.all(np.isfinite(values[:, off_diagonal])):
            raise ValueError(f"Delta {block} off-diagonal values must be finite")

    D = 0.5 * hf_rdm2(n_data)
    for p in range(norb):
        for q in range(p + 1, norb):
            delta_j = 0.5 * (
                delta_blocks["J"][:, p, q]
                + delta_blocks["J"][:, q, p]
            )
            delta_k = 0.5 * (
                delta_blocks["K"][:, p, q]
                + delta_blocks["K"][:, q, p]
            )
            delta_l = 0.5 * (
                delta_blocks["L"][:, p, q]
                + delta_blocks["L"][:, q, p]
            )
            D[:, p, p, q, q] += delta_j
            D[:, q, q, p, p] += delta_j
            D[:, p, q, q, p] += delta_k
            D[:, q, p, p, q] += delta_k
            D[:, p, q, p, q] += delta_l
            D[:, q, p, q, p] += delta_l

    n = 0.5 * n_data
    for p in range(norb):
        off_diagonal_j = np.trace(
            D[:, p, p, :, :], axis1=1, axis2=2
        ) - D[:, p, p, p, p]
        D[:, p, p, p, p] = (
            (electron_count - 1) * n[:, p] - off_diagonal_j
        )
    gamma = 2.0 * D
    if not np.all(np.isfinite(gamma)):
        raise ValueError("JKL-projected Gamma contains non-finite values")
    return gamma


def _projected_gamma_diagnostics(gamma, n_data):
    gamma = np.asarray(gamma, dtype=float)
    n_data = np.asarray(n_data, dtype=float)
    n_geometry, norb = n_data.shape
    if gamma.shape != (n_geometry, norb, norb, norb, norb):
        raise ValueError("Gamma and occupation dimensions are inconsistent")
    electron_count, _ = infer_constant_electron_count(n_data)
    D = 0.5 * gamma
    trace = np.einsum("giijj->g", D)
    trace_target = electron_count * (electron_count - 1) / 2.0
    contraction = np.einsum("gpqrr->gpq", D)
    contraction_target = np.zeros_like(contraction)
    diagonal = np.arange(norb)
    contraction_target[:, diagonal, diagonal] = (
        (electron_count - 1) * 0.5 * n_data
    )
    return {
        "pair_normalized_trace_max_abs_error": float(np.max(np.abs(
            trace - trace_target
        ))),
        "pair_normalized_contraction_max_abs_error": float(np.max(np.abs(
            contraction - contraction_target
        ))),
        "pair_swap_symmetry_max_abs_error": float(np.max(np.abs(
            gamma - gamma.transpose(0, 3, 4, 1, 2)
        ))),
        "pair_exchange_symmetry_max_abs_error": float(np.max(np.abs(
            gamma - gamma.transpose(0, 2, 1, 4, 3)
        ))),
        "Gamma_diagonal_minimum": float(np.min(
            gamma[:, diagonal, diagonal, diagonal, diagonal]
        )),
    }


def _energy_error_metrics(prediction, reference):
    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if prediction.shape != reference.shape or prediction.ndim != 1:
        raise ValueError("energy series must be equal one-dimensional arrays")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(reference)):
        raise ValueError("energy series must be finite")
    error = prediction - reference
    return {
        "mean_signed_hartree": float(np.mean(error)),
        "mean_abs_hartree": float(np.mean(np.abs(error))),
        "rmse_hartree": float(np.sqrt(np.mean(error * error))),
        "max_abs_hartree": float(np.max(np.abs(error))),
        "mean_abs_millihartree": float(1000.0 * np.mean(np.abs(error))),
        "max_abs_millihartree": float(1000.0 * np.max(np.abs(error))),
    }


def _plot_jkl_energy_comparison(
        path, R, E_fci, E_fci_jkl, E_raw_jkl, E_clean_jkl, molecule):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(R)
    fig, axes = plt.subplots(
        3, 1, figsize=(9.0, 9.0), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0, 1.0]},
    )
    axes[0].plot(R[order], E_fci[order], "k-", lw=2.5, label="FCI")
    axes[0].plot(
        R[order], E_fci_jkl[order], color="0.45", ls="--", lw=2.0,
        label="FCI-JKL projection",
    )
    axes[0].plot(
        R[order], E_raw_jkl[order], color="C0", ls="-.", lw=1.9,
        label="PySR-JKL raw",
    )
    axes[0].plot(
        R[order], E_clean_jkl[order], color="C1", ls=":", lw=2.1,
        label="PySR-JKL clean",
    )
    axes[0].set_ylabel("Energy (Hartree)")
    axes[0].set_title(f"{molecule}: J/K/L-projected energy")
    axes[0].legend()

    axes[1].plot(
        R[order], 1000.0 * np.abs(E_fci_jkl[order] - E_fci[order]),
        color="0.45", ls="--", lw=2.0, label="FCI-JKL vs FCI",
    )
    axes[1].plot(
        R[order], 1000.0 * np.abs(E_raw_jkl[order] - E_fci[order]),
        color="C0", ls="-.", lw=1.9, label="PySR raw vs FCI",
    )
    axes[1].plot(
        R[order], 1000.0 * np.abs(E_clean_jkl[order] - E_fci[order]),
        color="C1", ls=":", lw=2.1, label="PySR clean vs FCI",
    )
    axes[1].set_ylabel("Error vs FCI (mHa)")
    axes[1].legend(fontsize=8)
    axes[2].plot(
        R[order], 1000.0 * np.abs(E_raw_jkl[order] - E_fci_jkl[order]),
        color="C0", ls="-.", lw=1.9, label="PySR raw vs FCI-JKL",
    )
    axes[2].plot(
        R[order], 1000.0 * np.abs(E_clean_jkl[order] - E_fci_jkl[order]),
        color="C1", ls=":", lw=2.1, label="PySR clean vs FCI-JKL",
    )
    axes[2].set_xlabel(r"$R$ (Angstrom)")
    axes[2].set_ylabel("Regression error (mHa)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _jkl_energy_postprocessing(
        gamma_fci_jkl, gamma_raw_jkl, gamma_clean_jkl, basis, molecule,
        outdir, make_plot):
    from synof.analysis import (
        compute_energy_from_fci_2rdm,
        compute_energy_from_predicted_2rdm,
    )

    R, E_fci, E_from_fci_rdm = compute_energy_from_fci_2rdm(
        basis=basis, molecule=molecule
    )
    series = {}
    for name, gamma in (
        ("fci_jkl", gamma_fci_jkl),
        ("raw_jkl", gamma_raw_jkl),
        ("clean_jkl", gamma_clean_jkl),
    ):
        R_variant, E_variant = compute_energy_from_predicted_2rdm(
            gamma, basis=basis, molecule=molecule
        )
        if R_variant.shape != R.shape or not np.allclose(
            R_variant, R, rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"{name} energy geometries do not match FCI")
        series[name] = E_variant

    energy_path = os.path.join(outdir, "jkl_projected_energies.npz")
    temporary = f"{energy_path}.tmp.npz"
    np.savez(
        temporary,
        R=R,
        E_fci=E_fci,
        E_from_fci_rdm=E_from_fci_rdm,
        E_fci_jkl=series["fci_jkl"],
        E_pysr_raw_jkl=series["raw_jkl"],
        E_pysr_clean_jkl=series["clean_jkl"],
    )
    os.replace(temporary, energy_path)
    result = {
        "artifact": energy_path,
        "interpretation": {
            "evaluation": (
                "non-self-consistent evaluation on saved FCI natural "
                "orbitals and occupations; no FCI 2-RDM elements enter the "
                "PySR-JKL projection"
            ),
            "fci_jkl_vs_fci_rdm": (
                "two-body error intrinsic to discarding beyond-JKL cumulant "
                "elements with the same rebuilt integrals"
            ),
            "fci_jkl_vs_fci": (
                "JKL truncation plus the separately reported FCI-RDM energy "
                "reconstruction floor"
            ),
            "pysr_vs_fci_jkl": "symbolic-regression J/K/L error",
            "pysr_vs_fci": "combined J/K/L regression and truncation error",
        },
        "metrics": {
            "fci_rdm_energy_sanity": _energy_error_metrics(
                E_from_fci_rdm, E_fci
            ),
            "fci_jkl_vs_fci": _energy_error_metrics(
                series["fci_jkl"], E_fci
            ),
            "fci_jkl_vs_fci_rdm": _energy_error_metrics(
                series["fci_jkl"], E_from_fci_rdm
            ),
            "raw_pysr_jkl_vs_fci_jkl": _energy_error_metrics(
                series["raw_jkl"], series["fci_jkl"]
            ),
            "clean_pysr_jkl_vs_fci_jkl": _energy_error_metrics(
                series["clean_jkl"], series["fci_jkl"]
            ),
            "raw_pysr_jkl_vs_fci": _energy_error_metrics(
                series["raw_jkl"], E_fci
            ),
            "clean_pysr_jkl_vs_fci": _energy_error_metrics(
                series["clean_jkl"], E_fci
            ),
        },
        "plot": None,
    }
    if make_plot:
        plot_path = os.path.join(outdir, "plots", "energy_jkl_projection.png")
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        _plot_jkl_energy_comparison(
            plot_path, R, E_fci, series["fci_jkl"], series["raw_jkl"],
            series["clean_jkl"], molecule,
        )
        result["plot"] = plot_path
    return result


def _write_results(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "jkl_delta_cumulant_results.json")
    temporary = f"{json_path}.tmp"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temporary, json_path)

    equation_path = os.path.join(outdir, "jkl_delta_cumulant_equation.log")
    with open(equation_path, "w") as handle:
        handle.write(f"status = {payload['status']}\n")
        handle.write("training_policy = all_geometries\n")
        handle.write(
            f"training_objective = {payload['weighting']['mode']}\n"
        )
        handle.write(f"feature_names = {payload['feature_names']}\n")
        for key, value in payload.get("pysr_settings", {}).items():
            handle.write(f"PySR[{key}] = {value}\n")
        result = payload.get("expression")
        if result is not None:
            handle.write(
                f"Delta_JKL_raw = {result['raw']['expression']}\n"
                f"Delta_JKL_clean = {result['clean']['expression']}\n"
                f"raw_full_mae = {result['raw']['metrics']['full']['mae']}\n"
                f"clean_full_mae = "
                f"{result['clean']['metrics']['full']['mae']}\n"
            )
        energy = payload.get("energy_postprocessing")
        if energy is not None:
            metrics = energy["metrics"]
            handle.write(
                "fci_jkl_vs_fci_mean_abs_hartree = "
                f"{metrics['fci_jkl_vs_fci']['mean_abs_hartree']}\n"
                "raw_pysr_jkl_vs_fci_jkl_mean_abs_hartree = "
                f"{metrics['raw_pysr_jkl_vs_fci_jkl']['mean_abs_hartree']}\n"
                "clean_pysr_jkl_vs_fci_jkl_mean_abs_hartree = "
                f"{metrics['clean_pysr_jkl_vs_fci_jkl']['mean_abs_hartree']}\n"
                "raw_pysr_jkl_vs_fci_mean_abs_hartree = "
                f"{metrics['raw_pysr_jkl_vs_fci']['mean_abs_hartree']}\n"
                "clean_pysr_jkl_vs_fci_mean_abs_hartree = "
                f"{metrics['clean_pysr_jkl_vs_fci']['mean_abs_hartree']}\n"
            )
        if payload.get("partial_expression") is not None:
            handle.write(
                f"Delta_JKL_partial = {payload['partial_expression']}\n"
            )

    timing_path = os.path.join(outdir, "jkl_delta_cumulant_timing.log")
    with open(timing_path, "w") as handle:
        handle.write(f"status = {payload['status']}\n")
        handle.write(f"started_at_utc = {payload.get('started_at_utc')}\n")
        handle.write(f"finished_at_utc = {payload.get('finished_at_utc')}\n")
        handle.write(
            f"search_elapsed_seconds = {payload.get('search_elapsed_seconds')}\n"
        )
        handle.write(f"elapsed_seconds = {payload.get('elapsed_seconds')}\n")
    return json_path, equation_path, timing_path


def _plot_block_pairs(outdir, target, raw, clean, metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}
    for block in ("J", "K", "L"):
        block_dir = os.path.join(outdir, "plots", block)
        os.makedirs(block_dir, exist_ok=True)
        for p, q in sorted({
            tuple(map(int, pair))
            for pair in metadata["pair"][metadata["selector"] == block]
            if int(pair[0]) < int(pair[1])
        }):
            selected = (
                (metadata["selector"] == block)
                & (metadata["pair"][:, 0] == p)
                & (metadata["pair"][:, 1] == q)
            )
            order = np.argsort(metadata["geometry_index"][selected])
            x = metadata["geometry_index"][selected][order]
            path = os.path.join(block_dir, f"p{p}_q{q}.png")
            fig, axis = plt.subplots(figsize=(7.2, 4.8))
            axis.plot(x, target[selected][order], "k-", linewidth=2.5,
                      label="FCI cumulant")
            axis.plot(x, raw[selected][order], "C0--", linewidth=1.8,
                      label="PySR raw")
            axis.plot(x, clean[selected][order], "C1:", linewidth=1.8,
                      label="PySR clean")
            axis.set_xlabel("geometry index")
            axis.set_ylabel(r"$\Delta$")
            axis.set_title(f"{block} block, p={p}, q={q}")
            axis.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=220)
            plt.close(fig)
            paths[f"{block}_p{p}_q{q}"] = path
    return paths


def run_jkl_delta_cumulant_discovery(molecule=None, make_plots=True):
    if molecule is None:
        molecule = cfg.MOLECULE
    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=cfg.BASIS
    )
    electron_count, electron_counts = infer_constant_electron_count(n_data)
    X, y, names, metadata = build_jkl_delta_dataset(
        n_data, rdm2_no_data,
        role_threshold=float(getattr(cfg, "FULL_INDEX_ROLE_THRESHOLD", 1.0)),
    )
    if names != list(FEATURE_NAMES):
        raise AssertionError("J/K/L delta feature schema changed unexpectedly")

    weighting_mode = str(getattr(
        cfg, "JKL_DELTA_WEIGHTING", "pair_context_relative_l2"
    )).strip().lower()
    if weighting_mode == "global_mse":
        fit_weights = None
        weighting_summary = {
            "mode": "global_mse",
            "source": "uniform row-wise errors",
            "formula": "mean((prediction-target)**2)",
            "training_weight_min": 1.0,
            "training_weight_max": 1.0,
            "training_weight_mean": 1.0,
            "effective_training_rows": float(len(y)),
            "pysr_fit_weights_supplied": False,
        }
    elif weighting_mode == "pair_context_relative_l2":
        fit_weights, weighting_summary = (
            _pair_context_relative_l2_weights(
                X, y, metadata["pair"],
                rms_floor_relative=float(getattr(
                    cfg, "JKL_DELTA_RMS_FLOOR_RELATIVE", 0.02
                )),
            )
        )
    else:
        raise ValueError(
            "JKL_DELTA_WEIGHTING must be 'global_mse' or "
            "'pair_context_relative_l2'"
        )

    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=cfg.BASIS
    )
    outdir = os.path.join(
        calculation_dir, "index_discovery", _output_subdirectory(),
        weighting_mode,
    )
    pysr_root = os.path.join(outdir, "pysr_runs")
    run_id = datetime.now(timezone.utc).strftime(
        "jkl_delta_%Y%m%d_%H%M%S_%f"
    )
    planned_run_directory = os.path.join(pysr_root, run_id)
    pysr_settings, settings_overrides = _effective_pysr_settings()
    h2_reference = None
    if electron_count == 2:
        reference_prediction = evaluate_index_expression(
            H2_REFERENCE, X, FEATURE_NAMES
        )
        reference_metrics = _result_metrics(
            reference_prediction, y, metadata
        )
        reference_max_error = reference_metrics["full"]["max_abs_error"]
        if reference_max_error > H2_REFERENCE_TOLERANCE:
            raise ValueError(
                "the two-electron J/K/L reference does not match the loaded "
                f"data: max error {reference_max_error:.3e} exceeds "
                f"{H2_REFERENCE_TOLERANCE:.1e}"
            )
        h2_reference = {
            "expression": H2_REFERENCE,
            "used_for_training": False,
            "tolerance": H2_REFERENCE_TOLERANCE,
            "passed": True,
            "metrics": reference_metrics,
        }

    started_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "schema_version": 2,
        "experiment": "joint_offdiagonal_JKL_with_primitive_deltas",
        "routing": {
            "policy": "unrestricted scalar PySR; no masks supplied",
            "masks": None,
        },
        "status": "running",
        "dataset": get_calculation_name(TEMPLATE, molecule=molecule),
        "geometry_mode": molecule,
        "basis": cfg.BASIS,
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation/2",
        "domain": (
            "off-diagonal J/K/L rows in both orientations for every p<q pair"
        ),
        "outside_domain_policy": (
            "the shared diagonal is recovered from contraction; beyond-JKL "
            "cumulant elements are zero; no FCI elements are copied"
        ),
        "training": {
            "policy": "all_geometries",
            "geometries": list(range(len(n_data))),
            "geometry_count": len(n_data),
            "rows": len(y),
            "rows_per_geometry": metadata["rows_per_geometry"],
            "held_out_rows": 0,
        },
        "electron_count": int(electron_count),
        "electron_count_max_abs_error": float(np.max(np.abs(
            electron_counts - electron_count
        ))),
        "norb": int(norb),
        "pair_policy": (
            "all p<q pairs with both (p,q) and (q,p) orientations; no "
            "active-orbital filtering"
        ),
        "pairing_oracle": None,
        "same_pair_descriptor": None,
        "feature_names": names,
        "delta_signatures": metadata["delta_signatures"],
        "equivalent_slot_max_abs_error": metadata[
            "equivalent_slot_max_abs_error"
        ],
        "orbital_roles": {
            "threshold_spin_summed": float(getattr(
                cfg, "FULL_INDEX_ROLE_THRESHOLD", 1.0
            )),
            "values": metadata["orbital_roles"].astype(int).tolist(),
            "mean_occupations_spin_summed": metadata[
                "mean_occupations_spin_summed"
            ].tolist(),
        },
        "weighting": weighting_summary,
        "no_delta_identifiability_floor": (
            _no_delta_identifiability_floor(y)
        ),
        "pysr_settings_source": "config.py plus FULL_INDEX_* settings",
        "pysr_settings": pysr_settings,
        "experiment_settings_overrides": settings_overrides,
        "planned_pysr_run_directory": planned_run_directory,
        "live_hall_of_fame": os.path.join(
            planned_run_directory, "hall_of_fame.csv"
        ),
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "search_elapsed_seconds": None,
        "elapsed_seconds": None,
        "h2_reference_certification": h2_reference,
        "expression": None,
        "partial_expression": None,
        "energy_postprocessing": None,
        "plots": {},
    }
    _write_results(outdir, payload)

    print(f"J/K/L delta discovery for {molecule}")
    print(f"  geometries: {len(n_data)} (all used for training)")
    print(f"  orbitals: {norb}; rows: {len(y)}")
    print(f"  features: {', '.join(names)}")
    print(f"  objective: {weighting_mode}")
    print("  supplied block labels/masks: none")
    print("  supplied same_pair/MI descriptors: none")
    print(f"  live equations: {payload['live_hall_of_fame']}")

    sink = {}
    model = None
    started = time.perf_counter()
    try:
        with _capture_search_sigterm():
            model = _fit_symbolic_regression(
                X, y,
                variable_names=names,
                binary_operators=pysr_settings["binary_operators"],
                unary_operators=pysr_settings["unary_operators"],
                weights=fit_weights,
                sink=sink,
                print_settings=True,
                output_directory=pysr_root,
                run_id=run_id,
                deterministic=pysr_settings["random_state"] is not None,
                maxsize=pysr_settings["maxsize"],
                progress=pysr_settings["progress"],
                settings_overrides=settings_overrides,
            )
        elapsed = time.perf_counter() - started
        best = _best_model_record(model)
        raw = best["raw"]
        clean = str(_snap_equation(raw))
        raw_prediction = evaluate_index_expression(raw, X, FEATURE_NAMES)
        clean_prediction = evaluate_index_expression(clean, X, FEATURE_NAMES)
        model_prediction = np.asarray(model.predict(X), dtype=float).reshape(-1)
        raw_model_max_error = float(np.max(np.abs(
            raw_prediction - model_prediction
        )))
        reversed_X = _reversed_pair_features(X)
        raw_reversed = evaluate_index_expression(
            raw, reversed_X, FEATURE_NAMES
        )
        clean_reversed = evaluate_index_expression(
            clean, reversed_X, FEATURE_NAMES
        )
        run_directory = _model_run_directory(model)
        pareto_path, hall_path, pareto = _save_pareto_front(
            model, outdir, run_directory
        )
        payload["expression"] = {
            "selected_model": best,
            "raw": {
                "expression": raw,
                "metrics": _result_metrics(raw_prediction, y, metadata),
                "reversed_pair_metrics": _result_metrics(
                    raw_reversed, y, metadata
                ),
                "pair_swap_symmetry_error": _metrics(
                    raw_reversed, raw_prediction
                ),
            },
            "clean": {
                "expression": clean,
                "metrics": _result_metrics(clean_prediction, y, metadata),
                "reversed_pair_metrics": _result_metrics(
                    clean_reversed, y, metadata
                ),
                "pair_swap_symmetry_error": _metrics(
                    clean_reversed, clean_prediction
                ),
            },
            "raw_expression_vs_model_predict_max_abs_error": (
                raw_model_max_error
            ),
            "pysr_run_directory": run_directory,
            "pysr_pareto": pareto_path,
            "pysr_hall_of_fame": hall_path,
            "pareto_front": pareto,
        }
        floor_mse = payload["no_delta_identifiability_floor"]["mse_floor"]
        for variant in ("raw", "clean"):
            variant_rmse = payload["expression"][variant]["metrics"][
                "full"
            ]["rmse"]
            variant_mse = variant_rmse ** 2
            payload["expression"][variant][
                "mse_improvement_over_no_delta_floor"
            ] = floor_mse / max(variant_mse, np.finfo(float).tiny)
        prediction_path = os.path.join(outdir, "jkl_delta_predictions.npz")
        prediction_temporary = f"{prediction_path}.tmp.npz"
        np.savez(
            prediction_temporary,
            target=y,
            raw=raw_prediction,
            clean=clean_prediction,
            geometry_index=metadata["geometry_index"],
            pair=metadata["pair"],
            selector=metadata["selector"],
            tensor_index=metadata["tensor_index"],
        )
        os.replace(prediction_temporary, prediction_path)
        payload["prediction_artifact"] = prediction_path
        target_independent, target_symmetric = _block_matrices(
            y, metadata, len(n_data), norb
        )
        raw_independent, raw_symmetric = _block_matrices(
            raw_prediction, metadata, len(n_data), norb
        )
        clean_independent, clean_symmetric = _block_matrices(
            clean_prediction, metadata, len(n_data), norb
        )
        target_canonical = _canonical_block_matrices(target_independent)
        raw_canonical = _canonical_block_matrices(raw_independent)
        clean_canonical = _canonical_block_matrices(clean_independent)
        matrix_path = os.path.join(outdir, "jkl_delta_block_matrices.npz")
        matrix_temporary = f"{matrix_path}.tmp.npz"
        matrix_arrays = {}
        for block in ("J", "K", "L"):
            matrix_arrays[f"target_{block}"] = target_symmetric[block]
            matrix_arrays[f"raw_independent_{block}"] = raw_independent[block]
            matrix_arrays[f"raw_canonical_{block}"] = raw_canonical[block]
            matrix_arrays[f"raw_symmetric_{block}"] = raw_symmetric[block]
            matrix_arrays[f"clean_independent_{block}"] = (
                clean_independent[block]
            )
            matrix_arrays[f"clean_canonical_{block}"] = (
                clean_canonical[block]
            )
            matrix_arrays[f"clean_symmetric_{block}"] = (
                clean_symmetric[block]
            )
        np.savez(matrix_temporary, **matrix_arrays)
        os.replace(matrix_temporary, matrix_path)
        payload["block_matrix_artifact"] = matrix_path
        payload["block_matrix_policy"] = (
            "off-diagonal J/K/L values only; diagonals are NaN; independent "
            "orientations, canonical p<q-copy predictions, and p/q-averaged "
            "predictions are saved separately"
        )
        gamma_fci_jkl = _assemble_jkl_projected_gamma(
            n_data, target_canonical
        )
        gamma_raw_jkl = _assemble_jkl_projected_gamma(
            n_data, raw_canonical
        )
        gamma_clean_jkl = _assemble_jkl_projected_gamma(
            n_data, clean_canonical
        )
        gamma_path = os.path.join(outdir, "jkl_projected_gamma.npz")
        gamma_temporary = f"{gamma_path}.tmp.npz"
        np.savez(
            gamma_temporary,
            Gamma_fci_jkl_projection=gamma_fci_jkl,
            Gamma_pysr_raw_jkl=gamma_raw_jkl,
            Gamma_pysr_clean_jkl=gamma_clean_jkl,
        )
        os.replace(gamma_temporary, gamma_path)
        payload["projected_gamma_artifact"] = gamma_path
        payload["projected_gamma_policy"] = {
            "reference": "Gamma0=hf_rdm2(spin-summed occupations)",
            "offdiagonal": (
                "evaluate canonical p<q rows and copy them to symmetry-"
                "equivalent J/K/L slots in Gamma=Gamma0+2*Delta"
            ),
            "diagonal": (
                "D_pppp=(N-1)*n_p-sum_(q!=p)D_ppqq, with D=Gamma/2"
            ),
            "beyond_JKL_cumulant": "zero",
            "fci_copy_into_pysr_tensor": False,
        }
        payload["projected_gamma_diagnostics"] = {
            "fci_jkl_projection": _projected_gamma_diagnostics(
                gamma_fci_jkl, n_data
            ),
            "pysr_raw_jkl": _projected_gamma_diagnostics(
                gamma_raw_jkl, n_data
            ),
            "pysr_clean_jkl": _projected_gamma_diagnostics(
                gamma_clean_jkl, n_data
            ),
        }
        if make_plots:
            payload["plots"].update(_plot_block_pairs(
                outdir, y, raw_prediction, clean_prediction, metadata
            ))
        payload["energy_postprocessing"] = _jkl_energy_postprocessing(
            gamma_fci_jkl, gamma_raw_jkl, gamma_clean_jkl,
            cfg.BASIS, molecule, outdir, make_plots,
        )
        if payload["energy_postprocessing"]["plot"] is not None:
            payload["plots"]["energy_jkl_projection"] = (
                payload["energy_postprocessing"]["plot"]
            )
        payload["status"] = "complete"
        payload["search_elapsed_seconds"] = float(elapsed)
        payload["elapsed_seconds"] = float(time.perf_counter() - started)
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as exc:
        payload["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        )
        payload["partial_expression"] = _recover_best_equation(
            model if model is not None else sink.get("model")
        )
        payload["elapsed_seconds"] = float(time.perf_counter() - started)
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["error"] = f"{type(exc).__name__}: {exc}"
        _write_results(outdir, payload)
        raise

    paths = _write_results(outdir, payload)
    print(f"  raw:   {payload['expression']['raw']['expression']}")
    print(f"  clean: {payload['expression']['clean']['expression']}")
    print(
        "  raw MAE/NRMSE: "
        f"{payload['expression']['raw']['metrics']['full']['mae']:.3e}/"
        f"{payload['expression']['raw']['metrics']['full']['normalized_rmse']:.3e}"
    )
    for path in paths:
        print(f"Wrote {path}")
    return payload
