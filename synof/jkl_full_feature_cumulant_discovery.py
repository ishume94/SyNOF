"""Fit signed J/K/L cumulants with the established 22-feature schema."""

from datetime import datetime, timezone
import json
import os
import time

import numpy as np

from synof import config as cfg
from synof.full_index_cumulant_discovery import (
    FULL_INDEX_DELTA_COLUMNS,
    FULL_INDEX_FEATURE_NAMES,
    _best_model_record,
    _capture_search_sigterm,
    _effective_pysr_settings,
    _model_run_directory,
    _save_pareto_front,
    _tensor_diagnostic_series,
    _tensor_diagnostic_summary,
    build_full_index_features,
    context_relative_l2_weights,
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


FULL_22_FEATURE_NAMES = tuple(FULL_INDEX_FEATURE_NAMES)
PAIR_12_FEATURE_NAMES = (
    "n_p", "n_q", "h_p", "h_q", "c_p", "c_q",
    *KRONECKER_FEATURE_NAMES,
)
FEATURE_PROFILES = {
    "full_22": FULL_22_FEATURE_NAMES,
    "pair_12": PAIR_12_FEATURE_NAMES,
}
FEATURE_NAMES = FULL_22_FEATURE_NAMES
BLOCKS = (
    ("J", "ppqq", lambda p, q: (p, p, q, q)),
    ("K", "pqqp", lambda p, q: (p, q, q, p)),
    ("L", "pqpq", lambda p, q: (p, q, p, q)),
)


def _feature_profile(value):
    value = str(value).strip().lower()
    if value not in FEATURE_PROFILES:
        raise ValueError(
            "feature_profile must be 'pair_12' or 'full_22'"
        )
    return value


def _output_subdirectory(value=None, feature_profile="pair_12"):
    feature_profile = _feature_profile(feature_profile)
    if value is None:
        if feature_profile == "pair_12":
            value = getattr(
                cfg, "JKL_PAIR_12_OUTPUT_SUBDIR",
                "jkl_pair_12_features",
            )
        else:
            value = getattr(
                cfg, "JKL_FULL_FEATURE_OUTPUT_SUBDIR",
                "jkl_full_22_features",
            )
    value = str(value).strip()
    if (
        not value
        or value in {".", ".."}
        or os.path.isabs(value)
        or os.path.basename(value) != value
    ):
        raise ValueError(
            "JKL output subdirectory must be one non-empty "
            "directory name"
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


def build_jkl_delta_dataset(
        n_data, rdm2_no_data, role_threshold=1.0,
        feature_profile="pair_12"):
    feature_profile = _feature_profile(feature_profile)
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
    delta = 0.5 * (rdm2_no_data - hf_rdm2(n_data))
    rows = _block_rows(norb)
    index_table = np.asarray(
        [row["representative"] for row in rows], dtype=int
    )
    delta_features = _kronecker_features(index_table)

    full_X = build_full_index_features(n, roles, index_table)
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
            y[cursor] = float(np.mean(values))
            geometry_index[cursor] = geometry
            pair[cursor] = (p, q)
            selector[cursor] = row["selector"]
            tensor_index[cursor] = row["representative"]
            cursor += 1

    if feature_profile == "pair_12":
        geometry_rows = geometry_index
        p_rows = pair[:, 0]
        q_rows = pair[:, 1]
        n_p = n[geometry_rows, p_rows]
        n_q = n[geometry_rows, q_rows]
        c_p = roles[p_rows] * np.sqrt(n_p)
        c_q = roles[q_rows] * np.sqrt(n_q)
        X = np.column_stack((
            n_p, n_q, 1.0 - n_p, 1.0 - n_q, c_p, c_q,
            full_X[:, FULL_INDEX_DELTA_COLUMNS],
        ))
        feature_names = PAIR_12_FEATURE_NAMES
    else:
        X = full_X
        feature_names = FULL_22_FEATURE_NAMES

    delta_columns = [
        feature_names.index(name) for name in KRONECKER_FEATURE_NAMES
    ]

    expected_delta_signatures = {
        "J": (1, 0, 0, 0, 0, 1),
        "K": (0, 0, 1, 1, 0, 0),
        "L": (0, 1, 0, 0, 1, 0),
    }
    observed_delta_signatures = {}
    for label in ("J", "K", "L"):
        signature_rows = np.unique(
            X[np.ix_(selector == label, delta_columns)], axis=0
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
        "feature_profile": feature_profile,
    }
    return X, y, list(feature_names), metadata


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


def _p_eigenspectrum(gamma):
    gamma = np.asarray(gamma, dtype=float)
    n_geometry, norb = gamma.shape[:2]
    D = 0.5 * gamma
    matrices = D.transpose(0, 1, 3, 2, 4).reshape(
        n_geometry, norb * norb, norb * norb
    )
    antihermiticity = np.max(np.abs(
        matrices - matrices.swapaxes(1, 2)
    ), axis=(1, 2))
    hermitian = 0.5 * (matrices + matrices.swapaxes(1, 2))
    return np.linalg.eigvalsh(hermitian), antihermiticity


def _signed_jkl_diagnostics(
        outdir, n_data, rdm2_no_data, gamma_variants,
        energy_postprocessing, make_plots):
    constraint_tolerance = float(getattr(cfg, "RDM2_SYM_TOL", 1e-8))
    positivity_tolerance = float(getattr(cfg, "RDM2_SDP_TOL", 1e-8))
    series = {}
    summaries = {}
    spectra = {}
    antihermiticity = {}
    for name, gamma in gamma_variants.items():
        series[name] = _tensor_diagnostic_series(
            gamma, rdm2_no_data, n_data, positivity_tolerance
        )
        summaries[name] = _tensor_diagnostic_summary(
            series[name], constraint_tolerance, positivity_tolerance
        )
        spectra[name], antihermiticity[name] = _p_eigenspectrum(gamma)

    spectrum_path = os.path.join(outdir, "jkl_signed_P_eigenvalues.npz")
    temporary = f"{spectrum_path}.tmp.npz"
    arrays = {
        "positivity_tolerance": np.asarray(positivity_tolerance),
        "constraint_tolerance": np.asarray(constraint_tolerance),
    }
    for name in gamma_variants:
        arrays[f"{name}_P_eigenvalues"] = spectra[name]
        arrays[f"{name}_P_min_eigenvalue"] = spectra[name][:, 0]
        arrays[f"{name}_P_antihermiticity"] = antihermiticity[name]
        arrays[f"{name}_P_positive"] = (
            (spectra[name][:, 0] >= -positivity_tolerance)
            & (antihermiticity[name] <= positivity_tolerance)
        )
    np.savez(temporary, **arrays)
    os.replace(temporary, spectrum_path)

    table_path = os.path.join(outdir, "jkl_signed_diagnostics.tsv")
    with open(table_path, "w") as handle:
        columns = ["geometry"]
        for name in gamma_variants:
            columns.extend((
                f"{name}_P_min_eigenvalue",
                f"{name}_P_antihermiticity",
                f"{name}_P_positive",
                f"{name}_trace_abs_error",
                f"{name}_contraction_max_abs_error",
            ))
        handle.write("\t".join(columns) + "\n")
        for geometry in range(len(n_data)):
            values = [str(geometry)]
            for name in gamma_variants:
                positive = (
                    spectra[name][geometry, 0] >= -positivity_tolerance
                    and antihermiticity[name][geometry]
                    <= positivity_tolerance
                )
                values.extend((
                    f"{spectra[name][geometry, 0]:.12e}",
                    f"{antihermiticity[name][geometry]:.12e}",
                    str(int(positive)),
                    f"{series[name]['trace']['prediction_abs_error'][geometry]:.12e}",
                    f"{series[name]['contraction']['prediction_max_abs_error'][geometry]:.12e}",
                ))
            handle.write("\t".join(values) + "\n")

    plots = {}
    if make_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_dir = os.path.join(outdir, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        spectrum_plot = os.path.join(plot_dir, "signed_JKL_P_SDP.png")
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.0, 8.5))
        labels = {
            "fci_jkl": "FCI-JKL projection",
            "raw_jkl": "PySR raw JKL",
            "clean_jkl": "PySR clean JKL",
        }
        for axis, name in zip(axes, gamma_variants):
            axis.axhline(0.0, color="k", lw=0.8)
            axis.axhline(
                -positivity_tolerance, color="0.5", ls=":", lw=0.8,
                label="-tolerance",
            )
            axis.plot(spectra[name][:, 0], lw=1.8, label=labels[name])
            axis.set_ylabel(r"$\lambda_{min}(P)$")
            axis.legend(fontsize=8)
        axes[-1].set_xlabel("geometry index")
        fig.tight_layout()
        fig.savefig(spectrum_plot, dpi=220)
        plt.close(fig)
        plots["P_SDP"] = spectrum_plot

        energy = np.load(energy_postprocessing["artifact"])
        energy_plot = os.path.join(plot_dir, "signed_JKL_energy_P_SDP.png")
        energy_keys = {
            "fci_jkl": "E_fci_jkl",
            "raw_jkl": "E_pysr_raw_jkl",
            "clean_jkl": "E_pysr_clean_jkl",
        }
        R = energy["R"]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.0, 9.0))
        for axis, name in zip(axes, gamma_variants):
            positive = arrays[f"{name}_P_positive"]
            values = energy[energy_keys[name]]
            axis.plot(R, values, color="0.75", lw=1.0)
            axis.scatter(R[positive], values[positive], c="C2", s=20,
                         label="P positive")
            axis.scatter(R[~positive], values[~positive], c="C3", s=26,
                         marker="x", label="fails P positivity")
            axis.set_ylabel("Energy (Ha)")
            axis.set_title(labels[name])
            axis.legend(fontsize=8)
        axes[-1].set_xlabel("R (Angstrom)")
        fig.tight_layout()
        fig.savefig(energy_plot, dpi=220)
        plt.close(fig)
        plots["energy_P_SDP"] = energy_plot

    return {
        "scope": (
            "signed J/K/L projection with beyond-JKL cumulant set to zero; "
            "P condition only, not complete PQG N-representability"
        ),
        "normalization": "P is built from pair-normalized D=Gamma/2",
        "positivity_tolerance": positivity_tolerance,
        "constraint_tolerance": constraint_tolerance,
        "summary": summaries,
        "eigenvalue_artifact": spectrum_path,
        "diagnostic_table": table_path,
        "plots": plots,
    }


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
        block_dir = os.path.join(
            outdir, "plots", "cumulant_elements", block
        )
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
            if block == "J":
                tensor_slot = (p, p, q, q)
            elif block == "K":
                tensor_slot = (p, q, q, p)
            else:
                tensor_slot = (p, q, p, q)
            element_name = "Delta_" + "_".join(map(str, tensor_slot))
            path = os.path.join(block_dir, f"{element_name}.png")
            fig, axis = plt.subplots(figsize=(7.2, 4.8))
            axis.plot(x, target[selected][order], "k-", linewidth=2.5,
                      label="FCI cumulant")
            axis.plot(x, raw[selected][order], "C0--", linewidth=1.8,
                      label="PySR raw")
            axis.plot(x, clean[selected][order], "C1:", linewidth=1.8,
                      label="PySR clean")
            axis.set_xlabel("geometry index")
            axis.set_ylabel(r"$\Delta$")
            axis.set_title(
                rf"$\Delta_{{{''.join(map(str, tensor_slot))}}}$ "
                f"({block} block)"
            )
            axis.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=220)
            plt.close(fig)
            paths[element_name] = path
    return paths


def run_jkl_full_feature_cumulant_discovery(
        molecule=None, basis=None, weighting=None, output_subdirectory=None,
        model_selection=None, early_stop_loss=None,
        disable_early_stop=False, full_batch=False, make_plots=True,
        feature_profile="pair_12"):
    feature_profile = _feature_profile(feature_profile)
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    basis = str(basis).strip()
    if not basis:
        raise ValueError("basis must be a non-empty string")
    weighting_mode = str(
        "global_mse" if weighting is None else weighting
    ).strip().lower()
    if weighting_mode not in {"global_mse", "context_relative_l2"}:
        raise ValueError(
            "weighting must be 'global_mse' or 'context_relative_l2'"
        )
    if feature_profile == "pair_12" and weighting_mode != "global_mse":
        raise ValueError(
            "The symmetry-compressed pair_12 experiment currently uses "
            "global_mse only"
        )
    if model_selection is not None:
        model_selection = str(model_selection).strip().lower()
        if model_selection not in {"accuracy", "best", "score"}:
            raise ValueError(
                "model_selection must be 'accuracy', 'best', or 'score'"
            )
    if early_stop_loss is not None and disable_early_stop:
        raise ValueError(
            "early_stop_loss and disable_early_stop are mutually exclusive"
        )
    if early_stop_loss is not None and (
        isinstance(early_stop_loss, (bool, np.bool_))
        or not np.isfinite(early_stop_loss)
        or float(early_stop_loss) <= 0.0
    ):
        raise ValueError("early_stop_loss must be finite and > 0")

    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=basis
    )
    electron_count, electron_counts = infer_constant_electron_count(n_data)
    X, y, names, metadata = build_jkl_delta_dataset(
        n_data, rdm2_no_data,
        role_threshold=float(getattr(cfg, "FULL_INDEX_ROLE_THRESHOLD", 1.0)),
        feature_profile=feature_profile,
    )
    if names != list(FEATURE_PROFILES[feature_profile]):
        raise AssertionError("J/K/L delta feature schema changed unexpectedly")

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
    else:
        fit_weights, weighting_summary = context_relative_l2_weights(
            X, y,
            zero_context_loss_mix=float(getattr(
                cfg, "FULL_INDEX_RELATIVE_ZERO_LOSS_MIX", 0.40
            )),
            zero_rms_relative=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_ZERO_RMS_RELATIVE", 1e-8
            )),
            rms_floor_relative=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_RMS_FLOOR_RELATIVE", 0.02
            )),
        )

    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis
    )
    output_subdirectory = _output_subdirectory(
        output_subdirectory, feature_profile=feature_profile
    )
    outdir = os.path.join(
        calculation_dir, "index_discovery", output_subdirectory,
        weighting_mode,
    )
    try:
        os.makedirs(outdir, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"The loss-specific output directory already exists: '{outdir}'. "
            "Choose another --output-subdir; existing results are never "
            "overwritten automatically."
        ) from exc
    pysr_root = os.path.join(outdir, "pysr_runs")
    run_id = datetime.now(timezone.utc).strftime(
        "jkl_delta_%Y%m%d_%H%M%S_%f"
    )
    planned_run_directory = os.path.join(pysr_root, run_id)
    pysr_settings, settings_overrides = _effective_pysr_settings()
    if weighting_mode == "global_mse":
        pysr_settings["elementwise_loss"] = "L2DistLoss()"
        settings_overrides["elementwise_loss"] = "L2DistLoss()"
    if model_selection is not None:
        pysr_settings["model_selection"] = model_selection
        settings_overrides["model_selection"] = model_selection
    if disable_early_stop:
        pysr_settings["early_stop_condition"] = None
        settings_overrides["early_stop_condition"] = None
    elif early_stop_loss is not None:
        condition = (
            "f(loss, complexity) = (loss < "
            f"{float(early_stop_loss):.17g})"
        )
        pysr_settings["early_stop_condition"] = condition
        settings_overrides["early_stop_condition"] = condition
    if full_batch:
        pysr_settings["batching"] = False
        settings_overrides["batching"] = False

    started_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "schema_version": 1,
        "experiment": (
            "joint_signed_JKL_with_symmetry_compressed_pair_12_schema"
            if feature_profile == "pair_12"
            else "joint_signed_JKL_with_full_22_feature_schema"
        ),
        "routing": {
            "policy": "unrestricted scalar PySR; no masks supplied",
            "masks": None,
        },
        "status": "running",
        "dataset": get_calculation_name(TEMPLATE, molecule=molecule),
        "geometry_mode": molecule,
        "basis": basis,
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
        "feature_schema": {
            "count": len(names),
            "profile": feature_profile,
            "policy": (
                "symmetry_compressed_two_orbital_JKL_schema"
                if feature_profile == "pair_12"
                else "exact_22_input_n_s_delta_h_c_schema"
            ),
            "definition": (
                "n_p,n_q,h_p,h_q,c_p,c_q and six primitive deltas; "
                "h=1-n and c=s*sqrt(n); J/K/L index equalities remove "
                "duplicate i,j,k,l descriptors"
                if feature_profile == "pair_12"
                else "n_i..n_l, s_i..s_l, six primitive deltas, "
                "h_i..h_l, c_i..c_l with h=1-n and c=s*sqrt(n)"
            ),
        },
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
        "analytical_reference_used": False,
        "expression": None,
        "partial_expression": None,
        "energy_postprocessing": None,
        "plots": {},
    }
    _write_results(outdir, payload)

    print(f"Signed J/K/L {feature_profile} discovery for {molecule}")
    print(f"  geometries: {len(n_data)} (all used for training)")
    print(f"  orbitals: {norb}; rows: {len(y)}")
    print(f"  features: {', '.join(names)}")
    print(f"  objective: {weighting_mode}")
    print("  supplied block labels/masks: none")
    print("  supplied J/K/L labels, masks, same_pair, pair identity, MI: none")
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
        snap_tolerance = float(getattr(
            cfg, "JKL_DELTA_SNAP_TOLERANCE", 1e-6
        ))
        if not np.isfinite(snap_tolerance) or snap_tolerance < 0.0:
            raise ValueError(
                "JKL_DELTA_SNAP_TOLERANCE must be finite and non-negative"
            )
        clean = str(_snap_equation(raw, tol=snap_tolerance))
        raw_prediction = evaluate_index_expression(raw, X, names)
        clean_prediction = evaluate_index_expression(clean, X, names)
        model_prediction = np.asarray(model.predict(X), dtype=float).reshape(-1)
        raw_model_max_error = float(np.max(np.abs(
            raw_prediction - model_prediction
        )))
        run_directory = _model_run_directory(model)
        pareto_path, hall_path, pareto = _save_pareto_front(
            model, outdir, run_directory
        )
        payload["expression"] = {
            "selected_model": best,
            "raw": {
                "expression": raw,
                "metrics": _result_metrics(raw_prediction, y, metadata),
            },
            "clean": {
                "expression": clean,
                "metrics": _result_metrics(clean_prediction, y, metadata),
            },
            "raw_expression_vs_model_predict_max_abs_error": (
                raw_model_max_error
            ),
            "clean_constant_snap_tolerance": snap_tolerance,
            "pysr_run_directory": run_directory,
            "pysr_pareto": pareto_path,
            "pysr_hall_of_fame": hall_path,
            "pareto_front": pareto,
        }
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
            basis, molecule, outdir, make_plots,
        )
        payload["signed_jkl_diagnostics"] = _signed_jkl_diagnostics(
            outdir, n_data, rdm2_no_data,
            {
                "fci_jkl": gamma_fci_jkl,
                "raw_jkl": gamma_raw_jkl,
                "clean_jkl": gamma_clean_jkl,
            },
            payload["energy_postprocessing"], make_plots,
        )
        payload["plots"].update(
            payload["signed_jkl_diagnostics"]["plots"]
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
