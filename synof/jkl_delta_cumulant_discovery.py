"""Joint symbolic discovery of off-diagonal J/K/|L| cumulant blocks."""

from datetime import datetime, timezone
import hashlib
import json
import os
import time

import numpy as np

from synof import config as cfg
from synof.block_diagnostics import block_positivity_diagnostics, extract_jkl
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
    "n_p", "n_q", "h_p", "h_q",
    *KRONECKER_FEATURE_NAMES,
)
BLOCKS = (
    ("J", "ppqq", lambda p, q: (p, p, q, q)),
    ("K", "pqqp", lambda p, q: (p, q, q, p)),
    ("L", "pqpq", lambda p, q: (p, q, p, q)),
)
def _output_subdirectory():
    value = str(getattr(
        cfg, "JKL_DELTA_OUTPUT_SUBDIR", "jkl_delta_blocks_absolute_L"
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


def build_jkl_delta_dataset(n_data, rdm2_no_data):
    n_data = np.asarray(n_data, dtype=float)
    rdm2_no_data = np.asarray(rdm2_no_data, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries,norb)")
    n_geometry, norb = n_data.shape
    if norb < 2:
        raise ValueError("J/K/L discovery requires at least two orbitals")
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
                *delta_features[row_index],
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
        "delta_signatures": observed_delta_signatures,
        "equivalent_slot_max_abs_error": max_symmetry_error,
        "rows_per_geometry": len(rows),
        "orientation_policy": "both (p,q) and (q,p) for every p<q pair",
    }
    return X, y, list(FEATURE_NAMES), metadata


def _absolute_l_regression_target(signed_target, selector):
    signed_target = np.asarray(signed_target, dtype=float).reshape(-1)
    selector = np.asarray(selector).astype(str).reshape(-1)
    if signed_target.shape != selector.shape:
        raise ValueError("target and block selectors must have equal shape")
    if not np.all(np.isfinite(signed_target)):
        raise ValueError("signed cumulant target must be finite")
    if set(selector) != {"J", "K", "L"}:
        raise ValueError("block selectors must contain J, K, and L")
    result = signed_target.copy()
    result[selector == "L"] = np.abs(result[selector == "L"])
    return result


def _sha256_arrays(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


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


def _l_magnitude_nonnegativity(prediction, selector, tolerance=0.0):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    selector = np.asarray(selector).astype(str).reshape(-1)
    if prediction.shape != selector.shape:
        raise ValueError("prediction and block selectors must have equal shape")
    values = prediction[selector == "L"]
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("L-magnitude predictions must be non-empty and finite")
    tolerance = float(tolerance)
    return {
        "minimum_prediction": float(np.min(values)),
        "negative_count": int(np.count_nonzero(values < -tolerance)),
        "tolerance": tolerance,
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
        "J, K, and |L| have identical occupation/hole descriptors within each "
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


def _assemble_jkl_magnitude_surrogate_gamma(n_data, delta_blocks):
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
        raise ValueError("J/K/|L| surrogate Gamma contains non-finite values")
    return gamma


def _magnitude_surrogate_diagnostic_series(
        gamma, n_data, positivity_tolerance):
    gamma = np.asarray(gamma, dtype=float)
    n_data = np.asarray(n_data, dtype=float)
    n_geometry, norb = n_data.shape
    if gamma.shape != (n_geometry, norb, norb, norb, norb):
        raise ValueError("Gamma and occupation dimensions are inconsistent")
    electron_count, electron_counts = infer_constant_electron_count(n_data)
    D = 0.5 * gamma
    trace = np.einsum("giijj->g", D)
    trace_target = 0.5 * electron_counts * (electron_counts - 1.0)
    contraction = np.einsum("gpqrr->gpq", D)
    contraction_target = np.zeros_like(contraction)
    diagonal = np.arange(norb)
    contraction_target[:, diagonal, diagonal] = (
        (electron_counts[:, None] - 1.0) * 0.5 * n_data
    )
    pair_swap_error = np.max(np.abs(
        gamma - gamma.transpose(0, 2, 1, 4, 3)
    ), axis=(1, 2, 3, 4))
    pair_exchange_error = np.max(np.abs(
        gamma - gamma.transpose(0, 3, 4, 1, 2)
    ), axis=(1, 2, 3, 4))

    blocks = block_positivity_diagnostics(D, positivity_tolerance)
    p_matrices = D.transpose(0, 1, 3, 2, 4).reshape(
        n_geometry, norb * norb, norb * norb
    )
    p_antihermiticity = np.max(np.abs(
        p_matrices - p_matrices.swapaxes(1, 2)
    ), axis=(1, 2))
    p_hermitian = 0.5 * (p_matrices + p_matrices.swapaxes(1, 2))
    p_min_eigenvalue = np.linalg.eigvalsh(p_hermitian)[:, 0]

    L = extract_jkl(D)["L"]
    L_diagonal = np.diagonal(L, axis1=1, axis2=2)
    off_diagonal = ~np.eye(norb, dtype=bool)
    L_off_diagonal = L[:, off_diagonal]
    pairwise_violations = []
    for p in range(norb):
        for q in range(p + 1, norb):
            pairwise_violations.append(
                np.abs(L[:, p, q]) ** 2
                - L_diagonal[:, p] * L_diagonal[:, q]
            )
    max_pairwise_l_violation = np.max(pairwise_violations, axis=0)

    return {
        "electron_count": np.full(n_geometry, electron_count, dtype=float),
        "trace_target": trace_target,
        "trace": trace,
        "trace_abs_error": np.abs(trace - trace_target),
        "contraction_max_abs_error": np.max(np.abs(
            contraction - contraction_target
        ), axis=(1, 2)),
        "pair_swap_max_abs_error": pair_swap_error,
        "pair_exchange_max_abs_error": pair_exchange_error,
        "P_min_eigenvalue": p_min_eigenvalue,
        "P_max_antihermiticity": p_antihermiticity,
        "J_min_element": blocks["J_min_element"],
        "JK_sector_min_eigenvalue": blocks["JK_sector_min_eig"],
        "L_magnitude_minimum": np.min(L_off_diagonal, axis=1),
        "L_magnitude_negative_count": np.count_nonzero(
            L_off_diagonal < -float(positivity_tolerance), axis=1
        ),
        "absolute_L_min_eigenvalue": blocks["L_min_eig"],
        "absolute_L_pairwise_bound_max_violation": max_pairwise_l_violation,
    }


def _magnitude_surrogate_diagnostic_summary(series, tolerance):
    tolerance = float(tolerance)
    negative_geometry_count = int(np.count_nonzero(
        series["L_magnitude_negative_count"] > 0
    ))
    valid_magnitude_candidate = negative_geometry_count == 0
    conditional_sdp = {
        "P_failures": int(np.count_nonzero(
            (series["P_min_eigenvalue"] < -tolerance)
            | (series["P_max_antihermiticity"] > tolerance)
        )),
        "P_worst_min_eigenvalue": float(np.min(
            series["P_min_eigenvalue"]
        )),
        "J_entrywise_failures": int(np.count_nonzero(
            series["J_min_element"] < -tolerance
        )),
        "J_worst_element": float(np.min(series["J_min_element"])),
        "JK_sector_failures": int(np.count_nonzero(
            series["JK_sector_min_eigenvalue"] < -tolerance
        )),
        "JK_worst_min_eigenvalue": float(np.min(
            series["JK_sector_min_eigenvalue"]
        )),
        "absolute_L_PSD_failures": int(np.count_nonzero(
            series["absolute_L_min_eigenvalue"] < -tolerance
        )),
        "absolute_L_worst_min_eigenvalue": float(np.min(
            series["absolute_L_min_eigenvalue"]
        )),
        "absolute_L_pairwise_bound_failures": int(np.count_nonzero(
            series["absolute_L_pairwise_bound_max_violation"] > tolerance
        )),
        "absolute_L_pairwise_bound_worst_violation": float(np.max(
            series["absolute_L_pairwise_bound_max_violation"]
        )),
    }
    return {
        "scope": (
            "J/K/|L| magnitude surrogate; trace and contraction are enforced "
            "by completing Gamma_pppp from the predicted J block"
        ),
        "signed_L_required_for_energy": True,
        "pair_normalized_trace": {
            "normalization": "N(N-1)/2",
            "max_abs_error": float(np.max(series["trace_abs_error"])),
            "failures": int(np.count_nonzero(
                series["trace_abs_error"] > tolerance
            )),
        },
        "pair_normalized_contraction": {
            "max_abs_error": float(np.max(
                series["contraction_max_abs_error"]
            )),
            "failures": int(np.count_nonzero(
                series["contraction_max_abs_error"] > tolerance
            )),
        },
        "tensor_symmetry": {
            "pair_swap_max_abs_error": float(np.max(
                series["pair_swap_max_abs_error"]
            )),
            "pair_exchange_max_abs_error": float(np.max(
                series["pair_exchange_max_abs_error"]
            )),
        },
        "factorized_phase_SDP_feasibility": {
            "status": (
                "valid_magnitude_candidate"
                if valid_magnitude_candidate
                else "invalid_negative_L_magnitude_predictions"
            ),
            "valid": valid_magnitude_candidate,
            "negative_L_magnitude_geometry_count": negative_geometry_count,
            "negative_L_magnitude_value_count": int(np.sum(
                series["L_magnitude_negative_count"]
            )),
            "L_magnitude_minimum": float(np.min(
                series["L_magnitude_minimum"]
            )),
            "interpretation": (
                "The all-positive |L| matrix is one factorized-phase "
                "representative. Replacing it by S|L|S with diagonal "
                "S_pp=+/-1 preserves its spectrum. This does not test "
                "non-factorizable pair signs. SDP fields are conditional "
                "and are not a feasibility result if any predicted L "
                "magnitude is negative."
            ),
            "tolerance": tolerance,
            "conditional_numeric_diagnostics": conditional_sdp,
            **(conditional_sdp if valid_magnitude_candidate else {}),
        },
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
        handle.write("target_policy = J,K signed; L absolute magnitude\n")
        handle.write("signed_L_reconstruction = deferred\n")
        handle.write(
            f"training_objective = {payload['weighting']['mode']}\n"
        )
        handle.write(f"feature_names = {payload['feature_names']}\n")
        for key, value in payload.get("pysr_settings", {}).items():
            handle.write(f"PySR[{key}] = {value}\n")
        result = payload.get("expression")
        if result is not None:
            handle.write(
                f"Delta_JK_absL_raw = {result['raw']['expression']}\n"
                f"Delta_JK_absL_clean = {result['clean']['expression']}\n"
                f"raw_full_mae = {result['raw']['metrics']['full']['mae']}\n"
                f"clean_full_mae = "
                f"{result['clean']['metrics']['full']['mae']}\n"
            )
        if payload.get("partial_expression") is not None:
            handle.write(
                f"Delta_JK_absL_partial = {payload['partial_expression']}\n"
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


def _plot_element_series(
        path, x, target, raw, clean, title, ylabel, target_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    error_raw = raw - target
    error_clean = clean - target
    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(7.2, 6.0),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    axes[0].plot(x, target, "k-", linewidth=2.5, label=target_label)
    axes[0].plot(x, raw, "C0--", linewidth=1.8, label="PySR raw")
    axes[0].plot(x, clean, "C1:", linewidth=1.8, label="PySR clean")
    axes[0].set_ylabel(ylabel)
    axes[0].set_title(title)
    axes[0].legend()
    axes[1].axhline(0.0, color="k", linewidth=0.7)
    axes[1].plot(x, error_raw, "C0--", label="raw - target")
    axes[1].plot(x, error_clean, "C1:", label="clean - target")
    axes[1].set_xlabel("geometry index")
    axes[1].set_ylabel("error")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_jkl_elements(
        outdir, n_data, target, raw, clean, metadata):
    hf = hf_rdm2(n_data)
    paths = {}
    error_records = []
    builders = {
        "J": lambda p, q: (p, p, q, q),
        "K": lambda p, q: (p, q, q, p),
        "L": lambda p, q: (p, q, p, q),
    }
    for block in ("J", "K", "L"):
        cumulant_dir = os.path.join(
            outdir, "plots", "cumulant_elements", block
        )
        rdm_dir = os.path.join(outdir, "plots", "rdm_elements", block)
        os.makedirs(cumulant_dir, exist_ok=True)
        os.makedirs(rdm_dir, exist_ok=True)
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
            target_values = target[selected][order]
            raw_values = raw[selected][order]
            clean_values = clean[selected][order]
            indices = builders[block](p, q)
            index_label = "".join(map(str, indices))
            cumulant_path = os.path.join(
                cumulant_dir, f"Delta_{'_'.join(map(str, indices))}.png"
            )
            if block == "L":
                cumulant_title = (
                    rf"$|\Delta_{{{index_label}}}|$ — L magnitude"
                )
                cumulant_ylabel = rf"$|\Delta_{{{index_label}}}|$"
                target_label = "|reference cumulant|"
            else:
                cumulant_title = rf"$\Delta_{{{index_label}}}$ — {block} block"
                cumulant_ylabel = rf"$\Delta_{{{index_label}}}$"
                target_label = "reference cumulant"
            _plot_element_series(
                cumulant_path, x, target_values, raw_values, clean_values,
                cumulant_title, cumulant_ylabel, target_label,
            )

            hf_values = hf[(x,) + indices]
            gamma_target = hf_values + 2.0 * target_values
            gamma_raw = hf_values + 2.0 * raw_values
            gamma_clean = hf_values + 2.0 * clean_values
            rdm_path = os.path.join(
                rdm_dir, f"Gamma_{'_'.join(map(str, indices))}.png"
            )
            if block == "L":
                rdm_title = rf"$|\Gamma_{{{index_label}}}|$ — L magnitude"
                rdm_ylabel = rf"$|\Gamma_{{{index_label}}}|$"
                gamma_target_label = "|reference 2-RDM element|"
            else:
                rdm_title = rf"$\Gamma_{{{index_label}}}$ — {block} block"
                rdm_ylabel = rf"$\Gamma_{{{index_label}}}$"
                gamma_target_label = "reference 2-RDM element"
            _plot_element_series(
                rdm_path, x, gamma_target, gamma_raw, gamma_clean,
                rdm_title, rdm_ylabel, gamma_target_label,
            )
            paths[f"cumulant_{block}_p{p}_q{q}"] = cumulant_path
            paths[f"rdm_{block}_p{p}_q{q}"] = rdm_path
            error_records.append((
                block, p, q,
                float(np.mean(np.abs(raw_values - target_values))),
                float(np.max(np.abs(raw_values - target_values))),
                float(np.mean(np.abs(clean_values - target_values))),
                float(np.max(np.abs(clean_values - target_values))),
            ))

    error_path = os.path.join(outdir, "plots", "element_errors.tsv")
    with open(error_path, "w") as handle:
        handle.write(
            "block\tp\tq\traw_mae\traw_max_abs\t"
            "clean_mae\tclean_max_abs\n"
        )
        for record in error_records:
            handle.write(
                f"{record[0]}\t{record[1]}\t{record[2]}\t"
                + "\t".join(f"{value:.12e}" for value in record[3:])
                + "\n"
            )
    return paths, error_path


def _plot_completed_diagonal_elements(
        outdir, rdm2_fci, gamma_raw, gamma_clean):
    paths = {}
    diagonal_dir = os.path.join(outdir, "plots", "rdm_diagonal_elements")
    os.makedirs(diagonal_dir, exist_ok=True)
    norb = gamma_raw.shape[1]
    x = np.arange(len(gamma_raw))
    for p in range(norb):
        indices = (p, p, p, p)
        path = os.path.join(
            diagonal_dir, f"Gamma_{p}_{p}_{p}_{p}.png"
        )
        _plot_element_series(
            path, x, rdm2_fci[(slice(None),) + indices],
            gamma_raw[(slice(None),) + indices],
            gamma_clean[(slice(None),) + indices],
            rf"$\Gamma_{{{p}{p}{p}{p}}}$ — completed from predicted J",
            rf"$\Gamma_{{{p}{p}{p}{p}}}$", "reference",
        )
        paths[f"diagonal_p{p}"] = path
    return paths


def _plot_magnitude_surrogate_diagnostics(
        outdir, series_by_variant, tolerance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(outdir, "plots", "diagnostics")
    os.makedirs(plot_dir, exist_ok=True)
    labels = {
        "target": ("J/K/|L| target surrogate", "0.35", ":"),
        "raw": ("PySR raw", "C0", "--"),
        "clean": ("PySR clean", "C1", "-."),
    }
    x = np.arange(len(series_by_variant["target"]["trace"]))
    floor = max(10.0 * np.finfo(float).eps, float(tolerance) * 1e-6)

    trace_path = os.path.join(plot_dir, "trace.png")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 6.5))
    axes[0].plot(
        x, series_by_variant["target"]["trace_target"], "k-", lw=2.5,
        label=r"$N(N-1)/2$",
    )
    for name, (label, color, style) in labels.items():
        axes[0].plot(
            x, series_by_variant[name]["trace"], color=color, ls=style,
            lw=1.8, label=label,
        )
        axes[1].plot(
            x, np.maximum(
                series_by_variant[name]["trace_abs_error"], floor
            ), color=color, ls=style, lw=1.8, label=label,
        )
    axes[0].set_ylabel(r"$\sum_{ij}D_{iijj}$")
    axes[0].set_title("Pair-normalized trace (enforced by J completion)")
    axes[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    trace_center = float(np.mean(
        series_by_variant["target"]["trace_target"]
    ))
    trace_values = np.concatenate([
        series_by_variant[name]["trace"] for name in labels
    ])
    if float(np.ptp(trace_values)) < 1e-8 * max(abs(trace_center), 1.0):
        padding = max(1e-8, 1e-6 * max(abs(trace_center), 1.0))
        axes[0].set_ylim(trace_center - padding, trace_center + padding)
    axes[0].legend(fontsize=8)
    axes[1].axhline(tolerance, color="k", ls=":", lw=0.8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("geometry index")
    axes[1].set_ylabel("absolute error")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(trace_path, dpi=220)
    plt.close(fig)

    contraction_path = os.path.join(plot_dir, "contraction.png")
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    for name, (label, color, style) in labels.items():
        axis.plot(
            x, np.maximum(
                series_by_variant[name]["contraction_max_abs_error"], floor
            ), color=color, ls=style, lw=1.8, label=label,
        )
    axis.axhline(tolerance, color="k", ls=":", lw=0.8)
    axis.set_yscale("log")
    axis.set_xlabel("geometry index")
    axis.set_ylabel("maximum contraction error")
    axis.set_title("Contraction (enforced by J completion)")
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(contraction_path, dpi=220)
    plt.close(fig)

    sdp_path = os.path.join(plot_dir, "SDP_feasibility.png")
    rows = (
        ("L_magnitude_minimum", r"$\min \widehat{|L|}_{pq}$"),
        ("P_min_eigenvalue", r"$\lambda_{min}(P)$"),
        ("J_min_element", r"$\min J_{pq}$"),
        ("JK_sector_min_eigenvalue", r"$\lambda_{min}(JK)$"),
        ("absolute_L_min_eigenvalue", r"$\lambda_{min}(|L|)$"),
        (
            "absolute_L_pairwise_bound_max_violation",
            r"$\max(|L_{pq}|^2-L_{pp}L_{qq})$",
        ),
    )
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(8.0, 13.0))
    for axis, (key, ylabel) in zip(axes, rows):
        axis.axhline(0.0, color="k", lw=0.8)
        threshold = (
            tolerance
            if key == "absolute_L_pairwise_bound_max_violation"
            else -tolerance
        )
        axis.axhline(threshold, color="0.65", ls=":", lw=0.8)
        for name, (label, color, style) in labels.items():
            axis.plot(
                x, series_by_variant[name][key], color=color, ls=style,
                lw=1.7, label=label,
            )
        axis.set_yscale(
            "symlog", linthresh=max(float(tolerance) * 1e-3, 1e-14)
        )
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=7)
    axes[0].set_title(
        "Candidate SDP diagnostics; phase feasibility requires predicted |L|>=0"
    )
    axes[-1].set_xlabel("geometry index")
    fig.tight_layout()
    fig.savefig(sdp_path, dpi=220)
    plt.close(fig)

    diagnostic_path = os.path.join(plot_dir, "diagnostics.tsv")
    keys = (
        "trace_abs_error", "contraction_max_abs_error",
        "P_min_eigenvalue", "P_max_antihermiticity", "J_min_element",
        "JK_sector_min_eigenvalue", "L_magnitude_minimum",
        "L_magnitude_negative_count", "absolute_L_min_eigenvalue",
        "absolute_L_pairwise_bound_max_violation",
    )
    with open(diagnostic_path, "w") as handle:
        columns = ["geometry"] + [
            f"{variant}_{key}" for variant in ("target", "raw", "clean")
            for key in keys
        ]
        handle.write("\t".join(columns) + "\n")
        for geometry in range(len(x)):
            values = [str(geometry)]
            for variant in ("target", "raw", "clean"):
                values.extend(
                    f"{series_by_variant[variant][key][geometry]:.12e}"
                    for key in keys
                )
            handle.write("\t".join(values) + "\n")
    return {
        "trace": trace_path,
        "contraction": contraction_path,
        "SDP_feasibility": sdp_path,
        "diagnostics_table": diagnostic_path,
    }


def run_jkl_delta_cumulant_discovery(
        molecule=None, basis=None, weighting=None, backend=None,
        model_selection=None, early_stop_loss=None, make_plots=True):
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=basis, backend=backend
    )
    electron_count, electron_counts = infer_constant_electron_count(n_data)
    X, signed_target, names, metadata = build_jkl_delta_dataset(
        n_data, rdm2_no_data
    )
    y = _absolute_l_regression_target(
        signed_target, metadata["selector"]
    )
    if names != list(FEATURE_NAMES):
        raise AssertionError("J/K/L delta feature schema changed unexpectedly")

    weighting_mode = str(
        getattr(cfg, "JKL_DELTA_WEIGHTING", "pair_context_relative_l2")
        if weighting is None else weighting
    ).strip().lower()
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
        TEMPLATE, molecule=molecule, basis=basis, backend=backend
    )
    manifest_path = os.path.join(calculation_dir, "calculation_dataset.json")
    manifest_snapshot = None
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest_snapshot = json.load(handle)
    input_fingerprints = {
        "algorithm": "sha256",
        "reference_occupations_and_2RDM": _sha256_arrays(
            n_data, rdm2_no_data
        ),
        "training_features_and_target": _sha256_arrays(X, y),
    }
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
    if model_selection is not None:
        model_selection = str(model_selection).strip().lower()
        if model_selection not in {"accuracy", "best", "score"}:
            raise ValueError(
                "model_selection must be 'accuracy', 'best', or 'score'"
            )
        pysr_settings["model_selection"] = model_selection
        settings_overrides["model_selection"] = model_selection
    if early_stop_loss is not None:
        if (isinstance(early_stop_loss, (bool, np.bool_)) or
                not np.isfinite(early_stop_loss) or
                float(early_stop_loss) <= 0.0):
            raise ValueError("early_stop_loss must be finite and > 0")
        condition = (
            "f(loss, complexity) = (loss < "
            f"{float(early_stop_loss):.17g})"
        )
        pysr_settings["early_stop_condition"] = condition
        settings_overrides["early_stop_condition"] = condition

    started_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "schema_version": 3,
        "experiment": "joint_offdiagonal_JK_and_absolute_L_with_deltas",
        "routing": {
            "policy": "unrestricted scalar PySR; no masks supplied",
            "masks": None,
        },
        "status": "running",
        "dataset": get_calculation_name(TEMPLATE, molecule=molecule),
        "geometry_mode": molecule,
        "basis": basis,
        "data_backend": (
            getattr(cfg, "DATA_BACKEND", "pyscf_fci")
            if backend is None else str(backend)
        ),
        "calculation_manifest_snapshot": manifest_snapshot,
        "input_fingerprints": input_fingerprints,
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation/2",
        "target_policy": {
            "J": "signed reference cumulant Delta_ppqq",
            "K": "signed reference cumulant Delta_pqqp",
            "L": "absolute reference cumulant magnitude |Delta_pqpq|",
            "model_prediction_postprocessing": (
                "none; negative predicted L magnitudes remain errors"
            ),
        },
        "domain": (
            "off-diagonal J/K/L rows in both orientations for every p<q pair"
        ),
        "outside_domain_policy": (
            "the shared diagonal is completed from J only for trace and SDP "
            "diagnostics; no signed L, energy, or beyond-JKL prediction is "
            "constructed"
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
        "removed_sign_descriptors": ["sgn", "c_p", "c_q"],
        "delta_signatures": metadata["delta_signatures"],
        "equivalent_slot_max_abs_error": metadata[
            "equivalent_slot_max_abs_error"
        ],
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
        "expression": None,
        "partial_expression": None,
        "physical_outputs": {
            "signed_L": "deferred_until_a_phase_rule_is_defined",
            "energy": "not_computed_without_signed_L",
            "full_signed_2RDM": "not_constructed",
            "diagnostics": (
                "trace/contraction from J completion and factorized-phase "
                "SDP feasibility of the J/K/|L| magnitude surrogate"
            ),
        },
        "plots": {},
    }
    _write_results(outdir, payload)

    print(f"J/K/|L| delta discovery for {molecule}")
    print(f"  geometries: {len(n_data)} (all used for training)")
    print(f"  orbitals: {norb}; rows: {len(y)}")
    print(f"  features: {', '.join(names)}")
    print(f"  objective: {weighting_mode}")
    print("  target: signed J, signed K, absolute L magnitude")
    print("  supplied block labels/masks: none")
    print("  supplied sign/same_pair/MI descriptors: none")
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
                "L_magnitude_nonnegativity": _l_magnitude_nonnegativity(
                    raw_prediction, metadata["selector"]
                ),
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
                "L_magnitude_nonnegativity": _l_magnitude_nonnegativity(
                    clean_prediction, metadata["selector"]
                ),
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
            "clean_constant_snap_tolerance": snap_tolerance,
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
        prediction_path = os.path.join(
            outdir, "jkl_absolute_L_predictions.npz"
        )
        prediction_temporary = f"{prediction_path}.tmp.npz"
        np.savez(
            prediction_temporary,
            target_training_JK_absolute_L=y,
            target_FCI_signed=signed_target,
            target_reference_signed=signed_target,
            raw=raw_prediction,
            clean=clean_prediction,
            geometry_index=metadata["geometry_index"],
            pair=metadata["pair"],
            selector=metadata["selector"],
            tensor_index=metadata["tensor_index"],
        )
        os.replace(prediction_temporary, prediction_path)
        payload["prediction_artifact"] = prediction_path
        signed_target_independent, signed_target_symmetric = _block_matrices(
            signed_target, metadata, len(n_data), norb
        )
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
        matrix_path = os.path.join(
            outdir, "jkl_absolute_L_block_matrices.npz"
        )
        matrix_temporary = f"{matrix_path}.tmp.npz"
        matrix_arrays = {}
        for block in ("J", "K", "L"):
            matrix_arrays[f"target_FCI_signed_{block}"] = (
                signed_target_symmetric[block]
            )
            matrix_arrays[f"target_reference_signed_{block}"] = (
                signed_target_symmetric[block]
            )
            matrix_arrays[f"target_training_{block}"] = (
                target_symmetric[block]
            )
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
            "off-diagonal signed J/K and |L| values only; diagonals are NaN; "
            "signed reference targets are retained separately for provenance; "
            "independent orientations, canonical p<q-copy predictions, and "
            "p/q-averaged predictions are saved separately"
        )
        gamma_target_surrogate = _assemble_jkl_magnitude_surrogate_gamma(
            n_data, target_canonical
        )
        gamma_raw_surrogate = _assemble_jkl_magnitude_surrogate_gamma(
            n_data, raw_canonical
        )
        gamma_clean_surrogate = _assemble_jkl_magnitude_surrogate_gamma(
            n_data, clean_canonical
        )
        gamma_path = os.path.join(
            outdir, "jkl_absolute_L_magnitude_surrogate_gamma.npz"
        )
        gamma_temporary = f"{gamma_path}.tmp.npz"
        np.savez(
            gamma_temporary,
            Gamma_target_JK_absolute_L_surrogate=gamma_target_surrogate,
            Gamma_pysr_raw_JK_absolute_L_surrogate=gamma_raw_surrogate,
            Gamma_pysr_clean_JK_absolute_L_surrogate=gamma_clean_surrogate,
        )
        os.replace(gamma_temporary, gamma_path)
        payload["magnitude_surrogate_gamma_artifact"] = gamma_path
        payload["magnitude_surrogate_gamma_policy"] = {
            "reference": "Gamma0=hf_rdm2(spin-summed occupations)",
            "offdiagonal": (
                "evaluate canonical p<q rows and copy them to symmetry-"
                "equivalent J/K/|L| slots in Gamma=Gamma0+2*Delta"
            ),
            "diagonal": (
                "D_pppp=(N-1)*n_p-sum_(q!=p)D_ppqq, with D=Gamma/2"
            ),
            "beyond_JKL_cumulant": "zero",
            "fci_copy_into_pysr_tensor": False,
            "physical_status": (
                "magnitude surrogate only; not a signed 2-RDM and not used "
                "for energy"
            ),
        }
        positivity_tolerance = float(getattr(cfg, "RDM2_SDP_TOL", 1e-8))
        diagnostic_series = {
            "target": _magnitude_surrogate_diagnostic_series(
                gamma_target_surrogate, n_data, positivity_tolerance
            ),
            "raw": _magnitude_surrogate_diagnostic_series(
                gamma_raw_surrogate, n_data, positivity_tolerance
            ),
            "clean": _magnitude_surrogate_diagnostic_series(
                gamma_clean_surrogate, n_data, positivity_tolerance
            ),
        }
        payload["magnitude_surrogate_diagnostics"] = {
            variant: _magnitude_surrogate_diagnostic_summary(
                series, positivity_tolerance
            )
            for variant, series in diagnostic_series.items()
        }
        if make_plots:
            element_plots, element_errors = _plot_jkl_elements(
                outdir, n_data, y, raw_prediction, clean_prediction, metadata
            )
            payload["plots"].update(element_plots)
            payload["element_error_table"] = element_errors
            payload["plots"].update(_plot_completed_diagonal_elements(
                outdir, rdm2_no_data, gamma_raw_surrogate,
                gamma_clean_surrogate,
            ))
            payload["plots"].update(_plot_magnitude_surrogate_diagnostics(
                outdir, diagnostic_series, positivity_tolerance
            ))
        payload["signed_target_canonical_artifact_policy"] = (
            "signed reference J/K/L matrices are saved only as provenance and "
            "are never used to restore signs to PySR |L| predictions"
        )
        payload["physical_outputs"]["energy"] = (
            "not_computed: |L| has no learned sign prescription"
        )
        payload["physical_outputs"]["full_signed_P_SDP"] = (
            "not_computed; reported SDP result is factorized-phase "
            "feasibility of the magnitude surrogate"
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
