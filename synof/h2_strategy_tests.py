"""Fast symbolic-regression strategy tests for the exact H2 cumulant law.

These experiments are isolated from the production block-regression pipeline.
They compare progressively stronger physical structure while using the same
pair-normalized cumulant target and the same out-of-distribution oracle.
"""

import hashlib
import json
import os
import time

import numpy as np

from synof import config as cfg
from synof.index_discovery import (
    INDEXED_CUMULANT_FEATURE_NAMES,
    KRONECKER_FEATURE_NAMES,
    SELECTOR_NAMES,
    _balanced_class_weights,
    _continuous_expression_metrics,
    _kronecker_features,
    _selector_targets,
    build_indexed_h2_cumulant_dataset,
    evaluate_index_expression,
)
from synof.regression import _snap_equation, load_regression_data
from synof.template import TEMPLATE
from synof.utils import (
    get_calculation_directory,
    get_calculation_name,
    normalize_basis_name,
)


STRATEGIES = (
    "channels",
    "pooled_masks",
    "pair_invariant",
    "template",
    "flat_deltas",
)
CLASS_ORDER = ("J", "K", "L", "other")
CANONICAL_MASKS = {
    "J": "d_ij*d_kl*(1-d_ik)",
    "K": "d_il*d_jk*(1-d_ij)",
    "L": "d_ik*d_jl*(1-d_ij)",
}
AMPLITUDE_REFERENCES = {
    "J": "-2*n_p*n_q",
    "K": "n_p*n_q",
    "L": "sqrt(n_p*n_q)",
}
FULL_REFERENCE = (
    "n_p*n_q*(d_il*d_jk*(1-d_ij)-2*d_ij*d_kl*(1-d_ik))"
    "+sgn*sqrt(n_p*n_q)*d_ik*d_jl*(1-d_ij)"
)
SEARCH_PROTOCOLS = {
    "channels": {
        "structure": "three independent occupation amplitudes; fixed masks",
        "binary_operators": ["*"],
        "maxsize": 9,
        "niterations_per_channel": 120,
        "populations": 16,
        "timeout_seconds_per_channel": 20,
    },
    "pooled_masks": {
        "structure": "one tree over n_p,n_q and three signed masks",
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sqrt"],
        "maxsize": 30,
        "niterations": 350,
        "populations": 20,
        "timeout_seconds": 60,
    },
    "pair_invariant": {
        "structure": "one tree over z=n_p*n_q and three signed masks",
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sqrt"],
        "maxsize": 20,
        "niterations": 200,
        "populations": 20,
        "timeout_seconds": 40,
    },
    "template": {
        "structure": "one fixed-gate template with three occupation leaves",
        "binary_operators": ["*"],
        "unary_operators": ["sqrt"],
        "maxsize": 18,
        "maxdepth": 6,
        "niterations": 300,
        "populations": 24,
        "timeout_seconds": 60,
    },
    "flat_deltas": {
        "structure": "one tree over n_p,n_q,sgn and six primitive deltas",
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sqrt"],
        "maxsize": 42,
        "niterations": 350,
        "populations": 24,
        "timeout_seconds": 60,
    },
}

# One representative of each consistent equality partition of four indices.
TOPOLOGY_PATTERNS = (
    (0, 0, 1, 1),  # J
    (0, 1, 1, 0),  # K
    (0, 1, 0, 1),  # L
    (0, 0, 0, 1),
    (0, 0, 1, 0),
    (0, 1, 0, 0),
    (1, 0, 0, 0),
    (0, 0, 1, 2),
    (0, 1, 0, 2),
    (0, 1, 2, 0),
    (0, 1, 1, 2),
    (0, 1, 2, 1),
    (0, 1, 2, 2),
    (0, 1, 2, 3),
)
ALL_EQUAL_GUARD = (0, 0, 0, 0)


def _selector_labels(indices):
    targets = _selector_targets(np.asarray(indices, dtype=int))
    labels = np.full(len(targets), "other", dtype="<U12")
    for col, selector in enumerate(SELECTOR_NAMES):
        labels[targets[:, col] > 0.5] = selector
    return labels, targets


def build_transfer_validation_oracle():
    """Return a common occupation/sign/topology transfer test.

    The occupation pairs lie off the H2 constraint n_p+n_q=1. The topology
    tuples include every equality partition, including seven patterns that
    cannot occur with only two orbital labels.
    """
    values = np.arange(1, 14, 2, dtype=float) / 16.0
    occupation_pairs = np.asarray([
        (n_p, n_q)
        for n_p in values
        for n_q in values
        if n_p + n_q <= 15.0 / 16.0
    ])
    occupation_signs = np.asarray([
        (n_p, n_q, sgn)
        for n_p, n_q in occupation_pairs
        for sgn in (-1.0, 1.0)
    ])
    indices = np.asarray(TOPOLOGY_PATTERNS, dtype=int)
    deltas = _kronecker_features(indices)
    labels, masks = _selector_labels(indices)

    rows, targets, row_labels, row_patterns = [], [], [], []
    for n_p, n_q, sgn in occupation_signs:
        amplitudes = np.asarray([
            -2.0 * n_p * n_q,
            n_p * n_q,
            sgn * np.sqrt(n_p * n_q),
        ])
        for pattern_index, delta_row in enumerate(deltas):
            rows.append([
                n_p, n_q, 1.0 - n_p, 1.0 - n_q, sgn, *delta_row
            ])
            targets.append(float(masks[pattern_index] @ amplitudes))
            row_labels.append(labels[pattern_index])
            row_patterns.append(pattern_index)

    guard_delta = _kronecker_features(
        np.asarray([ALL_EQUAL_GUARD], dtype=int)
    )[0]
    guard_rows = np.asarray([
        [n_p, n_q, 1.0 - n_p, 1.0 - n_q, sgn, *guard_delta]
        for n_p, n_q, sgn in occupation_signs
    ])
    return {
        "occupation_pairs": occupation_pairs,
        "occupation_signs": occupation_signs,
        "indices": indices,
        "deltas": deltas,
        "index_labels": labels,
        "masks": masks,
        "X": np.asarray(rows, dtype=float),
        "y": np.asarray(targets, dtype=float),
        "labels": np.asarray(row_labels, dtype=str),
        "pattern_index": np.asarray(row_patterns, dtype=int),
        "guard_X": guard_rows,
        "guard_y": np.zeros(len(guard_rows), dtype=float),
        "feature_names": list(INDEXED_CUMULANT_FEATURE_NAMES),
    }


def _unique_h2_topology_rows(metadata):
    """Keep one tensor representative per distinct H2 delta pattern."""
    geometry = metadata["geometry_index"]
    tensors = metadata["tensor_index"]
    deltas = _kronecker_features(tensors)
    seen, keep_patterns = set(), []
    for row, delta in enumerate(deltas):
        key = tuple(int(value) for value in delta)
        if key not in seen:
            seen.add(key)
            keep_patterns.append(tuple(int(value) for value in tensors[row]))
    keep = np.zeros(len(geometry), dtype=bool)
    for pattern in keep_patterns:
        keep |= np.all(tensors == pattern, axis=1)
    return np.flatnonzero(keep)


def _class_max_errors(expression, X, y, names, labels):
    return {
        label: _continuous_expression_metrics(
            expression, X[labels == label], y[labels == label], names
        )
        for label in CLASS_ORDER
        if np.any(labels == label)
    }


def _model_run_directory(model):
    output_directory = getattr(model, "output_directory_", None)
    run_id = getattr(model, "run_id_", None)
    if output_directory is None or run_id is None:
        return None
    return os.path.join(str(output_directory), str(run_id))


def _best_model_equations(model, template=False):
    row = model.get_best()
    native = str(row["equation"])
    if template:
        clean_parts = []
        for assignment in native.split(";"):
            name, expression = assignment.split("=", 1)
            expression = expression.replace("#1", "n_p").replace("#2", "n_q")
            clean_parts.append(
                f"{name.strip()}(n_p,n_q) = {_snap_equation(expression.strip())}"
            )
        return native, "; ".join(clean_parts), float(row["loss"])
    raw = str(row["sympy_format"] if "sympy_format" in row else native)
    return raw, _snap_equation(raw), float(row["loss"])


def _fast_pysr_fit(
        X, y, names, outdir, seed, *, binary_operators,
        unary_operators, maxsize, niterations, populations,
        timeout_seconds, weights=None, expression_spec=None, maxdepth=20):
    """Run one deliberately short, deterministic H2 search."""
    from pysr import PySRRegressor

    kwargs = {
        "model_selection": "accuracy",
        "elementwise_loss": "L2DistLoss()",
        "progress": False,
        "verbosity": 0,
        "update": False,
        "denoise": False,
        "select_k_features": None,
        "precision": 64,
        "binary_operators": list(binary_operators),
        "unary_operators": list(unary_operators),
        "maxsize": int(maxsize),
        "maxdepth": int(maxdepth),
        "populations": int(populations),
        "population_size": 30,
        "niterations": int(niterations),
        "timeout_in_seconds": int(timeout_seconds),
        "early_stop_condition": "f(loss, complexity) = (loss < 1e-14)",
        "warmup_maxsize_by": 0.0,
        "random_state": int(seed),
        "parallelism": "serial",
        "deterministic": True,
        "output_directory": os.fspath(outdir),
    }
    if "sqrt" in unary_operators:
        kwargs["constraints"] = {"sqrt": 3}
        kwargs["nested_constraints"] = {"sqrt": {"sqrt": 0}}
    if expression_spec is not None:
        kwargs["expression_spec"] = expression_spec
    model = PySRRegressor(**kwargs)
    started = time.perf_counter()
    fit_kwargs = {"variable_names": list(names)}
    if weights is not None:
        fit_kwargs["weights"] = np.asarray(weights, dtype=float)
    model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float), **fit_kwargs)
    elapsed = time.perf_counter() - started
    return model, float(elapsed)


def _fit_record(model, elapsed, X, y, names, template=False):
    raw, clean, search_loss = _best_model_equations(model, template=template)
    if template:
        predictions = np.asarray(model.predict(X), dtype=float)
        metrics = {
            "mae": float(np.mean(np.abs(predictions - y))),
            "rmse": float(np.sqrt(np.mean((predictions - y) ** 2))),
            "max_abs_error": float(np.max(np.abs(predictions - y))),
            "evaluation_error": None,
        }
    else:
        metrics = _continuous_expression_metrics(clean, X, y, names)
    return {
        "raw": raw,
        "clean": clean,
        "search_loss": search_loss,
        "training_metrics": metrics,
        "elapsed_seconds": elapsed,
        "pysr_run_directory": _model_run_directory(model),
    }


def _actual_class_amplitudes(X, y, metadata, rows):
    """Return one target per geometry for each J/K/L channel."""
    amplitudes = {}
    for selector in SELECTOR_NAMES:
        selected = rows[metadata["selector"][rows] == selector]
        geometries = metadata["geometry_index"][selected]
        first = np.unique(geometries, return_index=True)[1]
        chosen = selected[first]
        target = y[chosen]
        if selector == "L":
            # Search the positive transfer magnitude; the known orbital phase
            # descriptor remains outside the learned amplitude.
            target = target / X[chosen, 4]
        amplitudes[selector] = (X[chosen, :2], target)
    return amplitudes


def _compose_channel_expression(expressions, masks=None):
    if masks is None:
        masks = CANONICAL_MASKS
    return (
        f"({masks['J']})*({expressions['J']})"
        f"+({masks['K']})*({expressions['K']})"
        f"+sgn*({masks['L']})*({expressions['L']})"
    )


def _run_channels(
        X, y, metadata, rows, oracle, outdir, seed, masks=None):
    if masks is None:
        masks = CANONICAL_MASKS
    amplitudes = _actual_class_amplitudes(X, y, metadata, rows)
    records, expressions = {}, {}
    validation_X = oracle["occupation_pairs"]
    for selector in SELECTOR_NAMES:
        X_fit, y_fit = amplitudes[selector]
        unary = ["sqrt"] if selector == "L" else []
        model, elapsed = _fast_pysr_fit(
            X_fit, y_fit, ["n_p", "n_q"],
            os.path.join(outdir, "channels", selector), seed,
            binary_operators=["*"], unary_operators=unary,
            maxsize=9, niterations=120, populations=16,
            timeout_seconds=20,
        )
        record = _fit_record(
            model, elapsed, X_fit, y_fit, ["n_p", "n_q"]
        )
        expected = evaluate_index_expression(
            AMPLITUDE_REFERENCES[selector], validation_X, ["n_p", "n_q"]
        )
        record["transfer_metrics"] = _continuous_expression_metrics(
            record["clean"], validation_X, expected, ["n_p", "n_q"]
        )
        records[selector] = record
        expressions[selector] = record["clean"]

    composed = _compose_channel_expression(expressions, masks=masks)
    full_metrics = _continuous_expression_metrics(
        composed, oracle["X"], oracle["y"], oracle["feature_names"]
    )
    class_metrics = _class_max_errors(
        composed, oracle["X"], oracle["y"], oracle["feature_names"],
        oracle["labels"],
    )
    return {
        "status": "complete",
        "description": "three occupation-only amplitudes with fixed delta gates",
        "frozen_masks": dict(masks),
        "channels": records,
        "composed_expression": composed,
        "transfer_metrics": full_metrics,
        "transfer_by_class": class_metrics,
        "analytical_success": full_metrics["max_abs_error"] <= 1e-10,
        "elapsed_seconds": float(sum(r["elapsed_seconds"] for r in records.values())),
    }


def _pooled_mask_dataset(X, y, metadata, rows, pair_invariant=False):
    blocks, targets, labels = [], [], []
    for selector in CLASS_ORDER:
        selected = rows[metadata["selector"][rows] == selector]
        geometries = metadata["geometry_index"][selected]
        first = np.unique(geometries, return_index=True)[1]
        chosen = selected[first]
        masks = np.zeros((len(chosen), 3), dtype=float)
        if selector in SELECTOR_NAMES:
            masks[:, SELECTOR_NAMES.index(selector)] = 1.0
        for sign in (-1.0, 1.0):
            target = y[chosen].copy()
            if selector == "L":
                actual_sign = X[chosen, 4]
                if np.any(actual_sign == 0.0):
                    raise ValueError("L-channel phase descriptor cannot be zero")
                target *= sign / actual_sign
            signed_L = sign * masks[:, 2]
            if pair_invariant:
                features = np.column_stack((
                    X[chosen, 0] * X[chosen, 1],
                    masks[:, 0], masks[:, 1], signed_L,
                ))
            else:
                features = np.column_stack((
                    X[chosen, 0], X[chosen, 1],
                    masks[:, 0], masks[:, 1], signed_L,
                ))
            blocks.append(features)
            targets.append(target)
            labels.extend([selector] * len(chosen))
    names = (
        ["z", "m_J", "m_K", "s_m_L"]
        if pair_invariant
        else ["n_p", "n_q", "m_J", "m_K", "s_m_L"]
    )
    return np.vstack(blocks), np.concatenate(targets), names, np.asarray(labels)


def _pooled_mask_validation(oracle, pair_invariant=False):
    blocks, targets, labels = [], [], []
    for n_p, n_q, sgn in oracle["occupation_signs"]:
        for class_index, selector in enumerate(CLASS_ORDER):
            masks = np.zeros(3, dtype=float)
            if selector in SELECTOR_NAMES:
                masks[SELECTOR_NAMES.index(selector)] = 1.0
            if pair_invariant:
                blocks.append([
                    n_p * n_q, masks[0], masks[1], sgn * masks[2]
                ])
            else:
                blocks.append([
                    n_p, n_q, masks[0], masks[1], sgn * masks[2]
                ])
            amplitudes = np.asarray([
                -2.0 * n_p * n_q,
                n_p * n_q,
                sgn * np.sqrt(n_p * n_q),
            ])
            targets.append(float(masks @ amplitudes))
            labels.append(selector)
    return np.asarray(blocks), np.asarray(targets), np.asarray(labels)


def _run_pooled_masks(
        X, y, metadata, rows, oracle, outdir, seed, pair_invariant=False):
    X_fit, y_fit, names, labels = _pooled_mask_dataset(
        X, y, metadata, rows, pair_invariant=pair_invariant
    )
    strategy = "pair_invariant" if pair_invariant else "pooled_masks"
    model, elapsed = _fast_pysr_fit(
        X_fit, y_fit, names, os.path.join(outdir, strategy), seed,
        binary_operators=["+", "-", "*"], unary_operators=["sqrt"],
        maxsize=20 if pair_invariant else 30,
        niterations=200 if pair_invariant else 350,
        populations=20, timeout_seconds=40 if pair_invariant else 60,
        weights=_balanced_class_weights(labels),
    )
    record = _fit_record(model, elapsed, X_fit, y_fit, names)
    X_test, y_test, test_labels = _pooled_mask_validation(
        oracle, pair_invariant=pair_invariant
    )
    record["transfer_metrics"] = _continuous_expression_metrics(
        record["clean"], X_test, y_test, names
    )
    record["transfer_by_class"] = _class_max_errors(
        record["clean"], X_test, y_test, names, test_labels
    )
    record["status"] = "complete"
    record["description"] = (
        "one pooled law using z=n_p*n_q and signed fixed masks"
        if pair_invariant
        else "one pooled law using occupations and signed fixed masks"
    )
    record["analytical_success"] = (
        record["transfer_metrics"]["max_abs_error"] <= 1e-10
    )
    return record


def _phase_augmented_flat_dataset(X, y, metadata, rows):
    selected = X[rows][:, [0, 1, 4, 5, 6, 7, 8, 9, 10]]
    targets = y[rows]
    labels = metadata["selector"][rows]
    l_rows = labels == "L"
    actual_sign = selected[:, 2]
    if np.any(actual_sign[l_rows] == 0.0):
        raise ValueError("L-channel phase descriptor cannot be zero")
    blocks, augmented_targets = [], []
    for desired_sign in (-1.0, 1.0):
        block = selected.copy()
        block[:, 2] = desired_sign
        target = targets.copy()
        target[l_rows] *= desired_sign / actual_sign[l_rows]
        blocks.append(block)
        augmented_targets.append(target)
    return (
        np.vstack(blocks),
        np.concatenate(augmented_targets),
        np.concatenate((labels, labels)),
    )


def _flat_feature_subset(full_X):
    return full_X[:, [0, 1, 4, 5, 6, 7, 8, 9, 10]]


def _run_flat_deltas(X, y, metadata, rows, oracle, outdir, seed):
    names = ["n_p", "n_q", "sgn", *KRONECKER_FEATURE_NAMES]
    X_fit, y_fit, labels = _phase_augmented_flat_dataset(
        X, y, metadata, rows
    )
    model, elapsed = _fast_pysr_fit(
        X_fit, y_fit, names, os.path.join(outdir, "flat_deltas"), seed,
        binary_operators=["+", "-", "*"], unary_operators=["sqrt"],
        maxsize=42, niterations=350, populations=24,
        timeout_seconds=60, weights=_balanced_class_weights(labels),
    )
    record = _fit_record(model, elapsed, X_fit, y_fit, names)
    X_test = _flat_feature_subset(oracle["X"])
    record["transfer_metrics"] = _continuous_expression_metrics(
        record["clean"], X_test, oracle["y"], names
    )
    record["transfer_by_class"] = _class_max_errors(
        record["clean"], X_test, oracle["y"], names, oracle["labels"]
    )
    guard_X = _flat_feature_subset(oracle["guard_X"])
    record["diagonal_guard_metrics"] = _continuous_expression_metrics(
        record["clean"], guard_X, oracle["guard_y"], names
    )
    record["status"] = "complete"
    record["description"] = (
        "one unrestricted law with n_p,n_q,sgn and six primitive deltas; "
        "phase-covariance augmented"
    )
    record["analytical_success"] = (
        record["transfer_metrics"]["max_abs_error"] <= 1e-10
        and record["diagonal_guard_metrics"]["max_abs_error"] <= 1e-10
    )
    return record


def _run_template(
        X, y, metadata, rows, oracle, outdir, seed, masks=None):
    from pysr import TemplateExpressionSpec

    if masks is None:
        masks = CANONICAL_MASKS
    names = list(INDEXED_CUMULANT_FEATURE_NAMES)
    spec = TemplateExpressionSpec(
        expressions=["fJ", "fK", "fL"],
        variable_names=names,
        combine=(
            f"({masks['J']})*fJ(n_p,n_q)"
            f"+({masks['K']})*fK(n_p,n_q)"
            f"+({masks['L']})*sgn*fL(n_p,n_q)"
        ),
    )
    model, elapsed = _fast_pysr_fit(
        X[rows], y[rows], names, os.path.join(outdir, "template"), seed,
        binary_operators=["*"], unary_operators=["sqrt"],
        maxsize=18, maxdepth=6, niterations=300, populations=24,
        timeout_seconds=60, expression_spec=spec,
    )
    record = _fit_record(
        model, elapsed, X[rows], y[rows], names, template=True
    )
    predictions = np.asarray(model.predict(oracle["X"]), dtype=float)
    error = predictions - oracle["y"]
    record["transfer_metrics"] = {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "evaluation_error": None,
    }
    class_metrics = {}
    for label in CLASS_ORDER:
        selected = oracle["labels"] == label
        class_error = error[selected]
        class_metrics[label] = {
            "mae": float(np.mean(np.abs(class_error))),
            "rmse": float(np.sqrt(np.mean(class_error * class_error))),
            "max_abs_error": float(np.max(np.abs(class_error))),
            "evaluation_error": None,
        }
    record["transfer_by_class"] = class_metrics
    guard_predictions = np.asarray(model.predict(oracle["guard_X"]), dtype=float)
    record["diagonal_guard_max_abs"] = float(np.max(np.abs(guard_predictions)))
    record["status"] = "complete"
    record["description"] = (
        "one template search with fixed delta gates and three occupation-only leaves"
    )
    record["frozen_masks"] = dict(masks)
    record["analytical_success"] = (
        record["transfer_metrics"]["max_abs_error"] <= 1e-10
        and record["diagonal_guard_max_abs"] <= 1e-10
    )
    record["export_note"] = (
        "PySR 1.5 TemplateExpressionSpec supports numeric prediction but not "
        "ordinary SymPy/LaTeX export; the native template equation is saved."
    )
    return record


def _write_results(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "strategy_results.json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    return path


def _strategy_data_fingerprint(n_data, rdm2_no_data):
    """Identify the exact arrays used by a resumable strategy comparison."""
    digest = hashlib.sha256()
    for array in (n_data, rdm2_no_data):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _compatible_previous_results(
        outdir, dataset, seed, basis=None, data_fingerprint=None):
    """Load results from earlier one-strategy invocations of this experiment."""
    path = os.path.join(outdir, "strategy_results.json")
    if not os.path.isfile(path):
        return {}, []
    try:
        with open(path) as fh:
            previous = json.load(fh)
    except (OSError, ValueError):
        return {}, []
    if (
        previous.get("schema_version") != 1
        or previous.get("dataset") != dataset
        or previous.get("seed") != int(seed)
    ):
        return {}, []
    if (
        basis is not None
        and previous.get("basis_normalized") != normalize_basis_name(basis)
    ):
        return {}, []
    if (
        data_fingerprint is not None
        and previous.get("data_fingerprint_sha256") != data_fingerprint
    ):
        return {}, []
    return (
        dict(previous.get("results", {})),
        list(previous.get("strategies_requested", [])),
    )


def run_h2_strategy_tests(molecule=None, strategies=STRATEGIES, seed=0):
    """Run selected short H2 SR strategies and save a comparable report."""
    if molecule is None:
        molecule = cfg.MOLECULE
    strategies = tuple(strategies)
    unknown = sorted(set(strategies) - set(STRATEGIES))
    if unknown:
        raise ValueError(f"unknown H2 strategy or strategies: {unknown}")

    n_data, rdm2_no_data, norb = load_regression_data(molecule=molecule)
    if norb != 2:
        raise ValueError(
            "H2 strategy tests require exactly two orbitals; set "
            "MOLECULE='H2' or pass molecule='H2'"
        )
    X, y, names, metadata = build_indexed_h2_cumulant_dataset(
        n_data, rdm2_no_data
    )
    if names != list(INDEXED_CUMULANT_FEATURE_NAMES):
        raise AssertionError("unexpected indexed-cumulant feature order")
    rows = _unique_h2_topology_rows(metadata)
    oracle = build_transfer_validation_oracle()
    data_fingerprint = _strategy_data_fingerprint(n_data, rdm2_no_data)
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    outdir = os.path.join(
        get_calculation_directory(
            TEMPLATE, molecule=molecule, basis=cfg.BASIS
        ),
        "index_discovery", "h2_strategy_tests",
    )
    previous_results, previous_requests = _compatible_previous_results(
        outdir, dataset, seed, basis=cfg.BASIS,
        data_fingerprint=data_fingerprint,
    )
    cumulative_requests = list(dict.fromkeys(
        [*previous_requests, *strategies]
    ))
    payload = {
        "schema_version": 1,
        "experiment": "fast_H2_symbolic_regression_strategy_comparison",
        "dataset": dataset,
        "geometry_mode": molecule,
        "basis": str(cfg.BASIS),
        "basis_normalized": normalize_basis_name(cfg.BASIS),
        "data_fingerprint_sha256": data_fingerprint,
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation_spin_summed/2",
        "p_equals_q_policy": "all-equal physical diagonal elements are skipped",
        "training_geometries": int(len(n_data)),
        "training_rows_after_symmetry_deduplication": int(len(rows)),
        "strategies_requested": cumulative_requests,
        "last_strategies_requested": list(strategies),
        "seed": int(seed),
        "search_protocols": SEARCH_PROTOCOLS,
        "exact_references_not_used_as_regression_targets": {
            "masks": CANONICAL_MASKS,
            "amplitudes": AMPLITUDE_REFERENCES,
            "full": FULL_REFERENCE,
        },
        "transfer_oracle": {
            "occupation_pairs": int(len(oracle["occupation_pairs"])),
            "occupation_sign_points": int(len(oracle["occupation_signs"])),
            "consistent_non_diagonal_topologies": int(len(oracle["indices"])),
            "rows": int(len(oracle["X"])),
            "success_tolerance": 1e-10,
        },
        "results": previous_results,
    }
    _write_results(outdir, payload)

    runners = {
        "channels": lambda: _run_channels(
            X, y, metadata, rows, oracle, outdir, seed
        ),
        "pooled_masks": lambda: _run_pooled_masks(
            X, y, metadata, rows, oracle, outdir, seed,
            pair_invariant=False,
        ),
        "pair_invariant": lambda: _run_pooled_masks(
            X, y, metadata, rows, oracle, outdir, seed,
            pair_invariant=True,
        ),
        "template": lambda: _run_template(
            X, y, metadata, rows, oracle, outdir, seed
        ),
        "flat_deltas": lambda: _run_flat_deltas(
            X, y, metadata, rows, oracle, outdir, seed
        ),
    }
    for strategy in strategies:
        print(f"\n=== Fast H2 strategy: {strategy} ===")
        try:
            payload["results"][strategy] = runners[strategy]()
        except (KeyboardInterrupt, Exception) as exc:
            payload["results"][strategy] = {
                "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            _write_results(outdir, payload)
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(f"  {strategy} failed: {type(exc).__name__}: {exc}")
            continue
        result = payload["results"][strategy]
        print(f"  analytical_success: {result['analytical_success']}")
        print(f"  transfer max error: {result['transfer_metrics']['max_abs_error']:.3e}")
        _write_results(outdir, payload)

    path = _write_results(outdir, payload)
    print(f"\nWrote {path}")
    return payload
