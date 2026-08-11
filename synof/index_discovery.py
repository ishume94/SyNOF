"""Discover the off-diagonal J/K/L tensor support from orbital indices.

This is an isolated topology experiment.  It does not fit cumulant amplitudes
and does not modify the production block-regression artifacts.
"""

from itertools import product
import json
import os

import numpy as np
import sympy as sp

from synof import config as cfg
from synof.regression import (
    _fit_symbolic_regression,
    _orbital_pairing,
    _recover_best_equation,
    _snap_equation,
    best_equation_strings,
    hf_rdm2,
    load_regression_data,
)
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory, get_calculation_name


INDEX_ENCODINGS = ("kronecker", "raw")
SELECTOR_NAMES = ("J", "K", "L")
KRONECKER_FEATURE_NAMES = (
    "d_ij", "d_ik", "d_il", "d_jk", "d_jl", "d_kl",
)
RAW_FEATURE_NAMES = ("i", "j", "k", "l")
INDEXED_CUMULANT_FEATURE_NAMES = (
    "n_p", "n_q", "h_p", "h_q", "sgn",
    "d_ij", "d_ik", "d_il", "d_jk", "d_jl", "d_kl",
)
H2_INDEXED_CUMULANT_REFERENCE = (
    "n_p*n_q*(d_il*d_jk*(1-d_ij) - 2*d_ij*d_kl*(1-d_ik)) "
    "+ sgn*sqrt(n_p*n_q)*d_ik*d_jl*(1-d_ij)"
)


def _index_tuples(norb):
    if not isinstance(norb, (int, np.integer)) or int(norb) < 2:
        raise ValueError("norb must be an integer >= 2")
    return np.asarray(list(product(range(int(norb)), repeat=4)), dtype=int)


def _kronecker_features(indices):
    i, j, k, l = indices.T
    return np.column_stack((
        i == j,
        i == k,
        i == l,
        j == k,
        j == l,
        k == l,
    )).astype(float)


def _selector_targets(indices):
    """Return disjoint off-diagonal J/K/L masks for (i,j,k,l).

    Repository tensor patterns are J=(p,p,q,q), K=(p,q,q,p), and
    L=(p,q,p,q).  All-equal p=q slots intentionally receive three zeros: this
    means "leave the diagonal untouched", not "the diagonal cumulant is zero".
    """
    i, j, k, l = indices.T
    J = (i == j) & (k == l) & (i != k)
    K = (i == l) & (j == k) & (i != j)
    L = (i == k) & (j == l) & (i != j)
    targets = np.column_stack((J, K, L)).astype(float)
    if np.any(targets.sum(axis=1) > 1.0):
        raise AssertionError("J/K/L selector masks must be disjoint")
    return targets


def build_index_discovery_dataset(norb, encoding="kronecker"):
    """Build exhaustive index features and J/K/L selector targets.

    ``kronecker`` supplies six equality bits and is invariant to orbital
    relabeling. ``raw`` supplies ordinal i,j,k,l values only as an H2 ablation;
    arithmetic learned on binary labels is not expected to generalize.
    """
    if encoding not in INDEX_ENCODINGS:
        raise ValueError(
            f"unknown index encoding {encoding!r}; choose from {INDEX_ENCODINGS}"
        )
    indices = _index_tuples(norb)
    targets = _selector_targets(indices)
    if encoding == "kronecker":
        features = _kronecker_features(indices)
        names = list(KRONECKER_FEATURE_NAMES)
    else:
        features = indices.astype(float)
        names = list(RAW_FEATURE_NAMES)
    return features, targets, names, indices


def reference_selector_expressions(encoding="kronecker"):
    """Exact reference masks for validation, never supplied to PySR."""
    if encoding == "kronecker":
        return {
            "J": "d_ij*d_kl*(1 - d_ik)",
            "K": "d_il*d_jk*(1 - d_ij)",
            "L": "d_ik*d_jl*(1 - d_ij)",
        }
    if encoding == "raw":
        # Exact only for binary H2 labels {0,1}; deliberately retained as the
        # ablation reference whose failure on norb >= 3 must be reported.
        eq_ij = "(1 - (i - j)*(i - j))"
        eq_ik = "(1 - (i - k)*(i - k))"
        eq_il = "(1 - (i - l)*(i - l))"
        eq_jk = "(1 - (j - k)*(j - k))"
        eq_jl = "(1 - (j - l)*(j - l))"
        eq_kl = "(1 - (k - l)*(k - l))"
        ne_ij = "((i - j)*(i - j))"
        ne_ik = "((i - k)*(i - k))"
        return {
            "J": f"{eq_ij}*{eq_kl}*{ne_ik}",
            "K": f"{eq_il}*{eq_jk}*{ne_ij}",
            "L": f"{eq_ik}*{eq_jl}*{ne_ij}",
        }
    raise ValueError(
        f"unknown index encoding {encoding!r}; choose from {INDEX_ENCODINGS}"
    )


def evaluate_index_expression(expression, features, feature_names):
    """Evaluate a saved selector expression on an index-feature matrix."""
    symbols = [sp.Symbol(name) for name in feature_names]
    expr = sp.sympify(str(expression), locals=dict(zip(feature_names, symbols)))
    fn = sp.lambdify(symbols, expr, "numpy")
    values = np.asarray(
        fn(*[features[:, col] for col in range(features.shape[1])]),
        dtype=float,
    )
    if values.ndim == 0:
        values = np.full(features.shape[0], float(values))
    values = np.broadcast_to(values, (features.shape[0],)).astype(float)
    if not np.all(np.isfinite(values)):
        raise ValueError("selector expression produced non-finite values")
    return values


def build_indexed_h2_cumulant_dataset(n_data, rdm2_no_data, sgn=None):
    """Pool every non-all-equal H2 cumulant slot into one SR dataset.

    PySR receives occupations and the six primitive Kronecker deltas. No
    precomputed J/K/L selector is supplied. The two all-equal p=q elements are
    excluded because their physical cumulant is nonzero and follows a separate
    diagonal law.
    """
    n_data = np.asarray(n_data, dtype=float)
    rdm2_no_data = np.asarray(rdm2_no_data, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries, norb)")
    n_samples, norb = n_data.shape
    expected_shape = (n_samples, norb, norb, norb, norb)
    if rdm2_no_data.shape != expected_shape:
        raise ValueError(
            f"rdm2_no_data has shape {rdm2_no_data.shape}; expected "
            f"{expected_shape}"
        )
    if norb != 2:
        raise ValueError(
            "The initial indexed-cumulant experiment is H2-only and "
            f"requires exactly 2 orbitals; received {norb}"
        )

    n = n_data / 2.0
    if np.min(n) < -1e-12 or np.max(n) > 1.0 + 1e-12:
        raise ValueError("Per-spin occupations must lie in [0,1]")
    D = 0.5 * rdm2_no_data
    D0 = 0.5 * hf_rdm2(n_data)
    if sgn is None:
        _, sgn = _orbital_pairing(n_data.mean(axis=0), [[0, 1]])
    sgn = np.asarray(sgn, dtype=float)
    if sgn.shape != (norb, norb):
        raise ValueError(f"sgn has shape {sgn.shape}; expected {(norb, norb)}")

    p, q = 0, 1
    indices = _index_tuples(norb)
    all_equal = np.all(indices == indices[:, :1], axis=1)
    indices = indices[~all_equal]
    deltas = _kronecker_features(indices)
    selector_matrix = _selector_targets(indices)
    index_labels = np.full(len(indices), "other", dtype="<U5")
    for col, selector in enumerate(SELECTOR_NAMES):
        index_labels[selector_matrix[:, col] > 0.5] = selector

    Delta = D - D0
    X_blocks, y_blocks = [], []
    geometry_indices, row_labels, tensor_indices = [], [], []
    for index_row, (i, j, k, l) in enumerate(indices):
        delta_columns = np.broadcast_to(deltas[index_row], (n_samples, 6))
        X_blocks.append(np.column_stack((
            n[:, p],
            n[:, q],
            1.0 - n[:, p],
            1.0 - n[:, q],
            np.full(n_samples, sgn[p, q]),
            delta_columns,
        )))
        y_blocks.append(Delta[:, i, j, k, l])
        geometry_indices.extend(range(n_samples))
        row_labels.extend([index_labels[index_row]] * n_samples)
        tensor_indices.extend([[int(i), int(j), int(k), int(l)]] * n_samples)

    metadata = {
        "geometry_index": np.asarray(geometry_indices, dtype=int),
        "selector": np.asarray(row_labels, dtype=str),
        "tensor_index": np.asarray(tensor_indices, dtype=int),
        "index_tuples": indices,
        "index_deltas": deltas,
        "index_selector_targets": selector_matrix,
        "class_order": list(SELECTOR_NAMES) + ["other"],
    }
    return (
        np.vstack(X_blocks),
        np.concatenate(y_blocks),
        list(INDEXED_CUMULANT_FEATURE_NAMES),
        metadata,
    )


def geometry_train_test_rows(geometry_indices, test_fraction=0.2, seed=0):
    """Split pooled rows by geometry, preventing J/K/L row leakage."""
    geometry_indices = np.asarray(geometry_indices, dtype=int)
    geometries = np.unique(geometry_indices)
    if len(geometries) < 2:
        raise ValueError("At least two geometries are required for a split")
    if not 0.0 < float(test_fraction) < 1.0:
        raise ValueError("test_fraction must lie strictly between 0 and 1")
    n_test = min(
        len(geometries) - 1,
        max(1, int(round(float(test_fraction) * len(geometries)))),
    )
    shuffled = np.random.default_rng(int(seed)).permutation(geometries)
    test_geometries = np.sort(shuffled[:n_test])
    train_geometries = np.sort(shuffled[n_test:])
    test_rows = np.flatnonzero(np.isin(geometry_indices, test_geometries))
    train_rows = np.flatnonzero(np.isin(geometry_indices, train_geometries))
    return {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_geometries": train_geometries,
        "test_geometries": test_geometries,
    }


def _continuous_expression_metrics(expression, X, y, names):
    try:
        values = evaluate_index_expression(expression, X, names)
    except Exception as exc:
        return {
            "mae": None,
            "rmse": None,
            "max_abs_error": None,
            "evaluation_error": f"{type(exc).__name__}: {exc}",
        }
    error = values - y
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "evaluation_error": None,
    }


def _metrics_by_selector(expression, X, y, names, selectors):
    return {
        selector: _continuous_expression_metrics(
            expression, X[selectors == selector], y[selectors == selector], names
        )
        for selector in SELECTOR_NAMES + ("other",)
        if np.any(selectors == selector)
    }


def _balanced_class_weights(labels):
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    weights = np.empty(len(labels), dtype=float)
    for label, count in zip(classes, counts):
        weights[labels == label] = len(labels) / (len(classes) * count)
    return weights


def _write_indexed_cumulant_artifacts(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "indexed_cumulant_expression.json")
    log_path = os.path.join(outdir, "indexed_cumulant_equation.log")
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    with open(log_path, "w") as fh:
        result = payload.get("expression")
        if result:
            fh.write(f"Delta_indexed_raw = {result['raw']}\n")
            fh.write(f"Delta_indexed_clean = {result['clean']}\n")
            for split_name in ("train", "test", "full"):
                metrics = result[split_name]
                fh.write(
                    f"{split_name}_mae = {metrics['mae']}\n"
                    f"{split_name}_max_abs_error = "
                    f"{metrics['max_abs_error']}\n"
                )
    return json_path, log_path


def _expression_metrics(expression, features, target, feature_names):
    try:
        values = evaluate_index_expression(expression, features, feature_names)
    except Exception as exc:
        return {
            "mae": None,
            "max_abs_error": None,
            "classification_accuracy": None,
            "evaluation_error": f"{type(exc).__name__}: {exc}",
        }
    error = values - target
    labels = values >= 0.5
    return {
        "mae": float(np.mean(np.abs(error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "classification_accuracy": float(np.mean(labels == (target > 0.5))),
        "evaluation_error": None,
    }


def _balanced_binary_weights(target):
    positive = target > 0.5
    n_pos = int(np.count_nonzero(positive))
    n_neg = int(len(target) - n_pos)
    if not n_pos or not n_neg:
        return np.ones(len(target), dtype=float)
    weights = np.empty(len(target), dtype=float)
    weights[positive] = len(target) / (2.0 * n_pos)
    weights[~positive] = len(target) / (2.0 * n_neg)
    return weights


def _write_artifacts(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "index_mask_expressions.json")
    log_path = os.path.join(outdir, "index_mask_equations.log")
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    with open(log_path, "w") as fh:
        for selector in SELECTOR_NAMES:
            result = payload["expressions"].get(selector)
            if result is None:
                continue
            fh.write(f"Mask[{selector}] = {result['raw']}\n")
            fh.write(f"Mask_clean[{selector}] = {result['clean']}\n")
            fh.write(
                f"train_max_abs_error[{selector}] = "
                f"{result['train']['max_abs_error']}\n"
            )
            fh.write(
                f"validation_max_abs_error[{selector}] = "
                f"{result['validation']['max_abs_error']}\n"
            )
    return json_path, log_path


def _run_one_encoding(molecule, norb, encoding, validation_norb):
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    features, targets, names, indices = build_index_discovery_dataset(
        norb, encoding
    )
    validation_features, validation_targets, validation_names, _ = (
        build_index_discovery_dataset(validation_norb, encoding)
    )
    if validation_names != names:
        raise AssertionError("training and validation feature names differ")

    outdir = os.path.join(
        get_calculation_directory(TEMPLATE, molecule=molecule),
        "index_discovery", encoding,
    )
    pysr_outdir = os.path.join(outdir, "pysr_runs")
    payload = {
        "schema_version": 1,
        "experiment": "off_diagonal_JKL_index_support_discovery",
        "dataset": dataset,
        "geometry_mode": molecule,
        "norb": int(norb),
        "encoding": encoding,
        "feature_names": names,
        "training_rows": int(len(features)),
        "validation_norb": int(validation_norb),
        "validation_rows": int(len(validation_features)),
        "selector_order": list(SELECTOR_NAMES),
        "positive_rows": {
            selector: int(np.count_nonzero(targets[:, col]))
            for col, selector in enumerate(SELECTOR_NAMES)
        },
        "p_equals_q_policy": (
            "all-equal slots have zero J/K/L support and remain untouched; "
            "this does not set their physical cumulant to zero"
        ),
        "reference_expressions_not_used_for_training": (
            reference_selector_expressions(encoding)
        ),
        "raw_index_warning": (
            "Raw orbital labels are categorical. An H2 fit may exploit the "
            "binary-label identity delta(a,b)=1-(a-b)^2 and fail for relabeled "
            "or larger orbital spaces."
            if encoding == "raw" else None
        ),
        "training_index_tuples": indices.tolist(),
        "training_targets": targets.astype(int).tolist(),
        "expressions": {},
    }
    _write_artifacts(outdir, payload)

    for col, selector in enumerate(SELECTOR_NAMES):
        target = targets[:, col]
        sink = {}
        model = None
        interrupted = None
        try:
            model = _fit_symbolic_regression(
                features,
                target,
                variable_names=names,
                binary_operators=["+", "-", "*"],
                unary_operators=[],
                weights=_balanced_binary_weights(target),
                sink=sink,
                print_settings=(col == 0),
                output_directory=pysr_outdir,
                deterministic=True,
            )
            raw = best_equation_strings(model)[0]
        except (KeyboardInterrupt, Exception) as err:
            raw = _recover_best_equation(sink.get("model"))
            if raw is None:
                _write_artifacts(outdir, payload)
                raise
            interrupted = err
        clean = _snap_equation(raw)
        fitted_model = model if model is not None else sink.get("model")
        run_directory = None
        if fitted_model is not None:
            output_directory = getattr(fitted_model, "output_directory_", None)
            run_id = getattr(fitted_model, "run_id_", None)
            if output_directory is not None and run_id is not None:
                run_directory = os.path.join(str(output_directory), str(run_id))
        payload["expressions"][selector] = {
            "raw": str(raw),
            "clean": str(clean),
            "pysr_run_directory": run_directory,
            "train": _expression_metrics(raw, features, target, names),
            "train_clean": _expression_metrics(
                clean, features, target, names
            ),
            "validation": _expression_metrics(
                raw, validation_features, validation_targets[:, col], names
            ),
            "validation_clean": _expression_metrics(
                clean, validation_features, validation_targets[:, col], names
            ),
        }
        _write_artifacts(outdir, payload)
        print(f"  [{encoding}:{selector}] raw:   {raw}")
        print(f"  [{encoding}:{selector}] clean: {clean}")
        if interrupted is not None:
            print(
                f"Interrupted ({type(interrupted).__name__}); saved the "
                f"best partial {selector} selector."
            )
            raise interrupted

    json_path, log_path = _write_artifacts(outdir, payload)
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    return payload


def run_index_discovery(molecule=None, encoding="kronecker",
                        validation_norb=4):
    """Run the isolated J/K/L index-support experiment.

    The calculation scan is read only to confirm the selected molecule's number
    of orbitals. ``molecule=None`` uses ``MOLECULE`` from ``config.py``, matching
    the rest of the regression pipeline. ``encoding='both'`` runs the
    transferable Kronecker-feature search followed by the raw-index ablation.
    """
    if encoding not in INDEX_ENCODINGS + ("both",):
        raise ValueError(
            f"unknown index encoding {encoding!r}; choose kronecker, raw, or both"
        )
    if not isinstance(validation_norb, (int, np.integer)) or validation_norb < 2:
        raise ValueError("validation_norb must be an integer >= 2")
    if molecule is None:
        molecule = cfg.MOLECULE
    _, _, norb = load_regression_data(molecule=molecule)
    encodings = INDEX_ENCODINGS if encoding == "both" else (encoding,)
    return {
        item: _run_one_encoding(
            molecule, norb, item, max(int(validation_norb), int(norb))
        )
        for item in encodings
    }


def run_indexed_h2_cumulant_discovery(
        molecule=None, test_fraction=0.2, split_seed=0):
    """Let one PySR fit discover H2 block support and amplitudes jointly."""
    if molecule is None:
        molecule = cfg.MOLECULE

    n_data, rdm2_no_data, norb = load_regression_data(molecule=molecule)
    if norb != 2:
        raise ValueError(
            "run_indexed_h2_cumulant_discovery is an H2-only test; set "
            "MOLECULE='H2' in config.py or pass molecule='H2'"
        )
    X, y, names, metadata = build_indexed_h2_cumulant_dataset(
        n_data, rdm2_no_data
    )
    split = geometry_train_test_rows(
        metadata["geometry_index"], test_fraction, split_seed
    )
    train_rows = split["train_rows"]
    test_rows = split["test_rows"]

    reference_metrics = _continuous_expression_metrics(
        H2_INDEXED_CUMULANT_REFERENCE, X, y, names
    )
    if (
        reference_metrics["max_abs_error"] is None
        or reference_metrics["max_abs_error"] > 1e-12
    ):
        raise ValueError(
            "The exact H2 indexed-cumulant reference does not reproduce the "
            f"loaded targets: {reference_metrics}"
        )

    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    outdir = os.path.join(
        get_calculation_directory(TEMPLATE, molecule=molecule),
        "index_discovery", "indexed_cumulant",
    )
    pysr_outdir = os.path.join(outdir, "pysr_runs")
    selectors = metadata["selector"]
    payload = {
        "schema_version": 1,
        "experiment": "pooled_H2_cumulant_with_primitive_Kronecker_deltas",
        "dataset": dataset,
        "geometry_mode": molecule,
        "norb": int(norb),
        "target": "Delta = D - D0 = (Gamma - Gamma0) / 2",
        "occupation_convention": "n_p = occupation_spin_summed / 2 in [0,1]",
        "row_policy": (
            "all 14 non-all-equal H2 tensor tuples per geometry: two J, two K, "
            "two L, and eight non-J/K/L rows; only the two physical p=q "
            "all-equal elements are excluded"
        ),
        "topology_inputs": (
            "six primitive Kronecker-delta features; learned J/K/L masks are "
            "not supplied to PySR"
        ),
        "feature_names": names,
        "training_rows": int(len(train_rows)),
        "test_rows": int(len(test_rows)),
        "full_rows": int(len(X)),
        "training_geometry_indices": split["train_geometries"].tolist(),
        "test_geometry_indices": split["test_geometries"].tolist(),
        "test_fraction": float(test_fraction),
        "split_seed": int(split_seed),
        "symbolic_regression_overrides": {
            "maxsize": 45,
            "progress": False,
            "binary_operators": ["+", "-", "*"],
            "unary_operators": ["sqrt"],
        },
        "class_counts": {
            label: int(np.count_nonzero(selectors == label))
            for label in metadata["class_order"]
        },
        "reference_expression_not_used_for_training": (
            H2_INDEXED_CUMULANT_REFERENCE
        ),
        "reference_full_metrics": reference_metrics,
        "identifiability_warning": (
            "H2 has h_p=n_q, h_q=n_p and a constant intra-pair sgn=-1; "
            "equivalent hole-based forms are indistinguishable and H2 alone "
            "cannot learn general sign dependence."
        ),
        "expression": None,
    }
    _write_indexed_cumulant_artifacts(outdir, payload)

    sink = {}
    model = None
    interrupted = None
    try:
        model = _fit_symbolic_regression(
            X[train_rows],
            y[train_rows],
            variable_names=names,
            binary_operators=["+", "-", "*"],
            unary_operators=["sqrt"],
            weights=_balanced_class_weights(selectors[train_rows]),
            sink=sink,
            print_settings=True,
            output_directory=pysr_outdir,
            deterministic=True,
            maxsize=45,
            progress=False,
        )
        raw = best_equation_strings(model)[0]
    except (KeyboardInterrupt, Exception) as err:
        raw = _recover_best_equation(sink.get("model"))
        if raw is None:
            _write_indexed_cumulant_artifacts(outdir, payload)
            raise
        interrupted = err

    clean = _snap_equation(raw)
    fitted_model = model if model is not None else sink.get("model")
    run_directory = None
    if fitted_model is not None:
        output_directory = getattr(fitted_model, "output_directory_", None)
        run_id = getattr(fitted_model, "run_id_", None)
        if output_directory is not None and run_id is not None:
            run_directory = os.path.join(str(output_directory), str(run_id))

    payload["expression"] = {
        "raw": str(raw),
        "clean": str(clean),
        "pysr_run_directory": run_directory,
        "train": _continuous_expression_metrics(
            clean, X[train_rows], y[train_rows], names
        ),
        "test": _continuous_expression_metrics(
            clean, X[test_rows], y[test_rows], names
        ),
        "full": _continuous_expression_metrics(clean, X, y, names),
        "full_by_selector": _metrics_by_selector(
            clean, X, y, names, selectors
        ),
    }
    json_path, log_path = _write_indexed_cumulant_artifacts(outdir, payload)
    print(f"  [indexed-cumulant] raw:   {raw}")
    print(f"  [indexed-cumulant] clean: {clean}")
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    if interrupted is not None:
        print(
            f"Interrupted ({type(interrupted).__name__}); saved the best "
            "partial indexed-cumulant expression."
        )
        raise interrupted
    return payload
