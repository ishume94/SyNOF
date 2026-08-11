"""Focused H4 test of frozen topology and orbital-pair membership gates."""

import json
import os
import time

import numpy as np

from synof.h2_strategy_tests import _fast_pysr_fit
from synof.index_discovery import (
    KRONECKER_FEATURE_NAMES,
    _balanced_class_weights,
    _continuous_expression_metrics,
    _kronecker_features,
)
from synof.regression import (
    _active_orbitals,
    _block_equivalent_indices,
    _mutual_information_pairing,
    _orbital_pairing,
    _snap_equation,
    hf_rdm2,
    load_regression_data,
)
from synof.staged_h2_discovery import freeze_index_masks
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory, get_calculation_name


BLOCK_PATTERNS = {"J": "ppqq", "K": "pqqp", "L": "pqpq"}
H4_FEATURE_NAMES = (
    "n_p", "n_q", "h_p", "h_q", "sgn", "same_pair",
    *KRONECKER_FEATURE_NAMES,
)
LEAF_ARGUMENTS = ("n_p", "n_q", "h_p", "h_q", "sgn")
LEAF_NAMES = tuple(
    f"f{selector}_{regime}"
    for selector in BLOCK_PATTERNS
    for regime in ("intra", "inter")
)


def build_h4_same_pair_dataset(n_data, rdm2_no_data, same_pair, sgn):
    """Pool canonical p<q J/K/L cumulants with frozen pair metadata."""
    n_data = np.asarray(n_data, dtype=float)
    rdm2_no_data = np.asarray(rdm2_no_data, dtype=float)
    n_geometry, norb = n_data.shape
    if rdm2_no_data.shape != (n_geometry, norb, norb, norb, norb):
        raise ValueError("2-RDM shape is inconsistent with occupations")
    if same_pair.shape != (norb, norb) or sgn.shape != (norb, norb):
        raise ValueError("same_pair and sgn must have shape (norb,norb)")

    n = n_data / 2.0
    Delta = 0.5 * rdm2_no_data - 0.5 * hf_rdm2(n_data)
    active = _active_orbitals(same_pair)
    X_blocks, y_blocks = [], []
    geometry_rows, pair_rows, selectors, regimes = [], [], [], []

    for selector, pattern in BLOCK_PATTERNS.items():
        for p in range(norb):
            if p not in active:
                continue
            for q in range(p + 1, norb):
                if q not in active:
                    continue
                slots = _block_equivalent_indices(pattern, p, q)
                slot_values = np.stack([
                    Delta[(slice(None),) + slot] for slot in slots
                ], axis=1)
                symmetry_error = np.max(
                    np.abs(slot_values - slot_values[:, :1])
                )
                if symmetry_error > 1e-7:
                    raise ValueError(
                        f"{selector}({p},{q}) tensor-equivalent slots differ "
                        f"by {symmetry_error:.3e}"
                    )
                target = slot_values.mean(axis=1)
                representative = {
                    "J": (p, p, q, q),
                    "K": (p, q, q, p),
                    "L": (p, q, p, q),
                }[selector]
                deltas = _kronecker_features(
                    np.asarray([representative], dtype=int)
                )[0]
                X_blocks.append(np.column_stack((
                    n[:, p], n[:, q], 1.0 - n[:, p], 1.0 - n[:, q],
                    np.full(n_geometry, sgn[p, q]),
                    np.full(n_geometry, same_pair[p, q]),
                    np.broadcast_to(deltas, (n_geometry, 6)),
                )))
                y_blocks.append(target)
                geometry_rows.extend(range(n_geometry))
                pair_rows.extend([(p, q)] * n_geometry)
                selectors.extend([selector] * n_geometry)
                regime = "intra" if same_pair[p, q] > 0.5 else "inter"
                regimes.extend([regime] * n_geometry)

    selector_array = np.asarray(selectors, dtype=str)
    regime_array = np.asarray(regimes, dtype=str)
    metadata = {
        "geometry_index": np.asarray(geometry_rows, dtype=int),
        "pair": np.asarray(pair_rows, dtype=int),
        "selector": selector_array,
        "regime": regime_array,
        "leaf": np.asarray([
            f"{selector}_{regime}"
            for selector, regime in zip(selector_array, regime_array)
        ]),
        "pair_leaf": np.asarray([
            f"{selector}_{regime}_p{pair[0]}q{pair[1]}"
            for selector, regime, pair in zip(
                selector_array, regime_array, pair_rows
            )
        ]),
        "active_orbitals": list(map(int, active)),
    }
    return (
        np.vstack(X_blocks), np.concatenate(y_blocks),
        list(H4_FEATURE_NAMES), metadata,
    )


def h4_linear_geometry_split(geometry_index):
    """Use contiguous validation gaps plus a short pairing-ambiguity window."""
    geometry_index = np.asarray(geometry_index, dtype=int)
    geometries = np.unique(geometry_index)
    if len(geometries) != 100 or not np.array_equal(geometries, np.arange(100)):
        raise ValueError("the fixed H4_linear split expects geometry indices 0..99")
    stable_validation = np.concatenate([
        np.arange(first, first + 4) for first in (12, 32, 52, 88)
    ])
    pairing_ambiguity = np.arange(4)
    train_geometries = np.setdiff1d(
        geometries, np.concatenate((stable_validation, pairing_ambiguity))
    )
    return {
        "train_rows": np.flatnonzero(np.isin(geometry_index, train_geometries)),
        "test_rows": np.flatnonzero(np.isin(geometry_index, stable_validation)),
        "diagnostic_rows": np.flatnonzero(
            np.isin(geometry_index, pairing_ambiguity)
        ),
        "train_geometries": train_geometries,
        "test_geometries": stable_validation,
        "diagnostic_geometries": pairing_ambiguity,
    }


def _load_frozen_masks(molecule):
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    path = os.path.join(
        get_calculation_directory(TEMPLATE, molecule=molecule),
        "index_discovery", "kronecker",
        "index_mask_expressions.json",
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"missing {path}; run discover_block_indices.py --molecule "
            f"{molecule} first"
        )
    with open(path) as fh:
        payload = json.load(fh)
    masks, records = freeze_index_masks(payload, validation_norb=4)
    return masks, records, path


def _template_combine(masks):
    arguments = ",".join(LEAF_ARGUMENTS)
    terms = []
    for selector in BLOCK_PATTERNS:
        amplitude = (
            f"same_pair*f{selector}_intra({arguments})"
            f"+(1.0-same_pair)*f{selector}_inter({arguments})"
        )
        terms.append(f"({masks[selector]})*({amplitude})")
    return "+".join(terms)


def _clean_template_equation(native, snap=True):
    replacements = {
        f"#{index}": name
        for index, name in enumerate(LEAF_ARGUMENTS, start=1)
    }
    cleaned = []
    for assignment in str(native).split(";"):
        name, expression = assignment.split("=", 1)
        for token, variable in replacements.items():
            expression = expression.replace(token, variable)
        expression = expression.strip()
        if snap:
            expression = _snap_equation(expression)
        cleaned.append(
            f"{name.strip()}({','.join(LEAF_ARGUMENTS)}) = {expression}"
        )
    return "; ".join(cleaned)


def parse_h4_template_leaves(expression, expected_names=LEAF_NAMES):
    """Parse named template leaves, optionally requiring only a subset."""
    leaves = {}
    for assignment in str(expression).split(";"):
        left, right = assignment.split("=", 1)
        name = left.strip().split("(", 1)[0]
        leaves[name] = right.strip()
    missing = set(expected_names) - set(leaves)
    if missing:
        raise ValueError(f"missing H4 template leaves: {sorted(missing)}")
    return leaves


def compose_h4_expression(masks, leaves):
    terms = []
    for selector in BLOCK_PATTERNS:
        amplitude = (
            f"same_pair*({leaves[f'f{selector}_intra']})"
            f"+(1-same_pair)*({leaves[f'f{selector}_inter']})"
        )
        terms.append(f"({masks[selector]})*({amplitude})")
    return "+".join(terms)


def _array_metrics(prediction, target):
    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    error = prediction - target
    rmse = float(np.sqrt(np.mean(error * error)))
    target_rms = float(np.sqrt(np.mean(target * target)))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": rmse,
        "max_abs_error": float(np.max(np.abs(error))),
        "target_rms": target_rms,
        "normalized_rmse": rmse / max(target_rms, 1e-15),
    }


def _metrics_by_group(prediction, target, labels, rows):
    return {
        label: _array_metrics(
            prediction[rows][labels[rows] == label],
            target[rows][labels[rows] == label],
        )
        for label in sorted(set(labels[rows]))
    }


def _pnof5_pair_baseline(X, labels):
    z = X[:, 0] * X[:, 1]
    same = X[:, 5] > 0.5
    prediction = np.zeros(len(X), dtype=float)
    prediction[(labels == "J_intra") & same] = -2.0 * z[
        (labels == "J_intra") & same
    ]
    prediction[(labels == "K_intra") & same] = z[
        (labels == "K_intra") & same
    ]
    prediction[(labels == "L_intra") & same] = (
        X[(labels == "L_intra") & same, 4]
        * np.sqrt(z[(labels == "L_intra") & same])
    )
    return prediction


def _gpr_predict(X, y, train, prediction_rows, label, seed):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    # h=1-n is redundant. Intra sgn is constant, so exclude it from that
    # diagnostic model rather than asking the kernel to optimize a constant.
    feature_columns = [0, 1] if label.endswith("intra") else [0, 1, 4]
    scaler = StandardScaler().fit(X[train][:, feature_columns])
    X_train = scaler.transform(X[train][:, feature_columns])
    X_predict = scaler.transform(X[prediction_rows][:, feature_columns])
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(np.ones(len(feature_columns)), (1e-3, 1e3))
        + WhiteKernel(1e-8, (1e-12, 1e-3))
    )
    model = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-12,
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=int(seed),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X_train, y[train])
    return (
        model.predict(X_predict),
        [H4_FEATURE_NAMES[column] for column in feature_columns],
        str(model.kernel_),
    )


def _flexible_feature_baseline(X, y, labels, split, seed):
    prediction = np.full(len(y), np.nan)
    models = {}
    for label in sorted(set(labels)):
        train = split["train_rows"][labels[split["train_rows"]] == label]
        all_rows = np.flatnonzero(labels == label)
        predicted, independent_features, kernel = _gpr_predict(
            X, y, train, all_rows, label, seed
        )
        prediction[all_rows] = predicted
        models[label] = {
            "training_rows": int(len(train)),
            "stable_validation_rows": int(np.count_nonzero(
                labels[split["test_rows"]] == label
            )),
            "pairing_ambiguity_rows": int(np.count_nonzero(
                labels[split["diagnostic_rows"]] == label
            )),
            "independent_features": independent_features,
            "optimized_kernel": kernel,
        }
    return prediction, models


def flexible_leave_one_pair_out(X, y, metadata, seed=0):
    """Test whether each shared leaf transfers to an unseen orbital pair."""
    labels = metadata["leaf"]
    pairs = metadata["pair"]
    report = {}
    for label in sorted(set(labels)):
        label_rows = np.flatnonzero(labels == label)
        report[label] = {}
        pair_values = sorted({tuple(pair) for pair in pairs[label_rows]})
        feature_columns = [0, 1] if label.endswith("intra") else [0, 1, 4]
        for held_pair in pair_values:
            held = np.all(pairs == held_pair, axis=1)
            train = label_rows[~held[label_rows]]
            test = label_rows[held[label_rows]]
            prediction, features, kernel = _gpr_predict(
                X, y, train, test, label, seed
            )
            distances = np.max(np.abs(
                X[test, None, :][:, :, feature_columns]
                - X[None, train, :][:, :, feature_columns]
            ), axis=2)
            nearest = np.min(distances, axis=1)
            report[label][f"p{held_pair[0]}q{held_pair[1]}"] = {
                **_array_metrics(prediction, y[test]),
                "nearest_training_distance_min": float(np.min(nearest)),
                "nearest_training_distance_median": float(np.median(nearest)),
                "nearest_training_distance_max": float(np.max(nearest)),
                "independent_features": features,
                "optimized_kernel": kernel,
            }
    return report


def occupation_collision_diagnostics(X, y, metadata):
    """Find near-identical inputs from different orbital pairs."""
    labels = metadata["leaf"]
    pairs = metadata["pair"]
    geometries = metadata["geometry_index"]
    feature_columns = [0, 1, 2, 3, 4]
    thresholds = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2)
    report = {}
    for label in sorted(set(labels)):
        rows = np.flatnonzero(labels == label)
        candidates = []
        for position, row_a in enumerate(rows):
            for row_b in rows[position + 1:]:
                if np.array_equal(pairs[row_a], pairs[row_b]):
                    continue
                distance = float(np.max(np.abs(
                    X[row_a, feature_columns] - X[row_b, feature_columns]
                )))
                candidates.append((distance, float(abs(y[row_a] - y[row_b])),
                                   int(row_a), int(row_b)))
        candidates.sort(key=lambda item: item[0])
        nearest = candidates[0]
        report[label] = {
            "nearest_cross_pair_distance": nearest[0],
            "nearest_cross_pair_target_difference": nearest[1],
            "nearest_rows": [nearest[2], nearest[3]],
            "nearest_pairs": [
                pairs[nearest[2]].tolist(), pairs[nearest[3]].tolist()
            ],
            "nearest_geometries": [
                int(geometries[nearest[2]]), int(geometries[nearest[3]])
            ],
            "within_tolerance": {
                str(tolerance): {
                    "count": int(sum(item[0] <= tolerance for item in candidates)),
                    "max_target_difference": float(max(
                        (item[1] for item in candidates if item[0] <= tolerance),
                        default=0.0,
                    )),
                }
                for tolerance in thresholds
            },
        }
    return report


def leaf_data_summary(X, y, metadata):
    """Describe each frozen block/regime leaf before symbolic regression."""
    labels = metadata["leaf"]
    pairs = metadata["pair"]
    summary = {}
    for label in sorted(set(labels)):
        rows = np.flatnonzero(labels == label)
        summary[label] = {
            "rows": int(len(rows)),
            "pairs": sorted({
                f"p{pair[0]}q{pair[1]}" for pair in pairs[rows]
            }),
            "sgn_values": sorted(map(int, np.unique(X[rows, 4]))),
            "n_p_range": [float(np.min(X[rows, 0])), float(np.max(X[rows, 0]))],
            "n_q_range": [float(np.min(X[rows, 1])), float(np.max(X[rows, 1]))],
            "target_range": [float(np.min(y[rows])), float(np.max(y[rows]))],
        }
    return summary


def same_pair_necessity_diagnostics(X, y, metadata):
    """Find the closest same-sign intra/inter rows before adding same_pair."""
    report = {}
    selectors = metadata["selector"]
    regimes = metadata["regime"]
    pairs = metadata["pair"]
    geometries = metadata["geometry_index"]
    occupation_columns = [0, 1, 2, 3]
    for selector in BLOCK_PATTERNS:
        intra = np.flatnonzero(
            (selectors == selector) & (regimes == "intra")
        )
        inter = np.flatnonzero(
            (selectors == selector) & (regimes == "inter")
        )
        candidates = []
        for row_a in intra:
            same_sign = inter[X[inter, 4] == X[row_a, 4]]
            for row_b in same_sign:
                distance = float(np.max(np.abs(
                    X[row_a, occupation_columns] - X[row_b, occupation_columns]
                )))
                candidates.append((
                    distance, float(abs(y[row_a] - y[row_b])),
                    int(row_a), int(row_b),
                ))
        candidates.sort(key=lambda item: item[0])
        nearest = candidates[0]
        report[selector] = {
            "nearest_occupation_distance_without_same_pair": nearest[0],
            "target_difference": nearest[1],
            "intra_pair": pairs[nearest[2]].tolist(),
            "inter_pair": pairs[nearest[3]].tolist(),
            "geometries": [
                int(geometries[nearest[2]]), int(geometries[nearest[3]])
            ],
            "sgn": int(X[nearest[2], 4]),
        }
    return report


def _write_results(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "same_pair_test_results.json")
    temporary = f"{path}.tmp"
    with open(temporary, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(temporary, path)
    log_path = os.path.join(outdir, "same_pair_test_equation.log")
    with open(log_path, "w") as fh:
        result = payload.get("symbolic_regression")
        if result:
            fh.write(f"Template_raw = {result['raw']}\n")
            fh.write(f"Template_clean = {result['clean']}\n")
            fh.write(f"Delta_H4 = {result['expression']}\n")
            fh.write(
                f"test_mae = {result['test']['mae']}\n"
                f"test_max_abs_error = {result['test']['max_abs_error']}\n"
            )
    return path, log_path


def run_h4_same_pair_test(molecule="H4_linear", seed=0):
    """Run one fixed-mask, fixed-pair H4 template experiment."""
    from pysr import TemplateExpressionSpec

    n_data, rdm2_no_data, norb = load_regression_data(molecule=molecule)
    if norb != 4:
        raise ValueError(f"H4 same-pair test requires 4 orbitals; received {norb}")
    geometry_split = h4_linear_geometry_split(np.arange(len(n_data)))
    pairs = _mutual_information_pairing(
        n_data,
        molecule=molecule,
        geometry_indices=geometry_split["train_geometries"],
    )
    training_occupations = n_data[geometry_split["train_geometries"]]
    same_pair, sgn = _orbital_pairing(
        training_occupations.mean(axis=0), pairs
    )
    masks, mask_records, mask_path = _load_frozen_masks(molecule)
    X, y, names, metadata = build_h4_same_pair_dataset(
        n_data, rdm2_no_data, same_pair, sgn
    )
    split = h4_linear_geometry_split(metadata["geometry_index"])
    labels = metadata["leaf"]
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    outdir = os.path.join(
        get_calculation_directory(TEMPLATE, molecule=molecule),
        "index_discovery", "h4_same_pair_test",
    )
    payload = {
        "schema_version": 1,
        "experiment": "H4_frozen_topology_and_same_pair_template_test",
        "dataset": dataset,
        "geometry_mode": molecule,
        "status": "running",
        "seed": int(seed),
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation_spin_summed/2",
        "scope": "canonical p<q off-diagonal J/K/L cumulant projection",
        "pairing_warning": (
            "same_pair is frozen from exact-data mutual information over the "
            "80 training geometries only; this is a descriptor-sufficiency "
            "diagnostic, not yet a predictive pairing model"
        ),
        "orbital_subspaces": [list(map(int, pair)) for pair in (pairs or [])],
        "same_pair": same_pair.astype(int).tolist(),
        "sgn": sgn.astype(int).tolist(),
        "frozen_masks": masks,
        "mask_records": mask_records,
        "mask_artifact": mask_path,
        "rows": int(len(X)),
        "feature_names": names,
        "leaf_counts": {
            label: int(np.count_nonzero(labels == label))
            for label in sorted(set(labels))
        },
        "leaf_data_summary": leaf_data_summary(X, y, metadata),
        "hole_identity_max_abs_error": {
            "h_p_minus_1_plus_n_p": float(np.max(np.abs(X[:, 2] - 1 + X[:, 0]))),
            "h_q_minus_1_plus_n_q": float(np.max(np.abs(X[:, 3] - 1 + X[:, 1]))),
        },
        "split": {
            "policy": (
                "80 training geometries; stable validation windows 12:16, "
                "32:36, 52:56, 88:92; pairing-ambiguity diagnostic 0:4"
            ),
            "train_geometries": split["train_geometries"].tolist(),
            "test_geometries": split["test_geometries"].tolist(),
            "diagnostic_geometries": split["diagnostic_geometries"].tolist(),
        },
        "same_pair_necessity": same_pair_necessity_diagnostics(X, y, metadata),
        "collision_diagnostics": occupation_collision_diagnostics(
            X, y, metadata
        ),
        "symbolic_regression": None,
    }
    _write_results(outdir, payload)

    pnof = _pnof5_pair_baseline(X, labels)
    flexible, flexible_models = _flexible_feature_baseline(
        X, y, labels, split, seed
    )
    payload["baselines"] = {
        "H2_PNOF5_intra_zero_inter": {
            "test": _array_metrics(pnof[split["test_rows"]], y[split["test_rows"]]),
            "diagnostic": _array_metrics(
                pnof[split["diagnostic_rows"]], y[split["diagnostic_rows"]]
            ),
            "test_by_leaf": _metrics_by_group(
                pnof, y, labels, split["test_rows"]
            ),
            "test_by_pair": _metrics_by_group(
                pnof, y, metadata["pair_leaf"], split["test_rows"]
            ),
        },
        "flexible_gaussian_process_same_features": {
            "test": _array_metrics(
                flexible[split["test_rows"]], y[split["test_rows"]]
            ),
            "diagnostic": _array_metrics(
                flexible[split["diagnostic_rows"]],
                y[split["diagnostic_rows"]],
            ),
            "test_by_leaf": _metrics_by_group(
                flexible, y, labels, split["test_rows"]
            ),
            "test_by_pair": _metrics_by_group(
                flexible, y, metadata["pair_leaf"], split["test_rows"]
            ),
            "models": flexible_models,
        },
        "flexible_leave_one_pair_out": flexible_leave_one_pair_out(
            X, y, metadata, seed=seed
        ),
    }
    _write_results(outdir, payload)

    spec = TemplateExpressionSpec(
        expressions=list(LEAF_NAMES),
        variable_names=names,
        combine=_template_combine(masks),
    )
    started = time.perf_counter()
    try:
        model, elapsed = _fast_pysr_fit(
            X[split["train_rows"]], y[split["train_rows"]], names,
            os.path.join(outdir, "pysr_runs"), int(seed),
            binary_operators=["+", "-", "*"], unary_operators=["sqrt"],
            maxsize=60, maxdepth=10, niterations=300, populations=24,
            timeout_seconds=60,
            weights=_balanced_class_weights(labels[split["train_rows"]]),
            expression_spec=spec,
        )
        row = model.get_best()
        raw = str(row["equation"])
        named_raw = _clean_template_equation(raw, snap=False)
        clean = _clean_template_equation(raw)
        raw_leaves = parse_h4_template_leaves(named_raw)
        leaves = parse_h4_template_leaves(clean)
        raw_expression = compose_h4_expression(masks, raw_leaves)
        expression = compose_h4_expression(masks, leaves)
        full_prediction = np.asarray(model.predict(X), dtype=float)
        train_prediction = full_prediction[split["train_rows"]]
        test_prediction = full_prediction[split["test_rows"]]
        diagnostic_prediction = full_prediction[split["diagnostic_rows"]]
        result = {
            "raw": raw,
            "named_raw": named_raw,
            "clean": clean,
            "raw_leaves": raw_leaves,
            "leaves": leaves,
            "raw_expression": raw_expression,
            "expression": expression,
            "search_loss": float(row["loss"]),
            "elapsed_seconds": float(elapsed),
            "wall_seconds": float(time.perf_counter() - started),
            "protocol": {
                "one_template_fit": True,
                "binary_operators": ["+", "-", "*"],
                "unary_operators": ["sqrt"],
                "maxsize": 60,
                "maxdepth": 10,
                "niterations": 300,
                "populations": 24,
                "timeout_seconds": 60,
                "seed": int(seed),
            },
            "train": _array_metrics(train_prediction, y[split["train_rows"]]),
            "test": _array_metrics(test_prediction, y[split["test_rows"]]),
            "diagnostic": _array_metrics(
                diagnostic_prediction, y[split["diagnostic_rows"]]
            ),
            "train_by_leaf": _metrics_by_group(
                full_prediction, y, labels, split["train_rows"]
            ),
            "test_by_leaf": _metrics_by_group(
                full_prediction, y, labels, split["test_rows"]
            ),
            "test_by_pair": _metrics_by_group(
                full_prediction, y, metadata["pair_leaf"], split["test_rows"]
            ),
            "diagnostic_by_leaf": _metrics_by_group(
                full_prediction, y, labels, split["diagnostic_rows"]
            ),
            "clean_expression_train": _continuous_expression_metrics(
                expression, X[split["train_rows"]], y[split["train_rows"]], names
            ),
            "clean_expression_test": _continuous_expression_metrics(
                expression, X[split["test_rows"]], y[split["test_rows"]], names
            ),
            "raw_composition_vs_model": _continuous_expression_metrics(
                raw_expression, X, full_prediction, names
            ),
            "pysr_run_directory": os.path.join(
                str(model.output_directory_), str(model.run_id_)
            ),
        }
        payload["symbolic_regression"] = result
        payload["status"] = "complete"
    except BaseException as exc:
        payload["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        )
        payload["error"] = f"{type(exc).__name__}: {exc}"
        _write_results(outdir, payload)
        raise

    collision_flag = any(
        item["within_tolerance"][str(1e-6)]["max_target_difference"] > 1e-4
        for item in payload["collision_diagnostics"].values()
    )
    same_pair_required = any(
        item["nearest_occupation_distance_without_same_pair"] < 1e-3
        and item["target_difference"] > 1e-2
        for item in payload["same_pair_necessity"].values()
    )
    flexible_nrmse = payload["baselines"][
        "flexible_gaussian_process_same_features"
    ]["test"]["normalized_rmse"]
    pair_holdout = payload["baselines"]["flexible_leave_one_pair_out"]
    worst_pair_holdout_nrmse = max(
        result["normalized_rmse"]
        for leaf in pair_holdout.values()
        for result in leaf.values()
    )
    payload["interpretation"] = {
        "same_pair_gate_required_by_near_collision": bool(same_pair_required),
        "direct_feature_collision_detected": bool(collision_flag),
        "flexible_same_feature_stable_validation_nrmse": flexible_nrmse,
        "worst_flexible_leave_one_pair_out_nrmse": worst_pair_holdout_nrmse,
        "pysr_stable_validation_nrmse": result["test"]["normalized_rmse"],
        "note": (
            "An exact/near-exact occupation collision with different targets "
            "would prove that same_pair and local occupations are insufficient. "
            "Otherwise, compare the flexible baseline with PySR to separate "
            "missing information from insufficient symbolic grammar."
        ),
    }
    json_path, log_path = _write_results(outdir, payload)
    print(f"  [H4 same_pair] template: {clean}")
    print(
        "  [H4 same_pair] test MAE/max: "
        f"{result['test']['mae']:.3e}/{result['test']['max_abs_error']:.3e}"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    return payload
