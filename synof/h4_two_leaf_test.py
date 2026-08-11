"""Three focused two-leaf H4 symbolic-regression searches.

This experiment keeps the data, certified J/K/L masks, and training-derived
``same_pair`` gate frozen. It factorizes the search: J, K, and L are fitted
independently, with one intra-pair and one inter-pair leaf per deliberately
smaller template.
"""

import json
import os
import time

import numpy as np

from synof.h2_strategy_tests import _fast_pysr_fit
from synof.h4_same_pair_test import (
    BLOCK_PATTERNS,
    LEAF_ARGUMENTS,
    _array_metrics,
    _clean_template_equation,
    _load_frozen_masks,
    _metrics_by_group,
    build_h4_same_pair_dataset,
    compose_h4_expression,
    h4_linear_geometry_split,
    parse_h4_template_leaves,
)
from synof.index_discovery import (
    _balanced_class_weights,
    _continuous_expression_metrics,
    evaluate_index_expression,
)
from synof.regression import (
    _mutual_information_pairing,
    _orbital_pairing,
    load_regression_data,
)
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory, get_calculation_name


TWO_LEAF_PROTOCOL = {
    "binary_operators": ["+", "-", "*"],
    "unary_operators": ["sqrt"],
    "maxsize": 24,
    "maxdepth": 8,
    "niterations": 250,
    "populations": 20,
    "timeout_seconds_per_block": 30,
}


def _selector_leaf_names(selector):
    if selector not in BLOCK_PATTERNS:
        raise ValueError(f"unknown block selector {selector!r}")
    return (f"f{selector}_intra", f"f{selector}_inter")


def _two_leaf_combine(selector, masks):
    """Return one frozen block mask around an intra/inter template pair."""
    intra, inter = _selector_leaf_names(selector)
    arguments = ",".join(LEAF_ARGUMENTS)
    amplitude = (
        f"same_pair*{intra}({arguments})"
        f"+(1.0-same_pair)*{inter}({arguments})"
    )
    return f"({masks[selector]})*({amplitude})"


def _block_expression(selector, masks, leaves):
    intra, inter = _selector_leaf_names(selector)
    return (
        f"({masks[selector]})*(same_pair*({leaves[intra]})"
        f"+(1-same_pair)*({leaves[inter]}))"
    )


def _write_results(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "two_leaf_results.json")
    temporary = f"{path}.tmp"
    with open(temporary, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(temporary, path)

    log_path = os.path.join(outdir, "two_leaf_equations.log")
    with open(log_path, "w") as fh:
        for selector in BLOCK_PATTERNS:
            result = payload.get("blocks", {}).get(selector)
            if result is None:
                continue
            fh.write(f"{selector}_raw = {result['named_raw']}\n")
            fh.write(f"{selector}_clean = {result['clean']}\n")
            fh.write(
                f"{selector}_raw_model_test_mae = "
                f"{result['test']['mae']}\n"
            )
            fh.write(
                f"{selector}_raw_model_test_normalized_rmse = "
                f"{result['test']['normalized_rmse']}\n"
            )
        combined = payload.get("combined")
        if combined is not None:
            fh.write(f"Delta_raw = {combined['raw_expression']}\n")
            fh.write(f"Delta_clean = {combined['clean_expression']}\n")
            fh.write(
                "combined_raw_model_test_mae = "
                f"{combined['test']['mae']}\n"
            )
            fh.write(
                "combined_raw_model_test_normalized_rmse = "
                f"{combined['test']['normalized_rmse']}\n"
            )
            clean_test = combined["clean_expression_metrics"]["test"]
            fh.write(
                "combined_clean_expression_test_mae = "
                f"{clean_test['mae']}\n"
            )
            fh.write(
                "combined_clean_expression_test_normalized_rmse = "
                f"{clean_test['normalized_rmse']}\n"
            )
    return path, log_path


def _prepare_context(molecule):
    if molecule != "H4_linear":
        raise ValueError(
            "the fixed validation and pairing-ambiguity split is defined "
            "only for molecule='H4_linear'"
        )
    n_data, rdm2_no_data, norb = load_regression_data(molecule=molecule)
    if norb != 4:
        raise ValueError(
            f"H4 two-leaf test requires 4 orbitals; received {norb}"
        )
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
    return {
        "pairs": pairs,
        "same_pair": same_pair,
        "sgn": sgn,
        "masks": masks,
        "mask_records": mask_records,
        "mask_path": mask_path,
        "X": X,
        "y": y,
        "names": names,
        "metadata": metadata,
        "split": split,
        "pairing_geometry_indices": geometry_split["train_geometries"],
    }


def _selector_rows(rows, selectors, selector):
    rows = np.asarray(rows, dtype=int)
    return rows[selectors[rows] == selector]


def _run_directory(model):
    output_directory = getattr(model, "output_directory_", None)
    run_id = getattr(model, "run_id_", None)
    if output_directory is None or run_id is None:
        return None
    return os.path.join(str(output_directory), str(run_id))


def _previous_six_leaf_comparison(calculation_dir, current_test):
    path = os.path.join(
        calculation_dir, "index_discovery", "h4_same_pair_test",
        "same_pair_test_results.json",
    )
    if not os.path.isfile(path):
        return {"artifact": path, "available": False}
    with open(path) as fh:
        previous = json.load(fh)
    six_leaf = previous.get("symbolic_regression")
    if not six_leaf:
        return {"artifact": path, "available": False}
    old_nrmse = float(six_leaf["test"]["normalized_rmse"])
    new_nrmse = float(current_test["normalized_rmse"])
    return {
        "artifact": path,
        "available": True,
        "six_leaf_test": six_leaf["test"],
        "three_two_leaf_test": current_test,
        "validation_nrmse_ratio_six_over_two_leaf": (
            old_nrmse / max(new_nrmse, 1e-15)
        ),
        "comparison_warning": (
            "descriptive artifact-to-artifact ratio only: the runs have "
            "different search factorization, aggregate budget, protocols, "
            "and model-selection opportunities"
        ),
    }


def run_h4_two_leaf_test(molecule="H4_linear", seed=0):
    """Fit independent two-leaf templates for J, K, and L."""
    from pysr import TemplateExpressionSpec

    context = _prepare_context(molecule)
    X, y = context["X"], context["y"]
    names, metadata, split = (
        context["names"], context["metadata"], context["split"]
    )
    selectors = metadata["selector"]
    labels = metadata["leaf"]
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule
    )
    outdir = os.path.join(
        calculation_dir, "index_discovery",
        "h4_same_pair_two_leaf_test",
    )
    payload = {
        "schema_version": 1,
        "experiment": "H4_three_independent_two_leaf_templates",
        "dataset": dataset,
        "geometry_mode": molecule,
        "status": "running",
        "seed": int(seed),
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation_spin_summed/2",
        "scope": "canonical p<q off-diagonal J/K/L cumulant projection",
        "controlled_change": (
            "same data, split, features, frozen masks, same_pair, operators, "
            "and base seed as the six-leaf test; only J/K/L search "
            "factorization and per-search size budget differ"
        ),
        "pairing_warning": (
            "same_pair is oracle-supplied from exact-FCI mutual information; "
            "this tests descriptor sufficiency and is not an end-to-end "
            "learned pairing functional"
        ),
        "descriptor_training_geometries": context[
            "pairing_geometry_indices"
        ].tolist(),
        "orbital_subspaces": [
            list(map(int, pair)) for pair in (context["pairs"] or [])
        ],
        "same_pair": context["same_pair"].astype(int).tolist(),
        "sgn": context["sgn"].astype(int).tolist(),
        "frozen_masks": context["masks"],
        "mask_records": context["mask_records"],
        "mask_artifact": context["mask_path"],
        "rows": int(len(X)),
        "feature_names": list(names),
        "split": {
            "policy": (
                "80 training geometries; stable validation windows 12:16, "
                "32:36, 52:56, 88:92; pairing-ambiguity diagnostic 0:4"
            ),
            "train_geometries": split["train_geometries"].tolist(),
            "test_geometries": split["test_geometries"].tolist(),
            "diagnostic_geometries": split["diagnostic_geometries"].tolist(),
        },
        "protocol": dict(TWO_LEAF_PROTOCOL),
        "block_seeds": {
            selector: int(seed) + offset
            for offset, selector in enumerate(BLOCK_PATTERNS)
        },
        "blocks": {},
        "combined": None,
    }
    _write_results(outdir, payload)

    prediction = np.full(len(y), np.nan, dtype=float)
    raw_leaves, clean_leaves = {}, {}
    started_all = time.perf_counter()
    try:
        for block_offset, selector in enumerate(BLOCK_PATTERNS):
            expected_leaves = _selector_leaf_names(selector)
            selector_all = np.flatnonzero(selectors == selector)
            train = _selector_rows(
                split["train_rows"], selectors, selector
            )
            test = _selector_rows(split["test_rows"], selectors, selector)
            diagnostic = _selector_rows(
                split["diagnostic_rows"], selectors, selector
            )
            spec = TemplateExpressionSpec(
                expressions=list(expected_leaves),
                variable_names=names,
                combine=_two_leaf_combine(selector, context["masks"]),
            )
            started = time.perf_counter()
            model, elapsed = _fast_pysr_fit(
                X[train], y[train], names,
                os.path.join(outdir, "pysr_runs", selector),
                int(seed) + block_offset,
                binary_operators=TWO_LEAF_PROTOCOL["binary_operators"],
                unary_operators=TWO_LEAF_PROTOCOL["unary_operators"],
                maxsize=TWO_LEAF_PROTOCOL["maxsize"],
                maxdepth=TWO_LEAF_PROTOCOL["maxdepth"],
                niterations=TWO_LEAF_PROTOCOL["niterations"],
                populations=TWO_LEAF_PROTOCOL["populations"],
                timeout_seconds=(
                    TWO_LEAF_PROTOCOL["timeout_seconds_per_block"]
                ),
                weights=_balanced_class_weights(labels[train]),
                expression_spec=spec,
            )
            row = model.get_best()
            raw = str(row["equation"])
            named_raw = _clean_template_equation(raw, snap=False)
            clean = _clean_template_equation(raw, snap=True)
            block_raw_leaves = parse_h4_template_leaves(
                named_raw, expected_names=expected_leaves
            )
            block_clean_leaves = parse_h4_template_leaves(
                clean, expected_names=expected_leaves
            )
            raw_leaves.update(block_raw_leaves)
            clean_leaves.update(block_clean_leaves)

            selector_prediction = np.asarray(
                model.predict(X[selector_all]), dtype=float
            )
            prediction[selector_all] = selector_prediction
            raw_expression = _block_expression(
                selector, context["masks"], block_raw_leaves
            )
            clean_expression = _block_expression(
                selector, context["masks"], block_clean_leaves
            )
            block_result = {
                "seed": int(seed) + block_offset,
                "raw": raw,
                "named_raw": named_raw,
                "clean": clean,
                "raw_leaves": block_raw_leaves,
                "leaves": block_clean_leaves,
                "raw_expression": raw_expression,
                "clean_expression": clean_expression,
                "search_loss": float(row["loss"]),
                "elapsed_seconds": float(elapsed),
                "wall_seconds": float(time.perf_counter() - started),
                "rows": {
                    "all": int(len(selector_all)),
                    "train": int(len(train)),
                    "test": int(len(test)),
                    "diagnostic": int(len(diagnostic)),
                },
                "train": _array_metrics(prediction[train], y[train]),
                "test": _array_metrics(prediction[test], y[test]),
                "diagnostic": _array_metrics(
                    prediction[diagnostic], y[diagnostic]
                ),
                "test_by_leaf": _metrics_by_group(
                    prediction, y, labels, test
                ),
                "test_by_pair": _metrics_by_group(
                    prediction, y, metadata["pair_leaf"], test
                ),
                "clean_expression_test": _continuous_expression_metrics(
                    clean_expression, X[test], y[test], names
                ),
                "raw_composition_vs_model": _continuous_expression_metrics(
                    raw_expression, X[selector_all],
                    prediction[selector_all], names
                ),
                "pysr_run_directory": _run_directory(model),
            }
            payload["blocks"][selector] = block_result
            _write_results(outdir, payload)
            print(
                f"  [H4 two-leaf {selector}] test NRMSE "
                f"{block_result['test']['normalized_rmse']:.3e}: {clean}"
            )

        if not np.all(np.isfinite(prediction)):
            raise ValueError(
                "combined J/K/L prediction contains non-finite rows"
            )
        raw_expression = compose_h4_expression(
            context["masks"], raw_leaves
        )
        clean_expression = compose_h4_expression(
            context["masks"], clean_leaves
        )
        clean_prediction = evaluate_index_expression(
            clean_expression, X, names
        )
        combined = {
            "raw_leaves": raw_leaves,
            "leaves": clean_leaves,
            "raw_expression": raw_expression,
            "clean_expression": clean_expression,
            "elapsed_seconds": float(time.perf_counter() - started_all),
            "train": _array_metrics(
                prediction[split["train_rows"]], y[split["train_rows"]]
            ),
            "test": _array_metrics(
                prediction[split["test_rows"]], y[split["test_rows"]]
            ),
            "diagnostic": _array_metrics(
                prediction[split["diagnostic_rows"]],
                y[split["diagnostic_rows"]],
            ),
            "test_by_leaf": _metrics_by_group(
                prediction, y, labels, split["test_rows"]
            ),
            "test_by_pair": _metrics_by_group(
                prediction, y, metadata["pair_leaf"], split["test_rows"]
            ),
            "raw_composition_vs_models": _continuous_expression_metrics(
                raw_expression, X, prediction, names
            ),
            "clean_expression_metrics": {
                "train": _array_metrics(
                    clean_prediction[split["train_rows"]],
                    y[split["train_rows"]],
                ),
                "test": _array_metrics(
                    clean_prediction[split["test_rows"]],
                    y[split["test_rows"]],
                ),
                "diagnostic": _array_metrics(
                    clean_prediction[split["diagnostic_rows"]],
                    y[split["diagnostic_rows"]],
                ),
            },
        }
        payload["combined"] = combined
        payload["comparison_to_six_leaf"] = _previous_six_leaf_comparison(
            calculation_dir, combined["test"]
        )
        payload["status"] = "complete"
    except BaseException as exc:
        payload["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        )
        payload["error"] = f"{type(exc).__name__}: {exc}"
        _write_results(outdir, payload)
        raise

    json_path, log_path = _write_results(outdir, payload)
    print(
        "  [H4 two-leaf combined] test MAE/NRMSE: "
        f"{combined['test']['mae']:.3e}/"
        f"{combined['test']['normalized_rmse']:.3e}"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    return payload
