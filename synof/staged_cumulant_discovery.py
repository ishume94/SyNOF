"""Molecule-independent staged discovery of off-diagonal J/K/L cumulants.

The topology stage supplies learned and certified Kronecker masks. The
amplitude stage pools canonical ``p < q`` block elements from the selected
molecule and creates only the intra/inter leaves represented in its training
data. No analytical cumulant amplitudes or molecule-specific transfer oracle
are used.
"""

import json
import os
import shutil
import time
from datetime import datetime, timezone

import numpy as np

from synof import config as cfg
from synof.index_discovery import (
    KRONECKER_FEATURE_NAMES,
    _balanced_class_weights,
    _continuous_expression_metrics,
    _kronecker_features,
    _run_one_encoding,
    evaluate_index_expression,
    geometry_train_test_rows,
)
from synof.regression import (
    _active_orbitals,
    _block_equivalent_indices,
    _fit_symbolic_regression,
    _get_pysr_settings,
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
REGIMES = ("intra", "inter")
LEAF_ARGUMENTS = ("n_p", "n_q", "h_p", "h_q", "sgn")
FEATURE_NAMES = (
    *LEAF_ARGUMENTS,
    "same_pair",
    *KRONECKER_FEATURE_NAMES,
)
def build_canonical_block_cumulant_dataset(
        n_data, rdm2_no_data, same_pair, sgn, active_orbitals=None):
    """Build generic canonical ``p < q`` J/K/L cumulant rows."""
    n_data = np.asarray(n_data, dtype=float)
    rdm2_no_data = np.asarray(rdm2_no_data, dtype=float)
    same_pair = np.asarray(same_pair, dtype=float)
    sgn = np.asarray(sgn, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries,norb)")
    n_geometry, norb = n_data.shape
    expected = (n_geometry, norb, norb, norb, norb)
    if rdm2_no_data.shape != expected:
        raise ValueError(
            f"2-RDM has shape {rdm2_no_data.shape}; expected {expected}"
        )
    if same_pair.shape != (norb, norb) or sgn.shape != (norb, norb):
        raise ValueError("same_pair and sgn must both have shape (norb,norb)")
    if not np.all(np.isfinite(same_pair)) or not np.all(np.isfinite(sgn)):
        raise ValueError("same_pair and sgn must be finite")

    n = 0.5 * n_data
    if np.min(n) < -1e-12 or np.max(n) > 1.0 + 1e-12:
        raise ValueError("per-spin occupations must lie in [0,1]")
    delta = 0.5 * (rdm2_no_data - hf_rdm2(n_data))
    if active_orbitals is None:
        active = list(range(norb))
    else:
        active = sorted({int(index) for index in active_orbitals})
        if any(index < 0 or index >= norb for index in active):
            raise ValueError("active orbital index lies outside the tensor")
    if len(active) < 2:
        raise ValueError("at least two active orbitals are required")

    X_blocks, y_blocks = [], []
    geometry_rows, pair_rows = [], []
    selectors, regimes, slot_rows = [], [], []
    for selector, pattern in BLOCK_PATTERNS.items():
        for offset, p in enumerate(active):
            for q in active[offset + 1:]:
                slots = _block_equivalent_indices(pattern, p, q)
                slot_values = np.stack([
                    delta[(slice(None),) + slot] for slot in slots
                ], axis=1)
                symmetry_error = float(np.max(np.abs(
                    slot_values - slot_values[:, :1]
                )))
                if symmetry_error > cfg.RDM2_SYM_TOL:
                    raise ValueError(
                        f"Delta[{pattern}] equivalent slots for ({p},{q}) "
                        f"differ by {symmetry_error:.3e}"
                    )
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
                    np.broadcast_to(deltas, (n_geometry, len(deltas))),
                )))
                y_blocks.append(slot_values.mean(axis=1))
                regime = "intra" if same_pair[p, q] > 0.5 else "inter"
                geometry_rows.extend(range(n_geometry))
                pair_rows.extend([(p, q)] * n_geometry)
                selectors.extend([selector] * n_geometry)
                regimes.extend([regime] * n_geometry)
                slot_rows.extend([list(map(list, slots))] * n_geometry)

    selector_array = np.asarray(selectors, dtype=str)
    regime_array = np.asarray(regimes, dtype=str)
    pair_array = np.asarray(pair_rows, dtype=int)
    metadata = {
        "geometry_index": np.asarray(geometry_rows, dtype=int),
        "pair": pair_array,
        "selector": selector_array,
        "regime": regime_array,
        "leaf": np.asarray([
            f"f{selector}_{regime}"
            for selector, regime in zip(selector_array, regime_array)
        ]),
        "pair_leaf": np.asarray([
            f"{selector}_{regime}_p{pair[0]}q{pair[1]}"
            for selector, regime, pair in zip(
                selector_array, regime_array, pair_array
            )
        ]),
        "equivalent_slots": slot_rows,
        "active_orbitals": active,
    }
    return (
        np.vstack(X_blocks), np.concatenate(y_blocks),
        list(FEATURE_NAMES), metadata,
    )


def observed_template_leaves(labels, train_rows):
    """Return deterministic J/K/L leaves represented in training rows."""
    labels = np.asarray(labels, dtype=str)
    present = set(labels[np.asarray(train_rows, dtype=int)])
    return tuple(
        f"f{selector}_{regime}"
        for selector in BLOCK_PATTERNS
        for regime in REGIMES
        if f"f{selector}_{regime}" in present
    )


def dynamic_template_combine(masks, leaf_names):
    """Compose fixed topology/pair gates around the observed PySR leaves."""
    available = set(leaf_names)
    arguments = ",".join(LEAF_ARGUMENTS)
    terms = []
    for selector in BLOCK_PATTERNS:
        amplitudes = []
        intra = f"f{selector}_intra"
        inter = f"f{selector}_inter"
        if intra in available:
            amplitudes.append(f"same_pair*{intra}({arguments})")
        if inter in available:
            amplitudes.append(
                f"(1.0-same_pair)*{inter}({arguments})"
            )
        if amplitudes:
            terms.append(
                f"({masks[selector]})*({' + '.join(amplitudes)})"
            )
    if not terms:
        raise ValueError("no observed block/regime leaves are available")
    return "+".join(terms)


def compose_staged_cumulant_expression(masks, leaves):
    """Algebraically compose parsed leaves into one saved expression."""
    terms = []
    for selector in BLOCK_PATTERNS:
        amplitudes = []
        intra = f"f{selector}_intra"
        inter = f"f{selector}_inter"
        if intra in leaves:
            amplitudes.append(f"same_pair*({leaves[intra]})")
        if inter in leaves:
            amplitudes.append(f"(1-same_pair)*({leaves[inter]})")
        if amplitudes:
            terms.append(
                f"({masks[selector]})*({' + '.join(amplitudes)})"
            )
    if not terms:
        raise ValueError("cannot compose an expression without leaves")
    return "+".join(terms)


def _clean_template_equation(native, snap):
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


def parse_staged_template_leaves(expression, expected_names):
    leaves = {}
    for assignment in str(expression).split(";"):
        left, right = assignment.split("=", 1)
        leaves[left.strip().split("(", 1)[0]] = right.strip()
    expected = set(expected_names)
    missing = expected - set(leaves)
    unexpected = set(leaves) - expected
    if missing or unexpected:
        raise ValueError(
            f"template leaves differ from observed regimes; missing="
            f"{sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return leaves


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
    rows = np.asarray(rows, dtype=int)
    return {
        label: _array_metrics(
            prediction[rows][labels[rows] == label],
            target[rows][labels[rows] == label],
        )
        for label in sorted(set(labels[rows]))
    }


def _mask_certification_on_rows(masks, X, names, selectors):
    delta_columns = [names.index(name) for name in KRONECKER_FEATURE_NAMES]
    mask_values = np.column_stack([
        evaluate_index_expression(
            masks[selector], X[:, delta_columns], KRONECKER_FEATURE_NAMES
        )
        for selector in BLOCK_PATTERNS
    ])
    expected = np.column_stack([
        np.asarray(selectors) == selector for selector in BLOCK_PATTERNS
    ]).astype(float)
    return {
        "max_abs_error": float(np.max(np.abs(mask_values - expected))),
        "maximum_row_sum": float(np.max(mask_values.sum(axis=1))),
        "minimum_row_sum": float(np.min(mask_values.sum(axis=1))),
    }


def _load_or_discover_masks(
        molecule, norb, validation_norb, rediscover_masks):
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    path = os.path.join(
        get_calculation_directory(TEMPLATE, molecule=molecule),
        "index_discovery", "kronecker",
        "index_mask_expressions.json",
    )
    if rediscover_masks or not os.path.isfile(path):
        payload = _run_one_encoding(
            molecule, int(norb), "kronecker", int(validation_norb)
        )
        source = "learned_in_this_run"
    else:
        with open(path) as fh:
            payload = json.load(fh)
        source = "reused_learned_artifact"
    masks, records = freeze_index_masks(
        payload, validation_norb=int(validation_norb)
    )
    return masks, records, path, source


def _write_results(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "staged_cumulant_results.json")
    temporary = f"{json_path}.tmp"
    with open(temporary, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(temporary, json_path)

    log_path = os.path.join(outdir, "staged_cumulant_equation.log")
    with open(log_path, "w") as fh:
        fh.write(f"status = {payload['status']}\n")
        fh.write("PySR_settings_source = config.py\n")
        for key, value in payload.get("pysr_settings", {}).items():
            fh.write(f"PySR[{key}] = {value}\n")
        for selector, expression in payload.get("frozen_masks", {}).items():
            fh.write(f"Mask_frozen[{selector}] = {expression}\n")
        result = payload.get("amplitude_search")
        if result is not None:
            fh.write(
                f"elapsed_seconds = {result['elapsed_seconds']}\n"
                f"pysr_run_directory = {result['pysr_run_directory']}\n"
                f"pysr_hall_of_fame = {result['pysr_hall_of_fame']}\n"
            )
            fh.write(f"Template_raw = {result['raw']}\n")
            fh.write(f"Template_clean = {result['clean']}\n")
            fh.write(f"Delta_final_raw = {result['raw_expression']}\n")
            fh.write(f"Delta_final_clean = {result['clean_expression']}\n")
            fh.write(
                f"raw_model_test_mae = {result['raw_model']['test']['mae']}\n"
                f"raw_model_test_normalized_rmse = "
                f"{result['raw_model']['test']['normalized_rmse']}\n"
                f"clean_expression_test_mae = "
                f"{result['clean_expression_metrics']['test']['mae']}\n"
                f"clean_expression_test_normalized_rmse = "
                f"{result['clean_expression_metrics']['test']['normalized_rmse']}\n"
            )
    timing_path = os.path.join(outdir, "staged_cumulant_timing.log")
    with open(timing_path, "w") as fh:
        fh.write(f"status = {payload['status']}\n")
        fh.write(f"started_at_utc = {payload.get('started_at_utc')}\n")
        fh.write(f"finished_at_utc = {payload.get('finished_at_utc')}\n")
        result = payload.get("amplitude_search")
        if result is not None:
            fh.write(f"amplitude_search_seconds = {result['elapsed_seconds']}\n")
            fh.write(f"total_wall_seconds = {result['wall_seconds']}\n")
    return json_path, log_path


def block_equations_from_staged_payload(payload, variant="clean"):
    """Map saved dynamic leaves to the legacy reconstruction block keys."""
    if variant not in {"raw", "clean"}:
        raise ValueError("variant must be 'raw' or 'clean'")
    result = payload.get("amplitude_search")
    if result is None:
        raise ValueError("staged payload has no completed amplitude search")
    leaves = result["raw_leaves" if variant == "raw" else "leaves"]
    equations = {}
    for selector, pattern in BLOCK_PATTERNS.items():
        for regime in REGIMES:
            name = f"f{selector}_{regime}"
            if name in leaves:
                equations[f"{pattern}|{regime}"] = leaves[name]
    return equations


def run_staged_cumulant_discovery(
        molecule=None, validation_norb=4, seed=None, test_fraction=0.2,
        active_policy="paired", rediscover_masks=False):
    """Run generic learned-mask then observed-regime amplitude discovery."""
    from pysr import TemplateExpressionSpec

    if molecule is None:
        molecule = cfg.MOLECULE
    if seed is None:
        configured_seed = getattr(cfg, "RANDOM_STATE", None)
        seed = 0 if configured_seed is None else int(configured_seed)
    if int(validation_norb) < 4:
        raise ValueError("validation_norb must be >= 4")
    if active_policy not in {"paired", "all"}:
        raise ValueError("active_policy must be 'paired' or 'all'")

    n_data, rdm2_no_data, norb = load_regression_data(molecule=molecule)
    geometry = np.arange(len(n_data), dtype=int)
    geometry_split = geometry_train_test_rows(
        geometry, test_fraction=float(test_fraction), seed=int(seed)
    )
    pairs = _mutual_information_pairing(
        n_data,
        molecule=molecule,
        geometry_indices=geometry_split["train_geometries"],
    )
    training_mean = n_data[geometry_split["train_geometries"]].mean(axis=0)
    same_pair, sgn = _orbital_pairing(training_mean, pairs)
    paired_active = _active_orbitals(same_pair)
    active = (
        list(range(norb)) if active_policy == "all" else paired_active
    )
    if active is None or len(active) < 2:
        raise ValueError(
            "pairing produced fewer than two active orbitals; inspect the "
            "mutual-information threshold or use active_policy='all'"
        )

    masks, mask_records, mask_path, mask_source = _load_or_discover_masks(
        molecule, norb, max(int(validation_norb), int(norb)),
        bool(rediscover_masks),
    )
    X, y, names, metadata = build_canonical_block_cumulant_dataset(
        n_data, rdm2_no_data, same_pair, sgn, active_orbitals=active
    )
    train_rows = np.flatnonzero(np.isin(
        metadata["geometry_index"], geometry_split["train_geometries"]
    ))
    test_rows = np.flatnonzero(np.isin(
        metadata["geometry_index"], geometry_split["test_geometries"]
    ))
    leaves = observed_template_leaves(metadata["leaf"], train_rows)
    missing_test_leaves = sorted(
        set(metadata["leaf"][test_rows]) - set(leaves)
    )
    if missing_test_leaves:
        raise ValueError(
            "test split contains regimes absent from training: "
            + ", ".join(missing_test_leaves)
        )
    mask_check = _mask_certification_on_rows(
        masks, X, names, metadata["selector"]
    )
    if mask_check["max_abs_error"] > 1e-12:
        raise ValueError("frozen masks do not select the pooled block rows")

    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    outdir = os.path.join(
        get_calculation_directory(TEMPLATE, molecule=molecule),
        "index_discovery", "staged_generic",
    )
    leaf_counts = {
        leaf: int(np.count_nonzero(metadata["leaf"] == leaf))
        for leaf in leaves
    }
    pysr_settings = _get_pysr_settings()
    started_at_utc = datetime.now(timezone.utc).isoformat()
    run_id = datetime.now(timezone.utc).strftime("staged_%Y%m%d_%H%M%S_%f")
    pysr_output_root = os.path.join(outdir, "pysr_runs")
    planned_run_directory = os.path.join(pysr_output_root, run_id)
    payload = {
        "schema_version": 1,
        "experiment": "generic_staged_JKL_cumulant_discovery",
        "dataset": dataset,
        "geometry_mode": molecule,
        "basis": cfg.BASIS,
        "status": "running_amplitude_search",
        "split_seed": int(seed),
        "started_at_utc": started_at_utc,
        "finished_at_utc": None,
        "norb": int(norb),
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation_spin_summed/2",
        "scope": "canonical p<q off-diagonal J/K/L cumulant blocks",
        "analytical_amplitude_oracle": None,
        "molecule_specific_reference_formula": None,
        "success_policy": (
            "finite empirical train/test predictions, certified masks, and "
            "algebraic composition agreement; no analytical target formula"
        ),
        "p_equals_q_policy": (
            "all-equal diagonal elements are outside this learned component"
        ),
        "untouched_tensor_policy": (
            "diagonal and non-J/K/L elements require an external completion; "
            "the diagnostic reconstruction retains their FCI values"
        ),
        "pairing": {
            "source": "exact-data mutual information over training geometries",
            "predictive_functional_warning": (
                "pairing is a supplied descriptor, not yet learned from "
                "occupations alone"
            ),
            "orbital_subspaces": [
                list(map(int, group)) for group in (pairs or [])
            ],
            "training_mean_occupations_spin_summed": training_mean.tolist(),
            "same_pair": same_pair.astype(int).tolist(),
            "sgn": sgn.astype(int).tolist(),
        },
        "active_policy": active_policy,
        "active_orbitals": list(map(int, active)),
        "inactive_orbitals": sorted(set(range(norb)) - set(active)),
        "feature_names": names,
        "rows": int(len(X)),
        "observed_leaves": list(leaves),
        "unobserved_leaves": [
            f"f{selector}_{regime}"
            for selector in BLOCK_PATTERNS
            for regime in REGIMES
            if f"f{selector}_{regime}" not in leaves
        ],
        "leaf_counts": leaf_counts,
        "split": {
            "policy": "whole-geometry random split",
            "test_fraction": float(test_fraction),
            "train_geometries": geometry_split["train_geometries"].tolist(),
            "test_geometries": geometry_split["test_geometries"].tolist(),
            "train_rows": int(len(train_rows)),
            "test_rows": int(len(test_rows)),
        },
        "mask_artifact": mask_path,
        "mask_source": mask_source,
        "frozen_masks": masks,
        "mask_records": mask_records,
        "mask_check_on_cumulant_rows": mask_check,
        "pysr_settings_source": "config.py",
        "pysr_settings": pysr_settings,
        "planned_pysr_run_directory": planned_run_directory,
        "live_hall_of_fame": os.path.join(
            planned_run_directory, "hall_of_fame.csv"
        ),
        "observed_leaf_count": len(leaves),
        "amplitude_search": None,
    }
    _write_results(outdir, payload)

    template = TemplateExpressionSpec(
        expressions=list(leaves),
        variable_names=names,
        combine=dynamic_template_combine(masks, leaves),
    )
    print("PySR settings source: config.py")
    print(
        "Live PySR equations: "
        f"{os.path.join(planned_run_directory, 'hall_of_fame.csv')}"
    )
    print(
        "Final equations: "
        f"{os.path.join(outdir, 'staged_cumulant_equation.log')}"
    )
    print(
        "Search timing: "
        f"{os.path.join(outdir, 'staged_cumulant_timing.log')}"
    )
    started = time.perf_counter()
    try:
        model = _fit_symbolic_regression(
            X[train_rows], y[train_rows],
            variable_names=names,
            weights=_balanced_class_weights(
                metadata["leaf"][train_rows]
            ),
            output_directory=pysr_output_root,
            run_id=run_id,
            print_settings=True,
            deterministic=pysr_settings["random_state"] is not None,
            expression_spec=template,
        )
        elapsed = time.perf_counter() - started
        row = model.get_best()
        native = str(row["equation"])
        named_raw = _clean_template_equation(native, snap=False)
        clean = _clean_template_equation(native, snap=True)
        raw_leaves = parse_staged_template_leaves(named_raw, leaves)
        clean_leaves = parse_staged_template_leaves(clean, leaves)
        raw_expression = compose_staged_cumulant_expression(
            masks, raw_leaves
        )
        clean_expression = compose_staged_cumulant_expression(
            masks, clean_leaves
        )
        model_prediction = np.asarray(model.predict(X), dtype=float)
        clean_prediction = evaluate_index_expression(
            clean_expression, X, names
        )
        raw_composition = _continuous_expression_metrics(
            raw_expression, X, model_prediction, names
        )
        output_directory = getattr(model, "output_directory_", None)
        run_id = getattr(model, "run_id_", None)
        run_directory = (
            os.path.join(str(output_directory), str(run_id))
            if output_directory is not None and run_id is not None else None
        )
        hall_source = (
            os.path.join(run_directory, "hall_of_fame.csv")
            if run_directory is not None else None
        )
        hall_path = os.path.join(outdir, "pysr_hall_of_fame.csv")
        if hall_source is not None and os.path.isfile(hall_source):
            shutil.copy2(hall_source, hall_path)
        else:
            hall_path = hall_source
        result = {
            "raw": native,
            "named_raw": named_raw,
            "clean": clean,
            "raw_leaves": raw_leaves,
            "leaves": clean_leaves,
            "raw_expression": raw_expression,
            "clean_expression": clean_expression,
            "search_loss": float(row["loss"]),
            "elapsed_seconds": float(elapsed),
            "wall_seconds": float(time.perf_counter() - started),
            "pysr_run_directory": run_directory,
            "pysr_hall_of_fame": hall_path,
            "pysr_checkpoint": (
                os.path.join(run_directory, "checkpoint.pkl")
                if run_directory is not None else None
            ),
            "raw_model": {
                "train": _array_metrics(
                    model_prediction[train_rows], y[train_rows]
                ),
                "test": _array_metrics(
                    model_prediction[test_rows], y[test_rows]
                ),
                "full": _array_metrics(model_prediction, y),
                "test_by_leaf": _metrics_by_group(
                    model_prediction, y, metadata["leaf"], test_rows
                ),
                "test_by_pair": _metrics_by_group(
                    model_prediction, y, metadata["pair_leaf"], test_rows
                ),
            },
            "clean_expression_metrics": {
                "train": _array_metrics(
                    clean_prediction[train_rows], y[train_rows]
                ),
                "test": _array_metrics(
                    clean_prediction[test_rows], y[test_rows]
                ),
                "full": _array_metrics(clean_prediction, y),
                "test_by_leaf": _metrics_by_group(
                    clean_prediction, y, metadata["leaf"], test_rows
                ),
            },
            "raw_composition_vs_model": raw_composition,
        }
        payload["amplitude_search"] = result
        composition_error = raw_composition["max_abs_error"]
        payload["status"] = (
            "complete"
            if composition_error is not None and composition_error <= 1e-10
            else "composition_validation_failed"
        )
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as exc:
        payload["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        )
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_results(outdir, payload)
        raise

    json_path, log_path = _write_results(outdir, payload)
    print(f"  [staged-final raw]   {result['raw_expression']}")
    print(f"  [staged-final clean] {result['clean_expression']}")
    print(
        "  [staged-final] empirical test MAE/NRMSE: "
        f"{result['raw_model']['test']['mae']:.3e}/"
        f"{result['raw_model']['test']['normalized_rmse']:.3e}"
    )
    print(f"  [staged-final] elapsed: {result['elapsed_seconds']:.1f} s")
    print(f"  [staged-final] PySR run: {result['pysr_run_directory']}")
    print(f"  [staged-final] Hall of fame: {result['pysr_hall_of_fame']}")
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    print(f"Wrote {os.path.join(outdir, 'staged_cumulant_timing.log')}")
    return payload
