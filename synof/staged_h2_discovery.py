"""One-command staged discovery of the off-diagonal H2 cumulant law.

Stage 1 learns the J/K/L tensor-support masks from Kronecker features.  The
learned masks are then certified and Boolean-minimized on the physically
consistent equality domain.  Stage 2 freezes those masks in one PySR template
and jointly learns the three occupation amplitudes.  The final expression is
assembled algebraically and independently certified; it is not refitted.
"""

from itertools import product
import json
import os

import numpy as np
import sympy as sp
from sympy.logic.boolalg import And, Not, Or

from synof import config as cfg
from synof.h2_strategy_tests import (
    SEARCH_PROTOCOLS,
    _class_max_errors,
    _compose_channel_expression,
    _run_template,
    _unique_h2_topology_rows,
    build_transfer_validation_oracle,
)
from synof.index_discovery import (
    KRONECKER_FEATURE_NAMES,
    SELECTOR_NAMES,
    _continuous_expression_metrics,
    _expression_metrics,
    _metrics_by_selector,
    build_index_discovery_dataset,
    build_indexed_h2_cumulant_dataset,
    evaluate_index_expression,
    _run_one_encoding,
)
from synof.regression import load_regression_data
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory, get_calculation_name


SCHEMA_VERSION = 1
DEFAULT_TOLERANCE = 1e-10


def _boolean_to_arithmetic(expression):
    """Translate a minimized Boolean expression to 0/1 arithmetic."""
    if expression == sp.true:
        return sp.Integer(1)
    if expression == sp.false:
        return sp.Integer(0)
    if isinstance(expression, sp.Symbol):
        return expression
    if isinstance(expression, Not):
        return 1 - _boolean_to_arithmetic(expression.args[0])
    if isinstance(expression, And):
        return sp.prod(_boolean_to_arithmetic(arg) for arg in expression.args)
    if isinstance(expression, Or):
        terms = [_boolean_to_arithmetic(arg) for arg in expression.args]
        return 1 - sp.prod(1 - term for term in terms)
    raise TypeError(f"unsupported Boolean expression: {expression!r}")


def _boolean_minimize_mask(
        expression, validation_norb, tolerance=DEFAULT_TOLERANCE):
    """Minimize a learned mask on all physically consistent delta patterns."""
    features, _, names, _ = build_index_discovery_dataset(
        validation_norb, encoding="kronecker"
    )
    consistent = np.unique(features.astype(int), axis=0)
    values = evaluate_index_expression(expression, consistent, names)
    rounded = np.rint(values).astype(int)
    if np.max(np.abs(values - rounded)) > float(tolerance):
        raise ValueError("learned mask is not binary on the consistent domain")

    all_binary = np.asarray(list(product((0, 1), repeat=len(names))), dtype=int)
    consistent_keys = {tuple(row) for row in consistent}
    dont_cares = [
        row.tolist() for row in all_binary
        if tuple(row) not in consistent_keys
    ]
    minterms = [
        row.tolist() for row, value in zip(consistent, rounded)
        if value == 1
    ]
    symbols = sp.symbols(" ".join(names))
    boolean = sp.SOPform(symbols, minterms, dont_cares)
    arithmetic = _boolean_to_arithmetic(boolean)
    return str(boolean), str(arithmetic)


def freeze_index_masks(
        index_payload, validation_norb=4, tolerance=DEFAULT_TOLERANCE):
    """Certify and Boolean-minimize learned J/K/L mask expressions.

    No reference expression is substituted on failure.  An imperfect learned
    mask aborts the staged pipeline before occupation-amplitude fitting.
    """
    if int(validation_norb) < 4:
        raise ValueError("validation_norb must be >= 4 to cover all partitions")
    features, targets, names, _ = build_index_discovery_dataset(
        int(validation_norb), encoding="kronecker"
    )
    if names != list(KRONECKER_FEATURE_NAMES):
        raise AssertionError("unexpected Kronecker feature order")

    frozen, records = {}, {}
    learned = index_payload.get("expressions", {})
    for column, selector in enumerate(SELECTOR_NAMES):
        if selector not in learned:
            raise ValueError(f"missing learned {selector} mask")
        raw = str(learned[selector]["raw"])
        clean = str(learned[selector]["clean"])
        learned_metrics = _expression_metrics(
            clean, features, targets[:, column], names
        )
        if (
            learned_metrics["evaluation_error"] is not None
            or learned_metrics["classification_accuracy"] != 1.0
            or learned_metrics["max_abs_error"] is None
            or learned_metrics["max_abs_error"] > float(tolerance)
        ):
            raise ValueError(
                f"learned {selector} mask failed certification: "
                f"{learned_metrics}"
            )

        boolean, arithmetic = _boolean_minimize_mask(
            clean, int(validation_norb), tolerance=float(tolerance)
        )
        frozen_metrics = _expression_metrics(
            arithmetic, features, targets[:, column], names
        )
        if (
            frozen_metrics["evaluation_error"] is not None
            or frozen_metrics["classification_accuracy"] != 1.0
            or frozen_metrics["max_abs_error"] is None
            or frozen_metrics["max_abs_error"] > float(tolerance)
        ):
            raise ValueError(
                f"minimized {selector} mask failed certification: "
                f"{frozen_metrics}"
            )
        frozen[selector] = arithmetic
        records[selector] = {
            "raw": raw,
            "clean": clean,
            "learned_metrics": learned_metrics,
            "boolean_minimized": boolean,
            "frozen_arithmetic": arithmetic,
            "frozen_metrics": frozen_metrics,
            "pysr_run_directory": learned[selector].get(
                "pysr_run_directory"
            ),
        }

    mask_matrix = np.column_stack([
        evaluate_index_expression(frozen[name], features, names)
        for name in SELECTOR_NAMES
    ])
    if np.any(mask_matrix.sum(axis=1) > 1.0 + float(tolerance)):
        raise ValueError("frozen J/K/L masks are not disjoint")
    return frozen, records


def parse_template_amplitudes(expression):
    """Extract J/K/L leaf expressions from PySR's saved template equation."""
    amplitudes = {}
    for assignment in str(expression).split(";"):
        left, right = assignment.split("=", 1)
        leaf = left.strip().split("(", 1)[0]
        if leaf not in ("fJ", "fK", "fL"):
            raise ValueError(f"unexpected template leaf {leaf!r}")
        amplitudes[leaf[1:]] = right.strip()
    missing = set(SELECTOR_NAMES) - set(amplitudes)
    if missing:
        raise ValueError(f"missing template amplitudes: {sorted(missing)}")
    return amplitudes


def _write_manifest(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "staged_cumulant_results.json")
    temporary = f"{path}.tmp"
    with open(temporary, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(temporary, path)

    log_path = os.path.join(outdir, "staged_cumulant_equation.log")
    with open(log_path, "w") as fh:
        for selector in SELECTOR_NAMES:
            result = payload.get("phase1_masks", {}).get(selector)
            if result is not None:
                fh.write(
                    f"Mask_learned[{selector}] = {result['clean']}\n"
                    f"Mask_frozen[{selector}] = "
                    f"{result['frozen_arithmetic']}\n"
                )
        phase2 = payload.get("phase2_amplitudes")
        if phase2 is not None:
            fh.write(f"Template_raw = {phase2['raw']}\n")
            fh.write(f"Template_clean = {phase2['clean']}\n")
        final = payload.get("final")
        if final is not None:
            fh.write(f"Delta_final = {final['expression']}\n")
            fh.write(
                f"full_max_abs_error = {final['full']['max_abs_error']}\n"
                f"transfer_max_abs_error = "
                f"{final['transfer']['max_abs_error']}\n"
                f"diagonal_guard_max_abs_error = "
                f"{final['diagonal_guard']['max_abs_error']}\n"
            )
    return path, log_path


def run_staged_h2_discovery(
        molecule=None, validation_norb=4, seed=0,
        tolerance=DEFAULT_TOLERANCE):
    """Learn masks, freeze them, and recover one final H2 cumulant law."""
    if molecule is None:
        molecule = cfg.MOLECULE
    if int(validation_norb) < 4:
        raise ValueError("validation_norb must be >= 4")

    n_data, rdm2_no_data, norb = load_regression_data(molecule=molecule)
    if norb != 2:
        raise ValueError(
            "The first staged functional test is H2-only; set MOLECULE='H2' "
            "or pass molecule='H2'"
        )
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule
    )
    outdir = os.path.join(
        calculation_dir, "index_discovery", "staged_cumulant"
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "staged_H2_mask_then_amplitude_discovery",
        "dataset": dataset,
        "geometry_mode": molecule,
        "status": "running_phase1_masks",
        "seed": int(seed),
        "validation_norb": int(validation_norb),
        "success_tolerance": float(tolerance),
        "normalization": "Delta=(Gamma-Gamma0)/2; n=occupation_spin_summed/2",
        "p_equals_q_policy": (
            "all-equal physical diagonal elements are skipped; the final "
            "off-diagonal extension is checked to vanish there"
        ),
        "phase1_masks": {},
        "phase2_amplitudes": None,
        "final": None,
    }
    _write_manifest(outdir, payload)

    try:
        index_result = _run_one_encoding(
            molecule, norb, "kronecker", int(validation_norb)
        )
        frozen_masks, mask_records = freeze_index_masks(
            index_result,
            validation_norb=int(validation_norb),
            tolerance=float(tolerance),
        )
        payload["phase1_masks"] = mask_records
        payload["frozen_masks"] = frozen_masks
        payload["phase1_artifact"] = os.path.join(
            calculation_dir, "index_discovery", "kronecker",
            "index_mask_expressions.json",
        )
        payload["status"] = "running_phase2_amplitudes"
        _write_manifest(outdir, payload)

        X, y, names, metadata = build_indexed_h2_cumulant_dataset(
            n_data, rdm2_no_data
        )
        rows = _unique_h2_topology_rows(metadata)
        oracle = build_transfer_validation_oracle()
        phase2 = _run_template(
            X, y, metadata, rows, oracle,
            os.path.join(outdir, "pysr_runs"), int(seed),
            masks=frozen_masks,
        )
        amplitudes = parse_template_amplitudes(phase2["clean"])
        final_expression = _compose_channel_expression(
            amplitudes, masks=frozen_masks
        )
        full_metrics = _continuous_expression_metrics(
            final_expression, X, y, names
        )
        transfer_metrics = _continuous_expression_metrics(
            final_expression, oracle["X"], oracle["y"],
            oracle["feature_names"],
        )
        guard_metrics = _continuous_expression_metrics(
            final_expression, oracle["guard_X"], oracle["guard_y"],
            oracle["feature_names"],
        )
        final = {
            "expression": final_expression,
            "amplitudes": amplitudes,
            "full": full_metrics,
            "full_by_selector": _metrics_by_selector(
                final_expression, X, y, names, metadata["selector"]
            ),
            "transfer": transfer_metrics,
            "transfer_by_selector": _class_max_errors(
                final_expression, oracle["X"], oracle["y"],
                oracle["feature_names"], oracle["labels"],
            ),
            "diagonal_guard": guard_metrics,
        }
        maxima = (
            full_metrics["max_abs_error"],
            transfer_metrics["max_abs_error"],
            guard_metrics["max_abs_error"],
        )
        final["analytical_success"] = (
            phase2["analytical_success"]
            and all(
                value is not None and value <= float(tolerance)
                for value in maxima
            )
        )
        payload["phase2_search_protocol"] = SEARCH_PROTOCOLS["template"]
        payload["phase2_amplitudes"] = phase2
        payload["final"] = final
        payload["status"] = (
            "complete" if final["analytical_success"] else "validation_failed"
        )
        json_path, log_path = _write_manifest(outdir, payload)
    except BaseException as exc:
        payload["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        )
        payload["error"] = f"{type(exc).__name__}: {exc}"
        _write_manifest(outdir, payload)
        raise

    print(f"  [staged-final] {final_expression}")
    print(
        "  [staged-final] transfer max error: "
        f"{transfer_metrics['max_abs_error']:.3e}"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    return payload
