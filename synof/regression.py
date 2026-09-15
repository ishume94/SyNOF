import os
import re
import inspect
import json
import shutil
import time
import numpy as np
import sympy as sp
from datetime import datetime, timezone
from fractions import Fraction

from synof.utils import get_calculation_directory, get_calculation_name
from synof.template import TEMPLATE, generate_atom_geometry
from natsort import natsorted
from synof import config as cfg

RDM2_SYM_TOL = cfg.RDM2_SYM_TOL
# Occupations below this are numerically empty and carry no correlation, so
# they stay out of a single-geminal subspace.
# Below this the pair-transfer element carries no usable sign information.
LS_SIGN_TOL = 1e-13

def _equivalent_indices(p, q, r, s):
    # Symmetries for spin-summed spatial 2-RDM in chemist's notation:
    # 1) swap within both pairs simultaneously: (p,q,r,s) -> (q,p,s,r)
    # 2) swap the pairs: (p,q,r,s) -> (r,s,p,q)
    return [
        (p, q, r, s),
        (q, p, s, r),
        (r, s, p, q),
        (s, r, q, p),
    ]


def _canonical_indices(p, q, r, s):
    return min(_equivalent_indices(p, q, r, s))


def rdm2_symmetry_groups(norb):
    """
    Build symmetry groups assuming:
      - simultaneous swap within pairs: (p,q,r,s) == (q,p,s,r)
      - pair exchange: (p,q,r,s) == (r,s,p,q)
    Returns: (unique_indices, groups) where groups is a list of index tuples.
    """
    groups = {}
    for p in range(norb):
        for q in range(norb):
            for r in range(norb):
                for s in range(norb):
                    canon = _canonical_indices(p, q, r, s)
                    groups.setdefault(canon, []).append((p, q, r, s))
    unique = sorted(groups.keys())
    group_list = [groups[idx] for idx in unique]
    return unique, group_list


def check_rdm2_symmetry(rdm2, tol=RDM2_SYM_TOL):
    """
    Verify spin-summed spatial 2-RDM symmetry (chemist's notation):
      D[p,q,r,s] == D[q,p,s,r]  (swap within both pairs)
      D[p,q,r,s] == D[r,s,p,q]  (pair exchange / Hermitian)
    Returns (ok, stats_dict).
    """
    diff_pair_swap = np.max(np.abs(rdm2 - rdm2.transpose(0, 2, 1, 4, 3)))
    diff_pair_exchange = np.max(np.abs(rdm2 - rdm2.transpose(0, 3, 4, 1, 2)))
    stats = {
        "pair_swap": diff_pair_swap,
        "pair_exchange": diff_pair_exchange,
        "tol": tol,
    }
    ok = (diff_pair_swap <= tol) and (diff_pair_exchange <= tol)
    return ok, stats


def build_unique_targets(rdm2, groups):
    """
    Average over symmetry groups to create reduced targets.
    rdm2: (n_samples, norb, norb, norb, norb)
    Returns: (n_samples, n_unique)
    """
    n_samples = rdm2.shape[0]
    y_unique = np.zeros((n_samples, len(groups)))
    for i, group in enumerate(groups):
        vals = np.stack([rdm2[:, p, q, r, s] for (p, q, r, s) in group], axis=1)
        y_unique[:, i] = vals.mean(axis=1)
    return y_unique


def expand_unique_predictions(y_unique, norb, groups):
    """
    Expand reduced predictions back to full 2-RDM tensor.
    y_unique: (n_samples, n_unique)
    Returns: (n_samples, norb, norb, norb, norb)
    """
    n_samples = y_unique.shape[0]
    full = np.zeros((n_samples, norb, norb, norb, norb))
    for i, group in enumerate(groups):
        for (p, q, r, s) in group:
            full[:, p, q, r, s] = y_unique[:, i]
    return full


def expand_unique_equations(eq_unique, norb, groups):
    """
    Expand reduced equation list to full eq tensor.
    eq_unique: list/array of strings, length n_unique
    Returns: (norb, norb, norb, norb) object array
    """
    full = np.empty((norb, norb, norb, norb), dtype=object)
    for i, group in enumerate(groups):
        eq = eq_unique[i]
        for (p, q, r, s) in group:
            full[p, q, r, s] = eq
    return full


def output_predictions_to_tensor(y_pred, norb, symmetry_groups=None):
    """
    Convert a full output matrix back to the 2-RDM tensor shape.
    y_pred: (n_samples, n_outputs)
    """
    y_pred = np.asarray(y_pred)
    n_out = y_pred.shape[1] if y_pred.ndim == 2 else 1
    if n_out == norb**4:
        return y_pred.reshape(len(y_pred), norb, norb, norb, norb)

    if symmetry_groups is None:
        _, symmetry_groups = rdm2_symmetry_groups(norb)

    if n_out != len(symmetry_groups):
        raise ValueError(
            f"Predictions contain {n_out} outputs, but expected {norb**4} "
            f"or {len(symmetry_groups)} (symmetry-reduced)."
        )
    return expand_unique_predictions(y_pred, norb, symmetry_groups)


def output_equations_to_tensor(eq_strings, norb, symmetry_groups=None):
    """
    Convert a full list of output equations back to the 2-RDM tensor shape.
    """
    if len(eq_strings) == norb**4:
        return np.array(eq_strings, dtype=object).reshape(norb, norb, norb, norb)

    if symmetry_groups is None:
        _, symmetry_groups = rdm2_symmetry_groups(norb)

    if len(eq_strings) != len(symmetry_groups):
        raise ValueError(
            f"Equation list contains {len(eq_strings)} outputs, but expected {norb**4} "
            f"or {len(symmetry_groups)} (symmetry-reduced)."
        )
    return expand_unique_equations(eq_strings, norb, symmetry_groups)


def predict_2rdm_tensor(model, X, norb, symmetry_groups=None):
    """
    Numeric predictions from a fitted PySRRegressor, reshaped to 2-RDM tensors.
    X: (n_samples, n_features) e.g., occupations
    Returns: (n_samples, norb, norb, norb, norb)
    """
    y_pred = model.predict(X)
    n_out = y_pred.shape[1] if y_pred.ndim == 2 else 1
    if n_out == norb**4:
        return y_pred.reshape(len(X), norb, norb, norb, norb)

    if symmetry_groups is None:
        _, symmetry_groups = rdm2_symmetry_groups(norb)

    if n_out != len(symmetry_groups):
        raise ValueError(
            f"Model outputs {n_out} values, but expected {norb**4} "
            f"or {len(symmetry_groups)} (symmetry-reduced)."
        )
    return expand_unique_predictions(y_pred, norb, symmetry_groups)

def best_equations_tensor(model, norb, symmetry_groups=None):
    """
    Symbolic 'best' equations from PySR for each output, reshaped to a 4-D tensor.
    Returns: (norb, norb, norb, norb) array of strings (SymPy format).
    """
    eq_strings = best_equation_strings(model)
    return output_equations_to_tensor(eq_strings, norb, symmetry_groups)


def best_equation_strings(model):
    """
    Symbolic 'best' equations from PySR for each output as a flat string list.
    """
    # Helper to get best row (as Series-like) for output i
    def _best_row(i=None):
        # Preferred API
        try:
            row = model.get_best(i)
            # model.get_best may return a DataFrame row or dict-like
            return row
        except Exception:
            pass
        # Fallback to equations_ attribute
        eqs = model.equations_
        if isinstance(eqs, list):
            df = eqs[i]
        else:
            df = eqs
        return df.sort_values("loss").iloc[0]

    # Number of outputs
    try:
        n_out = model.nout_
    except Exception:
        # Infer from equations_ or last fit
        eqs = model.equations_
        n_out = len(eqs) if isinstance(eqs, list) else 1

    # Extract each best equation as a string (SymPy if available)
    eq_strings = []
    for i in range(n_out):
        row = _best_row(i if n_out > 1 else None)
        if isinstance(row, dict):
            sym = row.get("sympy_format") or row.get("equation") or str(row)
        else:
            # pandas Series
            sym = row["sympy_format"] if "sympy_format" in row else row.get("equation", str(row))
        eq_strings.append(str(sym))

    return eq_strings


def _recover_best_equation(model):
    """Reload a partially-fitted model's on-disk hall_of_fame and return its best
    equation string, or None if the search was cut short before writing anything.

    PySR streams hall_of_fame.csv to [output_directory_]/[run_id_] during the
    search, so after an interrupt (timeout kill, Ctrl-C) model.refresh() can pull
    the best-so-far even though model.fit() never returned.
    """
    if model is None:
        return None
    try:
        model.refresh()
        return best_equation_strings(model)[0]
    except Exception:
        return None


def _R_of_path(path):
    """R (Angstrom) parsed from a <mol>_<R>/ folder name, e.g. LiH_2_5000 -> 2.5."""
    mt = re.search(r"_(\d+)_(\d+)$", os.path.basename(os.path.dirname(path)))
    return float(f"{mt.group(1)}.{mt.group(2)}") if mt else None


def load_regression_data(molecule=None, rmin=None, rmax=None, basis=None):
    """Load occupations + NO-basis 2-RDMs for one molecule's R scan.

    molecule: MOLECULE-style name (e.g. "H4_linear") to read a system other than
    the configured one (its <mol>_calculations/ must already exist);
    None = the configured cfg.MOLECULE.
    rmin, rmax: keep only geometries with rmin <= R <= rmax (None = no bound).
    """
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    calc_base_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis
    )

    file_n_list = []
    file_rdm2_no_list = []

    for root, dirs, files in os.walk(calc_base_dir):
        for file in files:
            if file.endswith("_occ_spin_summed.npy"):
                file_n_list.append(os.path.join(root, file))
            elif file.endswith("_rdm2_no.npy"):
                file_rdm2_no_list.append(os.path.join(root, file))

    file_n_list = natsorted(file_n_list)
    file_rdm2_no_list = natsorted(file_rdm2_no_list)

    if rmin is not None or rmax is not None:
        lo = -np.inf if rmin is None else rmin
        hi = np.inf if rmax is None else rmax
        keep = [k for k in range(len(file_n_list))
                if (_R_of_path(file_n_list[k]) is not None
                    and lo <= _R_of_path(file_n_list[k]) <= hi)]
        file_n_list = [file_n_list[k] for k in keep]
        file_rdm2_no_list = [file_rdm2_no_list[k] for k in keep]
        print(f"R window [{lo},{hi}]: kept {len(file_n_list)} geometries")

    print(f"Found {len(file_n_list)} occupation files")
    print(f"Found {len(file_rdm2_no_list)} 2-RDM files")

    if not file_n_list or not file_rdm2_no_list:
        raise FileNotFoundError(
            f"Missing regression inputs under '{calc_base_dir}'. "
            "Run the calculation pipeline first."
        )

    n_data = np.array([np.load(fname) for fname in file_n_list])
    rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

    # Occupations are 1-RDM eigenvalues, so non-negative; eigh returns -1e-17
    # for empty orbitals, which makes sqrt(n_p*n_q) NaN and puts the exact law
    # out of reach of the search.
    stray = n_data[(n_data < 0.0) | (n_data > 2.0)]
    if stray.size:
        print(f"  clipped {stray.size} occupation(s) outside [0,2] into range "
              f"(worst {stray[np.argmax(np.abs(stray - np.clip(stray, 0.0, 2.0)))]:.3e})")
    n_data = np.clip(n_data, 0.0, 2.0)

    n_samples, norb, _, _, _ = rdm2_no_data.shape
    assert n_data.shape[0] == n_samples, "X and y sample counts differ"
    assert n_data.shape[1] == norb, "Occupations length must match norb"

    print(f"Data shape: {n_samples} samples, {norb} orbitals")
    return n_data, rdm2_no_data, norb


def prepare_regression_targets(rdm2_no_data, norb, tol=RDM2_SYM_TOL):
    sym_ok, sym_stats = check_rdm2_symmetry(rdm2_no_data, tol=tol)
    print(
        "2-RDM symmetry check (max |Δ|): "
        f"pair_swap={sym_stats['pair_swap']:.3e}, "
        f"pair_exchange={sym_stats['pair_exchange']:.3e} "
        f"(tol={sym_stats['tol']:.1e})"
    )
    print(f"2-RDM symmetry status: {'PASSED' if sym_ok else 'FAILED'}")

    symmetry_groups = None
    if sym_ok:
        _, symmetry_groups = rdm2_symmetry_groups(norb)
        y_reshaped = build_unique_targets(rdm2_no_data, symmetry_groups)
        print(
            f"Symmetry OK. Reducing outputs from {norb**4} to "
            f"{y_reshaped.shape[1]} unique elements."
        )
    else:
        y_reshaped = rdm2_no_data.reshape(rdm2_no_data.shape[0], norb**4)
        print("Symmetry check failed. Using full 2-RDM outputs.")

    return y_reshaped, symmetry_groups


def preprocess_regression_targets(y_reshaped):
    clean_small = bool(getattr(cfg, "CLEAN_SMALL", False))
    small_threshold = float(getattr(cfg, "SMALL_THRESHOLD", 1e-4))
    prune_all_r = bool(getattr(cfg, "PRUNE_ALL_R", False))
    all_r_threshold = float(getattr(cfg, "ALL_R_THRESHOLD", 1e-3))

    if small_threshold < 0:
        raise ValueError("SMALL_THRESHOLD must be >= 0.")
    if all_r_threshold < 0:
        raise ValueError("ALL_R_THRESHOLD must be >= 0.")

    y_processed = np.array(y_reshaped, copy=True)
    n_samples, n_outputs = y_processed.shape
    print("Applying regression target preprocessing...")
    print(f"  CLEAN_SMALL/SMALL_THRESHOLD: {clean_small}/{small_threshold:.3e}")
    print(f"  PRUNE_ALL_R/ALL_R_THRESHOLD: {prune_all_r}/{all_r_threshold:.3e}")

    if clean_small:
        small_mask = np.abs(y_processed) < small_threshold
        small_count = int(np.count_nonzero(small_mask))
        y_processed[small_mask] = 0.0
        print(
            f"  Zeroed {small_count} of {y_processed.size} target values "
            f"({100.0 * small_count / y_processed.size:.2f}%)."
        )

    inactive_mask = np.zeros(n_outputs, dtype=bool)
    if prune_all_r:
        inactive_mask = np.all(np.abs(y_processed) < all_r_threshold, axis=0)
        y_processed[:, inactive_mask] = 0.0
        inactive_count = int(np.count_nonzero(inactive_mask))
        print(
            f"  Pruned {inactive_count} of {n_outputs} outputs from SR "
            f"({100.0 * inactive_count / n_outputs:.2f}%)."
        )

    active_mask = ~inactive_mask
    print(
        f"  Active outputs for SR: {int(np.count_nonzero(active_mask))}/{n_outputs}"
    )
    return y_processed, active_mask


def _get_pysr_settings():
    model_selection = getattr(
        cfg, "MODEL_SELECTION", getattr(cfg, "PYSR_MODEL_SELECTION", "best")
    )
    elementwise_loss = getattr(
        cfg, "ELEMENTWISE_LOSS", getattr(cfg, "PYSR_ELEMENTWISE_LOSS", "L1DistLoss()")
    )
    progress = bool(getattr(cfg, "PROGRESS", getattr(cfg, "PYSR_PROGRESS", False)))
    update = bool(getattr(cfg, "UPDATE", getattr(cfg, "PYSR_UPDATE", False)))
    verbosity = int(getattr(cfg, "VERBOSITY", getattr(cfg, "PYSR_VERBOSITY", 1)))
    denoise = getattr(cfg, "DENOISE", getattr(cfg, "PYSR_DENOISE", False))
    select_k_features = getattr(
        cfg, "SELECT_K_FEATURES", getattr(cfg, "PYSR_SELECT_K_FEATURES", None)
    )
    precision = int(getattr(cfg, "PRECISION", getattr(cfg, "PYSR_PRECISION", 64)))
    binary_operators = getattr(
        cfg, "BINARY_OPERATORS", getattr(cfg, "PYSR_BINARY_OPERATORS", ["+", "-", "*", "/"])
    )
    custom_operators = getattr(
        cfg, "CUSTOM_OPERATORS", getattr(cfg, "PYSR_CUSTOM_OPERATORS", ["sqrt"])
    )
    maxsize = int(getattr(cfg, "MAXSIZE", getattr(cfg, "PYSR_MAXSIZE", 30)))
    maxdepth = int(getattr(cfg, "MAXDEPTH", getattr(cfg, "PYSR_MAXDEPTH", 20)))
    populations = int(getattr(cfg, "POPULATIONS", getattr(cfg, "PYSR_POPULATIONS", 200)))
    population_size = int(
        getattr(cfg, "POPULATION_SIZE", getattr(cfg, "PYSR_POPULATION_SIZE", 30))
    )
    niterations = int(getattr(cfg, "NITERATIONS", getattr(cfg, "PYSR_NITERATIONS", 10000)))
    timeout_hours = float(
        getattr(cfg, "TIMEOUT_HOURS", getattr(cfg, "PYSR_TIMEOUT_HOURS", 22.0))
    )
    early_stop_condition = getattr(
        cfg,
        "EARLY_STOP_CONDITION",
        getattr(cfg, "PYSR_EARLY_STOP_CONDITION", None),
    )
    warmup_maxsize_by = float(
        getattr(cfg, "WARMUP_MAXSIZE_BY", getattr(cfg, "PYSR_WARMUP_MAXSIZE_BY", 0.2 * 0.001))
    )
    procs = int(getattr(cfg, "PROCS", getattr(cfg, "PYSR_PROCS", 192)))
    random_state = getattr(cfg, "RANDOM_STATE", getattr(cfg, "PYSR_RANDOM_STATE", None))
    complexity_of_constants = getattr(cfg, "COMPLEXITY_OF_CONSTANTS", 1)
    complexity_of_variables = getattr(cfg, "COMPLEXITY_OF_VARIABLES", 1)
    complexity_of_operators = getattr(cfg, "COMPLEXITY_OF_OPERATORS", None)
    should_optimize_constants = bool(
        getattr(cfg, "SHOULD_OPTIMIZE_CONSTANTS", True)
    )
    batching = getattr(cfg, "BATCHING", "auto")
    batch_size = getattr(cfg, "BATCH_SIZE", None)

    if not (batching is True or batching is False or batching == "auto"):
        raise ValueError('BATCHING must be True, False, or "auto".')
    if batch_size is not None and (
        not isinstance(batch_size, (int, np.integer)) or batch_size < 1
    ):
        raise ValueError("BATCH_SIZE must be None or an integer >= 1.")
    if not isinstance(model_selection, str) or not model_selection:
        raise TypeError("MODEL_SELECTION must be a non-empty string.")
    if not isinstance(elementwise_loss, str) or not elementwise_loss:
        raise TypeError("ELEMENTWISE_LOSS must be a non-empty string.")
    if verbosity < 0:
        raise ValueError("VERBOSITY must be >= 0.")
    if not isinstance(denoise, (bool, np.bool_)):
        raise TypeError("DENOISE must be a boolean.")
    if select_k_features is not None and not isinstance(select_k_features, (int, np.integer)):
        raise TypeError("SELECT_K_FEATURES must be None or an integer.")
    if not isinstance(binary_operators, (list, tuple)):
        raise TypeError("BINARY_OPERATORS must be a list/tuple of operator strings.")
    if not isinstance(custom_operators, (list, tuple)):
        raise TypeError(
            "CUSTOM_OPERATORS must be a list/tuple of PySR unary operator names."
        )
    if select_k_features is not None and select_k_features <= 0:
        raise ValueError("SELECT_K_FEATURES must be > 0 when set.")
    if precision <= 0:
        raise ValueError("PRECISION must be > 0.")
    if maxsize <= 0:
        raise ValueError("MAXSIZE must be > 0.")
    if maxdepth <= 0:
        raise ValueError("MAXDEPTH must be > 0.")
    if populations <= 0:
        raise ValueError("POPULATIONS must be > 0.")
    if population_size <= 0:
        raise ValueError("POPULATION_SIZE must be > 0.")
    if niterations <= 0:
        raise ValueError("NITERATIONS must be > 0.")
    if timeout_hours <= 0:
        raise ValueError("TIMEOUT_HOURS must be > 0.")
    if early_stop_condition is not None and (
        not isinstance(early_stop_condition, str) or not early_stop_condition
    ):
        raise TypeError("EARLY_STOP_CONDITION must be None or a non-empty string.")
    if warmup_maxsize_by < 0:
        raise ValueError("WARMUP_MAXSIZE_BY must be >= 0.")
    if procs <= 0:
        raise ValueError("PROCS must be > 0.")
    for name, value in (("COMPLEXITY_OF_CONSTANTS", complexity_of_constants),
                        ("COMPLEXITY_OF_VARIABLES", complexity_of_variables)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1.")
    if complexity_of_operators is not None:
        if not isinstance(complexity_of_operators, dict):
            raise TypeError(
                "COMPLEXITY_OF_OPERATORS must be None or a dict mapping "
                "operator strings to their complexity."
            )
        for op, value in complexity_of_operators.items():
            if not isinstance(value, (int, float)) or value < 1:
                raise ValueError(
                    f"COMPLEXITY_OF_OPERATORS['{op}'] must be a number >= 1."
                )

    timeout_seconds = int(round(timeout_hours * 3600.0))

    return {
        "model_selection": model_selection,
        "elementwise_loss": elementwise_loss,
        "progress": progress,
        "update": update,
        "verbosity": verbosity,
        "denoise": bool(denoise),
        "select_k_features": None if select_k_features is None else int(select_k_features),
        "precision": precision,
        "binary_operators": list(binary_operators),
        "unary_operators": list(custom_operators),
        "maxsize": maxsize,
        "maxdepth": maxdepth,
        "populations": populations,
        "population_size": population_size,
        "niterations": niterations,
        "timeout_hours": timeout_hours,
        "timeout_in_seconds": timeout_seconds,
        "early_stop_condition": early_stop_condition,
        "warmup_maxsize_by": warmup_maxsize_by,
        "procs": procs,
        "random_state": random_state,
        "complexity_of_constants": int(complexity_of_constants),
        "complexity_of_variables": int(complexity_of_variables),
        "complexity_of_operators": complexity_of_operators,
        "should_optimize_constants": should_optimize_constants,
        "batching": batching,
        "batch_size": None if batch_size is None else int(batch_size),
    }


def _print_pysr_settings(settings):
    print(f"  PySR model_selection: {settings['model_selection']}")
    print(f"  PySR elementwise_loss: {settings['elementwise_loss']}")
    print(f"  PySR progress/update: {settings['progress']}/{settings['update']}")
    print(f"  PySR verbosity: {settings['verbosity']}")
    print(f"  PySR denoise: {settings['denoise']}")
    print(f"  PySR select_k_features: {settings['select_k_features']}")
    print(f"  PySR precision: {settings['precision']}")
    print(f"  PySR binary operators: {settings['binary_operators']}")
    print(f"  PySR unary operators: {settings['unary_operators']}")
    print(f"  PySR maxsize/maxdepth: {settings['maxsize']}/{settings['maxdepth']}")
    print(
        f"  PySR populations/population_size: "
        f"{settings['populations']}/{settings['population_size']}"
    )
    print(f"  PySR niterations: {settings['niterations']}")
    print(
        f"  PySR timeout: {settings['timeout_hours']:.2f} h "
        f"({settings['timeout_in_seconds']} s)"
    )
    print(f"  PySR early_stop_condition: {settings['early_stop_condition']}")
    print(f"  PySR warmup_maxsize_by: {settings['warmup_maxsize_by']}")
    print(f"  PySR procs: {settings['procs']}")
    print(f"  PySR complexity_of_constants: {settings['complexity_of_constants']}")
    print(f"  PySR complexity_of_variables: {settings['complexity_of_variables']}")
    print(f"  PySR complexity_of_operators: {settings['complexity_of_operators']}")
    print(
        "  PySR should_optimize_constants: "
        f"{settings['should_optimize_constants']}"
    )
    print(
        f"  PySR batching: {settings['batching']}  "
        f"batch_size: {settings['batch_size'] if settings['batch_size'] is not None else 'auto'}"
    )
    if settings["random_state"] is None:
        print("  PySR execution: parallel/stochastic")
    else:
        print(
            "  PySR execution: serial/deterministic "
            f"(seed={settings['random_state']})"
        )


def _fit_symbolic_regression(X, Y, loss_function=None, variable_names=None,
                             extra_unary_operators=None, binary_operators=None,
                             weights=None, sink=None, print_settings=True,
                             output_directory=None, run_id=None,
                             expression_spec=None, loss_function_expression=None,
                             guesses=None):
    # Import lazily so diagnostics and expression post-processing do not start
    # Julia when no symbolic-regression fit is requested.
    from pysr import PySRRegressor

    print("Fitting PySR model...")
    settings = _get_pysr_settings()
    if binary_operators is not None:
        settings["binary_operators"] = list(binary_operators)
    if extra_unary_operators:
        merged = list(settings["unary_operators"])
        for op in extra_unary_operators:
            if op not in merged:
                merged.append(op)
        settings["unary_operators"] = merged
    if print_settings:
        _print_pysr_settings(settings)

    kwargs = dict(
        model_selection=settings["model_selection"],
        progress=settings["progress"],
        update=settings["update"],
        verbosity=settings["verbosity"],
        denoise=settings["denoise"],
        select_k_features=settings["select_k_features"],
        precision=settings["precision"],
        binary_operators=settings["binary_operators"],
        unary_operators=settings["unary_operators"],
        maxsize=settings["maxsize"],
        maxdepth=settings["maxdepth"],
        populations=settings["populations"],
        population_size=settings["population_size"],
        niterations=settings["niterations"],
        timeout_in_seconds=settings["timeout_in_seconds"],
        early_stop_condition=settings["early_stop_condition"],
        # Warmup until 2% finished:
        warmup_maxsize_by=settings["warmup_maxsize_by"],
        random_state=settings["random_state"],
    )

    # Complexity accounting. Raising complexity_of_constants makes every fitted
    # number cost more of the size budget, so the Pareto front favours laws
    # built from the features (-2*n_p*n_q) over numerically tuned ones
    # (n_p*n_q/(-0.50000475)). Passed only when the installed PySR accepts them,
    # so an older version degrades instead of failing a long run.
    supported = set(inspect.signature(PySRRegressor.__init__).parameters)
    optional = {
        "complexity_of_constants": settings["complexity_of_constants"],
        "complexity_of_variables": settings["complexity_of_variables"],
        "should_optimize_constants": settings["should_optimize_constants"],
    }
    # "auto" means "leave it to PySR": older versions type this keyword as
    # Union{Nothing,Bool} and reject the string, so omit it rather than pass it.
    if settings["batching"] != "auto":
        optional["batching"] = bool(settings["batching"])
        if settings["batch_size"] is not None:
            optional["batch_size"] = settings["batch_size"]
    if settings["complexity_of_operators"] is not None:
        optional["complexity_of_operators"] = settings["complexity_of_operators"]
    if guesses is not None:
        # Added in PySR 2.0.0a2; dropped with a warning on older versions.
        optional["guesses"] = guesses
    for name, value in optional.items():
        if name in supported:
            kwargs[name] = value
        else:
            print(f"  WARNING: installed PySR ignores '{name}'")

    if loss_function is None and loss_function_expression is not None:
        # Full-dataset loss: needed for anything that sums across rows, e.g. the
        # trace condition. Replaces elementwise_loss; weights are applied inside
        # the Julia snippet rather than by PySR.
        kwargs["loss_function_expression"] = loss_function_expression
        if settings["random_state"] is None:
            kwargs["parallelism"] = "multiprocessing"
            kwargs["procs"] = settings["procs"]
        else:
            kwargs["parallelism"] = "serial"
            kwargs["deterministic"] = True
    elif loss_function is None:
        kwargs["elementwise_loss"] = settings["elementwise_loss"]
        if settings["random_state"] is None:
            kwargs["parallelism"] = "multiprocessing"
            kwargs["procs"] = settings["procs"]
        else:
            kwargs["parallelism"] = "serial"
            kwargs["deterministic"] = True
    else:
        run_root = os.path.join(_trajectory_outdir(), "pysr_runs")
        shutil.rmtree(run_root, ignore_errors=True)
        kwargs["loss_function"] = loss_function
        kwargs["parallelism"] = "serial"
        kwargs["deterministic"] = True
        if kwargs["random_state"] is None:
            kwargs["random_state"] = 0
        kwargs["output_directory"] = run_root
        kwargs["run_id"] = "trajectory"
        print("  [trajectory] logged L1 loss_function + deterministic serial")

    if expression_spec is not None:
        # Template fits combine several sub-expressions under one loss, so
        # nested-operator limits keyed to a single tree do not apply.
        kwargs["expression_spec"] = expression_spec
    if "sqrt" in settings["unary_operators"]:
        kwargs["nested_constraints"] = {"sqrt": {"sqrt": 0}}
    if output_directory is not None:
        kwargs["output_directory"] = os.fspath(output_directory)
    if run_id is not None:
        kwargs["run_id"] = str(run_id)

    model = PySRRegressor(**kwargs)
    if sink is not None:
        sink["model"] = model
    fit_kwargs = {}
    if variable_names is not None:
        fit_kwargs["variable_names"] = variable_names
    if weights is not None:
        fit_kwargs["weights"] = weights
    model.fit(X, Y, **fit_kwargs)
    print("PySR fitting complete!")
    return model


def _trajectory_outdir():
    """Folder holding the trajectory artifacts that make_trajectory_plot.py reads."""
    mol_name = get_calculation_name(TEMPLATE)
    return os.path.join(f"{mol_name}_calculations", "plots", "search_trajectory")


def _trajectory_logging_loss(targets, tol=1e-6):
    """Build a Julia L1 loss that appends each candidate's loss to the matching
    element's log file.

    `targets` is a list of (log_path, y_vector). In a multi-output fit each
    output is searched with its own single-output `dataset`, so we identify which
    element is being evaluated by value-matching `dataset.y` against that
    element's (symmetry-averaged) target column.
    """
    blocks = []
    for log_path, yvec in targets:
        vec_lit = "[" + ", ".join(repr(float(v)) for v in yvec) + "]"
        blocks.append(
            f"        if length(dataset.y) == {len(yvec)} && "
            f"maximum(abs.(dataset.y .- {vec_lit})) < {tol!r}\n"
            f"            open(raw\"{log_path}\", \"a\") do io\n"
            "                println(io, loss)\n"
            "            end\n"
            "        end\n"
        )
    body = "".join(blocks)
    return (
        "function synof_traj_loss(tree, dataset::Dataset{T,L}, options)::L where {T,L}\n"
        "    prediction, complete = eval_tree_array(tree, dataset.X, options)\n"
        "    if !complete\n"
        "        return L(Inf)\n"
        "    end\n"
        "    loss = sum(abs.(prediction .- dataset.y)) / dataset.n\n"
        "    if isfinite(loss)\n"
        f"{body}"
        "    end\n"
        "    return loss\n"
        "end"
    )


def _setup_trajectory_logging(y_processed, active_mask, norb):
    """Prepare per-element log files + the logging loss for cfg.TRAJECTORY_ELEMENTS.

    Returns (targets, loss_function_str), or (None, None) if nothing is loggable.
    """
    elements = list(getattr(
        cfg, "TRAJECTORY_ELEMENTS",
        [(2, 1, 2, 1), (1, 3, 1, 3), (3, 1, 3, 1), (1, 2, 1, 2)],
    ))
    if bool(getattr(cfg, "DENOISE", False)):
        print("  [trajectory] WARNING: DENOISE=True changes y; trajectory "
              "value-matching may fail. Disable DENOISE for trajectory logging.")

    outdir = _trajectory_outdir()
    os.makedirs(outdir, exist_ok=True)

    # Column order of y_processed matches rdm2_symmetry_groups(norb)'s `unique`.
    unique, _ = rdm2_symmetry_groups(norb)
    col_of_canon = {canon: i for i, canon in enumerate(unique)}

    targets = []
    for el in elements:
        if len(el) != 4:
            raise ValueError(
                f"TRAJECTORY_ELEMENTS entry {el!r} must have exactly 4 indices (p,q,r,s)."
            )
        p, q, r, s = el
        idx_u = col_of_canon.get(_canonical_indices(p, q, r, s))
        if idx_u is None:
            raise ValueError(
                f"TRAJECTORY_ELEMENTS contains Γ[{p},{q},{r},{s}], which is not a valid "
                f"2-RDM element for {get_calculation_name(TEMPLATE)} (norb={norb}); valid "
                f"orbital indices are 0..{norb - 1}."
            )
        if not active_mask[idx_u]:
            print(f"  [trajectory] skip Γ[{p},{q},{r},{s}] (column pruned from regression)")
            continue
        tag = f"{p}_{q}_{r}_{s}"
        log_path = os.path.abspath(os.path.join(outdir, f"traj_{tag}.log"))
        open(log_path, "w").close()  # truncate stale data
        targets.append({
            "pqrs": [p, q, r, s],
            "tag": tag,
            "log": log_path,
            "npy": f"traj_{tag}.npy",
            "yvec": [float(v) for v in y_processed[:, idx_u]],
        })

    if not targets:
        print("  [trajectory] no loggable elements; trajectory logging disabled.")
        return None, None

    loss = _trajectory_logging_loss([(t["log"], t["yvec"]) for t in targets])
    print(f"  [trajectory] logging {len(targets)} element(s): "
          f"{', '.join(t['tag'] for t in targets)}")
    return targets, loss


def _finalize_trajectory_logging(targets, eq_tensor):
    """Convert each element's log -> traj_<tag>.npy and write trajectory_manifest.json."""
    outdir = _trajectory_outdir()
    manifest = {
        "molecule": get_calculation_name(TEMPLATE),
        "niter": int(getattr(cfg, "NITERATIONS", 0)),
        "elements": [],
    }
    for t in targets:
        vals = []
        with open(t["log"]) as fh:
            for line in fh:
                try:
                    v = float(line)
                except ValueError:
                    continue
                if np.isfinite(v):
                    vals.append(v)
        losses = np.array(vals, dtype=float)
        np.save(os.path.join(outdir, t["npy"]), losses)
        try:
            os.remove(t["log"])  # superseded by the .npy
        except OSError:
            pass
        p, q, r, s = t["pqrs"]
        eq = str(eq_tensor[p, q, r, s])
        best_loss = float(losses.min()) if losses.size else float("nan")
        manifest["elements"].append({
            "pqrs": [p, q, r, s],
            "tag": t["tag"],
            "npy": t["npy"],
            "equation": eq,
            "best_loss": best_loss,
            "n_candidates": int(losses.size),
        })
        print(f"  [trajectory] {t['tag']}: {losses.size} candidates, "
              f"best {best_loss:.3e}, eq = {eq}")
    manifest_path = os.path.join(outdir, "trajectory_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  [trajectory] wrote {manifest_path}")


def hf_rdm2(n_data):
    """Mean-field part of the spin-summed 2-RDM in the NO basis, built from the
    FCI occupations. PySCF chemist ordering D[p,q,r,s] = <a_p+ a_r+ a_s a_q>:
    HF[p,q,r,s] = n_p n_r (d_pq d_rs - d_ps d_qr / 2).
    """
    d = np.eye(n_data.shape[1])
    coul = np.einsum("ap,ar,pq,rs->apqrs", n_data, n_data, d, d)
    exch = np.einsum("ap,ar,ps,qr->apqrs", n_data, n_data, d, d)
    return coul - 0.5 * exch


def _hf_term_string(p, q, r, s):
    if p == q == r == s:
        return f"n{p}*n{p}/2"
    if p == q and r == s:
        return f"n{p}*n{r}"
    if p == s and q == r:
        return f"-n{p}*n{q}/2"
    return ""


def _compose_fallback(pqrs, delta_eq):
    """Plain-string composition, used only when sympy cannot parse the law."""
    hf = _hf_term_string(*pqrs)
    d = str(delta_eq).strip()
    try:
        if float(d) == 0.0:
            d = ""
    except ValueError:
        pass
    if not hf:
        return d if d else "0"
    if not d:
        return hf
    return f"{hf} + ({d})"


def _hf_expr(p, q, r, s):
    n = lambda i: sp.Symbol(f"n{i}")
    if p == q == r == s:
        return n(p) * n(p) / 2
    if p == q and r == s:
        return n(p) * n(r)
    if p == s and q == r:
        return -n(p) * n(q) / 2
    return sp.Integer(0)


def _index_set_groups(col_indices, active_mask):
    """Group active output columns by the set of orbital indices they involve,
    so each group is fitted with only its own occupations as features."""
    groups = {}
    for col, pqrs in enumerate(col_indices):
        if not active_mask[col]:
            continue
        groups.setdefault(tuple(sorted(set(pqrs))), []).append(col)
    return groups


def _snap_constant(c, tol):
    if abs(c) <= tol:
        return sp.Integer(0)
    r = round(c)
    if r != 0 and abs(c - r) <= tol * max(1.0, abs(c)):
        return sp.Integer(int(r))
    fr = Fraction(c).limit_denominator(16)
    if fr != 0 and abs(c - float(fr)) <= tol * max(1.0, abs(c)):
        return sp.Rational(fr.numerator, fr.denominator)
    return None


def _expression_l1_loss(eq_str, X, names, y):
    """Mean |prediction - target| of an expression on the data it was fitted to.

    Returns None when the expression cannot be parsed or evaluated, so a failed
    measurement is reported as missing rather than as a suspiciously good score.
    """
    try:
        syms = [sp.Symbol(nm) for nm in names]
        f = sp.lambdify(syms, sp.sympify(eq_str, locals=dict(zip(names, syms))),
                        "numpy")
        pred = np.asarray(f(*[X[:, k] for k in range(X.shape[1])]), dtype=float)
        if pred.ndim == 0:
            pred = np.full(y.shape, float(pred))
        if pred.shape != y.shape or not np.all(np.isfinite(pred)):
            return None
        return float(np.mean(np.abs(pred - y)))
    except Exception:
        return None


def _snap_equation(eq_str, tol=1e-2):
    """Snap the float constants in an SR equation to 0 / integers / small
    fractions (denominator <= 16), e.g. n_p*n_q/(-0.50000475) -> -2*n_p*n_q.
    Un-snappable constants are left as-is. Values may change, so the raw fit is
    kept alongside. Returns the cleaned string (or the original if unparsable).
    """
    try:
        expr = sp.sympify(eq_str)
    except Exception:
        return eq_str
    repl = {}
    for fl in expr.atoms(sp.Float):
        snapped = _snap_constant(float(fl), tol)
        if snapped is not None:
            repl[fl] = snapped
    return str(expr.xreplace(repl)) if repl else eq_str


def _clean_equation(delta_eq, pqrs, names, X, y_total):
    """Compose Gamma = HF + Delta symbolically (pqrs=None: no HF term, clean
    `delta_eq` on its own), then snap floating constants to simple exact values
    (0, integers, fractions with denominator <= 16), drop negligible additive
    terms and simplify. Every candidate is kept only if its
    L1 loss on this element's own Gamma data stays within
    base*1.25 + 1e-3*mean|Gamma| + 1e-6.

    Collapsing to exactly 0 is judged on an ABSOLUTE criterion instead
    (loss(0) <= 1e-6 + 1e-3*mean|Gamma|), so it only fires for elements that are
    genuinely at noise level. Using the base-relative budget here would let a
    badly fitted law be silently replaced by 0.
    Returns (equation_string, predicted_values or None).
    """
    syms = [sp.Symbol(nm) for nm in names]
    hf = sp.Integer(0) if pqrs is None else _hf_expr(*pqrs)
    try:
        total = hf + sp.sympify(str(delta_eq), locals=dict(zip(names, syms)))
    except Exception:
        if pqrs is None:
            return str(delta_eq), None
        return _compose_fallback(pqrs, delta_eq), None
    cols = [X[:, k] for k in range(X.shape[1])]

    def _eval(e):
        try:
            v = np.asarray(sp.lambdify(syms, e, "numpy")(*cols), dtype=float)
            if v.ndim == 0:
                v = np.full(y_total.shape, float(v))
            return v if np.all(np.isfinite(v)) else None
        except Exception:
            return None

    def _loss(e):
        v = _eval(e)
        if v is None:
            return np.inf, None
        return float(np.mean(np.abs(v - y_total))), v

    base, base_vals = _loss(total)
    if base_vals is None:
        return _compose_fallback(pqrs, delta_eq), None
    budget = base * 1.25 + 1e-3 * float(np.mean(np.abs(y_total))) + 1e-6

    def _prune(e):
        changed = True
        while changed and isinstance(e, sp.Add):
            changed = False
            for t in e.args:
                l, _ = _loss(e - t)
                if l <= budget:
                    e = e - t
                    changed = True
                    break
        return e

    def _candidate(b, tol):
        if tol is not None:
            subs = {}
            for c in b.atoms(sp.Float):
                s = _snap_constant(float(c), tol)
                if s is not None:
                    subs[c] = s
            if not subs:
                return None
            b = b.subs(subs)
        e = _prune(sp.expand(b))
        f = sp.simplify(e)
        return f if sp.count_ops(f) <= sp.count_ops(e) else e

    best, best_vals = total, base_vals
    bases = [total]
    try:
        bases.append(sp.simplify(total))
    except Exception:
        pass
    for rnd in range(2):
        for b in (bases if rnd == 0 else [best]):
            for tol in (None, 1e-8, 1e-6, 1e-4, 1e-2, 5e-2):
                try:
                    cand = _candidate(b, tol)
                except Exception:
                    continue
                if cand is None:
                    continue
                l, v = _loss(cand)
                if v is not None and l <= budget:
                    best, best_vals = cand, v
    zl, zv = _loss(sp.Integer(0))
    if zv is not None and zl <= 1e-6 + 1e-3 * float(np.mean(np.abs(y_total))):
        best, best_vals = sp.Integer(0), zv
    return str(best), best_vals


def run_regression():
    print("\n" + "=" * 60)
    print("Starting symbolic regression...")
    print("=" * 60)

    n_data, rdm2_no_data, norb = load_regression_data()
    hf_data = hf_rdm2(n_data)
    y_reshaped, symmetry_groups = prepare_regression_targets(
        rdm2_no_data - hf_data, norb
    )
    y_processed, active_mask = preprocess_regression_targets(y_reshaped)

    # Optional SyFES-style search-trajectory logging (see cfg.SAVE_TRAJECTORY).
    save_traj = bool(getattr(cfg, "SAVE_TRAJECTORY", False))
    traj_targets, traj_loss = (None, None)
    if save_traj and np.any(active_mask):
        traj_targets, traj_loss = _setup_trajectory_logging(
            y_processed, active_mask, norb
        )

    n_samples, n_outputs = y_processed.shape
    if symmetry_groups is not None:
        col_indices, _ = rdm2_symmetry_groups(norb)
    else:
        col_indices = [tuple(int(x) for x in np.unravel_index(k, (norb,) * 4))
                       for k in range(n_outputs)]

    yhat_outputs = np.zeros((n_samples, n_outputs), dtype=float)
    eq_outputs = np.full(n_outputs, "0", dtype=object)

    groups = _index_set_groups(col_indices, active_mask)
    print("Target: cumulant Delta = Gamma - Gamma_HF (HF part added back "
          "analytically afterwards).")
    print(f"{len(groups)} index-set fits, each restricted to its own occupations; "
          "the PySR timeout applies per fit.")

    models = {}
    first = True
    for key in sorted(groups, key=lambda k: (len(k), k)):
        cols = groups[key]
        X = n_data[:, list(key)]
        names = [f"n{o}" for o in key]
        print(f"\n--- orbitals {key}: {len(cols)} unique element(s) ---")
        model = _fit_symbolic_regression(
            X, y_processed[:, cols], loss_function=traj_loss,
            variable_names=names, print_settings=first,
        )
        first = False
        pred = model.predict(X)
        if np.ndim(pred) == 1:
            pred = pred[:, None]
        yhat_outputs[:, cols] = pred
        for c, eq in zip(cols, best_equation_strings(model)):
            eq_outputs[c] = eq
        models[key] = model
    if not groups:
        print("All outputs were pruned by PRUNE_ALL_R. Skipping symbolic regression.")

    idxs = np.array(col_indices)
    hf_cols = hf_data[:, idxs[:, 0], idxs[:, 1], idxs[:, 2], idxs[:, 3]]
    ytot_outputs = yhat_outputs + hf_cols
    target_tot = y_processed + hf_cols
    n_cleaned = 0
    for c, pqrs in enumerate(col_indices):
        key = tuple(sorted(set(pqrs)))
        names = [f"n{o}" for o in key]
        raw = _compose_fallback(pqrs, eq_outputs[c])
        s, vals = _clean_equation(eq_outputs[c], pqrs, names,
                                  n_data[:, list(key)], target_tot[:, c])
        eq_outputs[c] = s
        if vals is not None:
            ytot_outputs[:, c] = vals
        if s != raw:
            n_cleaned += 1
    if groups:
        print(f"Composed Gamma = HF + Delta and cleaned {n_cleaned} equation(s).")

    Yhat_tensor = output_predictions_to_tensor(
        ytot_outputs, norb, symmetry_groups=symmetry_groups
    )
    eq_tensor = output_equations_to_tensor(
        eq_outputs.tolist(), norb, symmetry_groups=symmetry_groups
    )

    if traj_targets:
        _finalize_trajectory_logging(traj_targets, eq_tensor)

    return models, Yhat_tensor, eq_tensor


def _orbital_pairing(occ_mean, pairs=None):
    """Build same-subspace and strong/weak sign descriptors.

    sign: s_p = +1 if occ_mean[p] >= 1 else -1 (strong/weak from occupations
    only); sgn[p,q] = s_p*s_q is passed as a descriptor to every block.
    same_pair: the mutual-information subspaces supplied in `pairs`. If no pairs
    are supplied, the single-head case falls back to one shared subspace.
    Returns (same_pair, sgn) as (norb, norb) float matrices.
    """
    norb = occ_mean.shape[0]
    s = np.where(occ_mean >= 1.0, 1.0, -1.0)
    sgn = np.outer(s, s)
    np.fill_diagonal(sgn, 1.0)

    same_pair = np.zeros((norb, norb))
    np.fill_diagonal(same_pair, 1.0)
    if pairs is not None:
        for group in pairs:
            for a in group:
                for b in group:
                    same_pair[a, b] = 1.0
    else:
        nstrong = int(np.count_nonzero(occ_mean >= 1.0))
        if nstrong <= 1:
            same_pair[:] = 1.0
        else:
            raise ValueError(
                f"{nstrong} strongly occupied orbitals require explicit "
                "mutual-information subspaces."
            )
    return same_pair, sgn


def _active_orbitals(same_pair):
    """Orbitals that belong to a subspace, which is all of them.

    A singleton subspace is a core pair: no intra partner, but it pairs with every
    other geminal, so excluding it dropped those inter blocks. Returns sorted
    indices, or None when `same_pair` is None.
    """
    if same_pair is None:
        return None
    return list(range(same_pair.shape[0]))


def _subspace_groups(same_pair):
    """Connected components of the same-subspace matrix (one per geminal)."""
    norb = same_pair.shape[0]
    seen, groups = set(), []
    for p in range(norb):
        if p in seen:
            continue
        stack, comp = [p], []
        while stack:
            a = stack.pop()
            if a in seen:
                continue
            seen.add(a)
            comp.append(a)
            stack.extend(q for q in range(norb)
                         if q not in seen and same_pair[a, q] > 0.5)
        groups.append(sorted(comp))
    return groups


def _ls_signs(n_data, rdm2_no_data, same_pair):
    """Per-geometry Loewdin-Shull orbital signs s_p in {-1,+1}.

    c_p = s_p*sqrt(n_p), so Gamma_pqpq goes as c_p*c_q and its sign factorises
    as s_p*s_q. Occupations fix the magnitude but not the sign -- two orbitals
    can share an occupation and carry opposite signs -- so it is read off the
    2-RDM, per geometry. Phase is fixed by anchoring each subspace's most
    occupied orbital to +1.
    """
    n_samples, norb = n_data.shape
    signs = np.ones((n_samples, norb))
    for group in _subspace_groups(same_pair):
        if len(group) < 2:
            continue
        for s in range(n_samples):
            # Gate on the coupling, not the occupation: sqrt amplifies, so
            # n ~ 1e-8 still gives sqrt(n_p*n_q) ~ 5e-5 against a half-filled
            # partner, and an occupancy gate would leave that sign at +1.
            anchor = max(group, key=lambda p: n_data[s, p])
            for q in group:
                if q == anchor:
                    continue
                v = rdm2_no_data[s, anchor, q, anchor, q]
                if abs(v) > LS_SIGN_TOL:
                    signs[s, q] = 1.0 if v > 0.0 else -1.0
    return signs


def _ls_sign_consistency(n_data, rdm2_no_data, same_pair, ls_sign):
    """Count of pair signs that fail to factorise as s_p*s_q.

    Exact for two electrons; per-geminal it is PNOF5's ansatz. Nonzero means
    folding the sign out of the regression loses information.
    """
    n_samples, norb = n_data.shape
    checked = bad = 0
    for group in _subspace_groups(same_pair):
        for s in range(n_samples):
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    v = rdm2_no_data[s, a, b, a, b]
                    if abs(v) <= LS_SIGN_TOL:
                        continue
                    checked += 1
                    if np.sign(v) != ls_sign[s, a] * ls_sign[s, b]:
                        bad += 1
    return bad, checked


def _mutual_information_pairing(
        n_data, threshold=1e-2, molecule=None, basis=None):
    """Derive orbital subspaces from orbital mutual information.

    I_ij = s(1)_i + s(1)_j - s(2)_ij (saved per geometry as _mutual_info.npy by the
    template). Strongly occupied orbitals are subspace heads; each weaker orbital
    joins the head with the largest mean_R I_ij above `threshold`. I_ij is a total
    orbital-correlation score, not a pure entanglement measure. MI and occupation
    files must cover the same geometry folders. Returns the subspace list, or None.
    """
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis
    )
    files = []
    occ_files = []
    for root, _, fs in os.walk(calculation_dir):
        for fn in fs:
            if fn.endswith("_mutual_info.npy"):
                files.append(os.path.join(root, fn))
            elif fn.endswith("_occ_spin_summed.npy"):
                occ_files.append(os.path.join(root, fn))
    if not files:
        raise FileNotFoundError(
            f"No *_mutual_info.npy under {calculation_dir}; regenerate the "
            "data with the current template to get orbital mutual information.")
    mi_by_geometry = {os.path.dirname(path): path for path in files}
    occ_by_geometry = {os.path.dirname(path): path for path in occ_files}
    if set(mi_by_geometry) != set(occ_by_geometry):
        missing_mi = len(set(occ_by_geometry) - set(mi_by_geometry))
        extra_mi = len(set(mi_by_geometry) - set(occ_by_geometry))
        raise ValueError(
            "Mutual-information and occupation scans do not match: "
            f"{missing_mi} geometry folder(s) lack MI and {extra_mi} MI folder(s) "
            "lack occupations."
        )
    geometry_dirs = natsorted(mi_by_geometry)
    loaded_occ = np.array([np.load(occ_by_geometry[d]) for d in geometry_dirs])
    if loaded_occ.shape != n_data.shape or not np.allclose(loaded_occ, n_data):
        raise ValueError(
            "Mutual-information geometry ordering does not match regression data."
        )
    pairing_dirs = geometry_dirs
    I = np.mean([np.load(mi_by_geometry[d]) for d in pairing_dirs], axis=0)
    norb = n_data.shape[1]
    if I.shape != (norb, norb):
        raise ValueError(
            f"Mean mutual-information matrix has shape {I.shape}; expected "
            f"({norb}, {norb})."
        )
    pairing_indices = [geometry_dirs.index(d) for d in pairing_dirs]
    occ_mean = loaded_occ[pairing_indices].mean(0)
    heads = [p for p in range(norb) if occ_mean[p] > 1.0]
    if not heads:
        raise ValueError(
            "Mutual-information pairing found no orbital with mean occupation > 1."
        )
    # Every orbital joins the head it is most correlated with. No occupation
    # threshold: a geminal holds one electron pair, so its per-spin occupations
    # must sum to 1, and any cutoff truncates that sum. Dropping weak orbitals
    # cost 50 mHa on H2/cc-pVDZ, and on H4_2H2/cc-pVDZ it left 2 orbitals per
    # geminal, where n_q == h_p identically and no law is identifiable.
    groups = {h: [h] for h in heads}
    for q in range(norb):
        if q in heads:
            continue
        groups[max(heads, key=lambda hh: I[hh, q])].append(q)
    # A head that attracts no weak orbital is still a geminal: a closed-shell
    # core pair. Dropping it made the orbital inactive and silently zeroed
    # every cumulant it takes part in.
    pairs = [sorted(g) for g in groups.values()]
    return pairs or None


def _block_equivalent_indices(pattern, p, q):
    """Return the unique tensor slots represented by one canonical p < q pair."""
    if not p < q:
        raise ValueError(f"block pairs must satisfy p < q; received ({p}, {q})")
    if pattern == "ppqq":
        representative = (p, p, q, q)
    elif pattern == "pqqp":
        representative = (p, q, q, p)
    elif pattern == "pqpq":
        representative = (p, q, p, q)
    else:
        raise ValueError(f"unknown block pattern '{pattern}'")
    return tuple(dict.fromkeys(_equivalent_indices(*representative)))


def _jkl_target():
    """Which J/K/L target to fit: 'element' or 'blockinvariant'."""
    value = str(getattr(cfg, "JKL_TARGET", "element")).strip().lower()
    if value not in {"element", "blockinvariant"}:
        raise ValueError(
            f"JKL_TARGET must be 'element' or 'blockinvariant', got {value!r}")
    return value


def _degenerate_orbital_blocks(occ_mean, rtol):
    """Partition orbitals into blocks of equal occupation (singletons allowed).

    Occupations are sorted descending and grouped while each stays within a
    relative tolerance of the group's ANCHOR -- its first member, not the running
    last one, which would let a slow drift chain into one spurious group.
    """
    order = np.argsort(-occ_mean)
    blocks, cur = [], [int(order[0])]
    for p in order[1:]:
        p = int(p)
        if abs(occ_mean[p] - occ_mean[cur[0]]) <= rtol * max(abs(occ_mean[cur[0]]), 1e-12):
            cur.append(p)
        else:
            blocks.append(sorted(cur)); cur = [p]
    blocks.append(sorted(cur))
    return sorted(blocks, key=lambda b: -occ_mean[b[0]])


def _block_invariant_dataset(n_data, rdm2_no_data, pairs, pattern, rtol):
    """Gauge-invariant block-contraction target.

    An individual NO-basis 2-RDM element is not well defined when occupations are
    degenerate: any rotation inside that eigenspace changes it while leaving the
    1-RDM alone. Summed over a whole block it IS defined, because
    sum_p V_ap V_bp = delta_ab. With singleton blocks the sum has one term and
    reduces exactly to the elementwise target, so one formulation covers both.

    Target is S_AB / N_intra, comparable to the elementwise law. N_intra counts
    the intra-geminal pairs between the two blocks; for a degenerate block the
    assignment of one orbital is gauge dependent but the COUNT is not.
    """
    gem = {p: gi for gi, grp in enumerate(pairs or []) for p in grp}
    n = n_data / 2.0
    delta = 0.5 * rdm2_no_data - 0.5 * hf_rdm2(n_data)
    blocks = _degenerate_orbital_blocks(n_data.mean(0), rtol)
    nblk, ngeo = len(blocks), n_data.shape[0]

    # Loewdin-Shull sign per block per geometry, anchored on the most occupied
    # block. Only sign(S_AB) = s_A s_B is observable, and it changes along a
    # scan, so a single sign per block pair is not enough.
    bsign = np.ones((ngeo, nblk))
    for b in range(1, nblk):
        v = sum(delta[:, p, q, p, q]
                for p in blocks[0] for q in blocks[b] if p != q)
        bsign[:, b] = np.where(np.abs(v) > 1e-13, np.sign(v), 1.0)

    Xs, ys, tags = [], [], []
    for i in range(nblk):
        for j in range(i + 1, nblk):
            A, B = blocks[i], blocks[j]
            cross = [(p, q) for p in A for q in B if p != q]
            nintra = sum(1 for p, q in cross if gem.get(p, -1) == gem.get(q, -2))
            if nintra == 0:
                continue                      # purely inter-geminal: PNOF5 -> 0
            slots = {"ppqq": lambda p, q: (p, p, q, q),
                     "pqqp": lambda p, q: (p, q, q, p),
                     "pqpq": lambda p, q: (p, q, p, q)}[pattern]
            y = sum(delta[(slice(None),) + slots(p, q)] for p, q in cross) / nintra
            if pattern == "pqpq":
                y = y * bsign[:, i] * bsign[:, j]
            nA, nB = n[:, A].mean(1), n[:, B].mean(1)
            Xs.append(np.column_stack([nA, nB, 1.0 - nA, 1.0 - nB]))
            ys.append(y)
            tags += [f"{A}x{B}"] * ngeo
    if not Xs:
        return None, None, None, blocks
    return (np.vstack(Xs), np.concatenate(ys),
            ["n_p", "n_q", "h_p", "h_q"], blocks)


def _live_inter_pairs(same_pair, occ_mean, live_tol):
    """Inter-subspace pairs whose two orbitals both carry occupation."""
    norb = same_pair.shape[0]
    return [(p, q) for p in range(norb) for q in range(p + 1, norb)
            if same_pair[p, q] <= 0.5
            and occ_mean[p] > live_tol and occ_mean[q] > live_tol]


def _inter_gate(n_data, pairs, molecule, basis, samples=3):
    """Decide FROM THE DATA whether the inter-subspace blocks are worth fitting.

    The inter-geminal cumulant reaches the energy only through the exchange
    integral K_pq = (pq|qp) between orbitals in different subspaces: if the
    geminals do not overlap, K_pq -> 0 and the inter blocks cannot contribute
    whatever the 2-RDM says. Measured on gauge-fixed NOs this separates by ten
    orders of magnitude -- H4_2H2 at 8 A gives 8e-12, LiH gives 1.8e-02 -- so
    the threshold is a gate, not a tuned parameter.

    Requires gauge-fixed NOs. On raw 1-RDM eigenvectors the orbitals are smeared
    across fragments, "different subspace" is meaningless, and the same H4_2H2
    geometry reads 0.25 instead of 8e-12.

    Returns (use_inter, report).
    """
    from synof.calculations import _build_integrals_no, _parse_R_from_folder

    live_tol = float(getattr(cfg, "JKL_INTER_LIVE_TOL", 1e-6))
    k_tol = float(getattr(cfg, "JKL_INTER_K_TOL", 1e-6))
    same_pair, _ = _orbital_pairing(n_data.mean(0), pairs)
    report = {"subspaces": [len(g) for g in pairs], "k_tol": k_tol}
    if same_pair is None or len(pairs) < 2:
        report["reason"] = "a single subspace has no inter pairs"
        report["live_inter_pairs"] = 0
        return False, report
    if not _live_inter_pairs(same_pair, n_data.max(0), live_tol):
        report["live_inter_pairs"] = 0
        report["reason"] = "no inter pair has two occupied orbitals"
        return False, report

    mol_name = get_calculation_name(TEMPLATE, molecule=molecule)
    base = get_calculation_directory(TEMPLATE, molecule=molecule, basis=basis)
    cno = natsorted([os.path.join(r, f) for r, _, fs in os.walk(base)
                     for f in fs if f.endswith("_C_no.npy")])
    if not cno:
        report["reason"] = "no C_no on disk; cannot evaluate K_pq"
        return False, report
    picks = sorted({int(round(t * (len(cno) - 1) / max(samples - 1, 1)))
                    for t in range(samples)})
    kmax, nlive = 0.0, 0
    for i in picks:
        # Occupancy is judged AT THIS GEOMETRY, not on the scan mean. A numerically
        # empty orbital has an undetermined gauge and smears across fragments, so
        # its K_pq is large and meaningless: on H4_2H2 at R=5.0 a pair occupied to
        # 1e-07 reports 0.19 against 8e-12 for the genuinely occupied ones.
        inter = _live_inter_pairs(same_pair, n_data[i], live_tol)
        nlive = max(nlive, len(inter))
        if not inter:
            continue
        R = _parse_R_from_folder(os.path.basename(os.path.dirname(cno[i])), mol_name)
        _, _, eri = _build_integrals_no(
            R, np.load(cno[i]), mol_name, basis, molecule=molecule)
        kmax = max(kmax, max(abs(float(eri[p, q, q, p])) for p, q in inter))
    report["live_inter_pairs"] = nlive
    report["max_abs_K_inter"] = kmax
    report["reason"] = ("geminals overlap" if kmax > k_tol
                        else "geminals do not overlap")
    return kmax > k_tol, report


def _jkl_inter_mode(n_data, pairs, molecule, basis):
    """Resolve JKL_JOINT_INTER (True/False/"auto") plus the JKL_ZERO_INTER
    override into (fit_inter, folder_suffix).

    JKL_ZERO_INTER forces the 3-block fit even where the data supports 6, and
    tags the output folder so the two runs sit side by side instead of
    overwriting each other.
    """
    want = getattr(cfg, "JKL_JOINT_INTER", False)
    if isinstance(want, str) and want.strip().lower() == "auto":
        fit_inter, report = _inter_gate(n_data, pairs, molecule, basis)
        k = report.get("max_abs_K_inter")
        print(f"inter-block gate: subspaces={report['subspaces']}, "
              f"live inter pairs={report['live_inter_pairs']}"
              + (f", max|K_inter|={k:.3e} vs tol {report['k_tol']:.0e}" if k is not None else "")
              + f" -> {'6-BLOCK' if fit_inter else '3-BLOCK'} ({report['reason']})")
    else:
        fit_inter = bool(want)
    if fit_inter and bool(getattr(cfg, "JKL_ZERO_INTER", False)):
        print("JKL_ZERO_INTER: inter blocks are available but forced to zero; "
              "fitting 3 blocks and tagging the output folder '_zerointer'")
        return False, "_zerointer"
    return fit_inter, ("_inter" if fit_inter else "")


# PNOF5 in the frame the fit sees: the pqpq target has the Loewdin-Shull sign
# folded out, so its reference is the bare magnitude sqrt(n_p n_q). Inter blocks
# are PNOF5's independent-pair prediction, i.e. zero.
_PNOF5_REF = {
    ("ppqq", "intra"): lambda a, b: -2.0 * a * b,
    ("pqqp", "intra"): lambda a, b: a * b,
    ("pqpq", "intra"): lambda a, b: np.sqrt(np.clip(a * b, 0.0, None)),
    ("ppqq", "inter"): lambda a, b: np.zeros_like(a),
    ("pqqp", "inter"): lambda a, b: np.zeros_like(a),
    ("pqpq", "inter"): lambda a, b: np.zeros_like(a),
}


def _pnof5_reference(F, pattern, subset):
    """PNOF5's prediction for one block, on that block's (n_p, n_q) rows."""
    return _PNOF5_REF[(pattern, subset)](F[:, 0], F[:, 1])


def _trace_columns(n_data, rdm2_no_data, same_pair, jobs, sizes, nrows):
    """Per-row bookkeeping for the trace condition Tr(Gamma) = N(N-1).

    Only the J blocks enter the trace: Gamma_ppqq = 4 n_p n_q + 2 fJ, and
    summing over ordered p != q gives Tr = C_g + 4 * sum_{p<q fitted} fJ, with
    C_g fixed before the fit. Returns (tw, gidx, tdef) where tw is 4.0 on J rows
    and 0 elsewhere, gidx is the 1-based geometry index, and tdef is the
    per-geometry deficit N(N-1) - C_g that the fitted sum must supply.

    An elementwise loss cannot sum across rows, so these feed a full-dataset
    Julia loss; they are not built at all when JKL_TRACE_WEIGHT is 0.
    """
    ngeo, norb = n_data.shape
    n = n_data / 2.0
    hf = hf_rdm2(n_data)
    nelec = float(np.rint(n_data[0].sum()))
    # C_g: mean-field trace, plus the analytic diagonal cumulant the
    # reconstruction adds, over every slot the fit does not supply.
    C = np.einsum("gppqq->g", hf) + 2.0 * np.sum(n * (1.0 - n), axis=1)
    tdef_geo = nelec * (nelec - 1.0) - C

    tw = np.zeros(nrows)
    gidx = np.zeros(nrows)
    tdef = np.zeros(nrows)
    off = 0
    for pattern, subset in jobs:
        key = pattern if subset == "intra" else f"{pattern}|inter"
        nrow = int(sizes.get(key, 0))
        if nrow:
            g = np.tile(np.arange(1, ngeo + 1), nrow // ngeo)
            gidx[off:off + nrow] = g
            tdef[off:off + nrow] = tdef_geo[g - 1]
            if pattern == "ppqq":
                tw[off:off + nrow] = 4.0
        off += nrow
    # constraint rows: carry the geometry index so the loss can group them out
    while off < nrows:
        gidx[off] = 0.0
        off += 1
    return tw, gidx, tdef


def _joint_jkl_dataset(n_data, rdm2_no_data, pairs, rtol, constraint_weight,
                       include_inter=False, molecule=None, basis=None):
    """Stack J, K and L into ONE dataset, plus D-condition rows targeting zero.

    Row type is selected by indicator columns, not a conditional: the template
    combine function operates on whole vectors, so a ternary raises
    "non-boolean used in boolean context". include_inter stacks the
    inter-subspace blocks and their own constraint rows, so the D-condition also
    binds on the pairs PNOF5 predicts to vanish.
    """
    parts, targets, weights, block_scales = [], [], [], []
    sizes = {}
    residual_mode = bool(getattr(cfg, "JKL_FIT_RESIDUAL", False))
    use_int = _integral_scope() != "off"
    elementwise = _jkl_target() == "element"
    if elementwise:
        # With the gauge fixed the elementwise target is already well posed, and
        # it avoids the averaging error the block sum carries: blocks are
        # degenerate only to ~1e-6, so a block-mean occupation is not exactly
        # any orbital's. Measured on gauge-fixed H4_2H2/cc-pVDZ, elementwise is
        # 5-6x closer on J and K.
        same_pair, _ = _orbital_pairing(n_data.mean(0), pairs)
        ls_sign = _ls_signs(n_data, rdm2_no_data, same_pair)
    subsets = ("intra", "inter") if (include_inter and elementwise) else ("intra",)
    if "inter" in subsets and _block_dataset(
            n_data, rdm2_no_data, same_pair, ls_sign, "ppqq", "inter")[0] is None:
        subsets = ("intra",)      # single geminal: no inter pairs to constrain
    patterns = ("ppqq", "pqqp", "pqpq")
    jobs = [(pat, sub) for sub in subsets for pat in patterns]
    n_ind = len(jobs) + len(subsets)
    grids = {}
    for k, (pattern, subset) in enumerate(jobs):
        if elementwise:
            X, y, names = _block_dataset(
                n_data, rdm2_no_data, same_pair, ls_sign, pattern, subset)
        else:
            X, y, names, blocks = _block_invariant_dataset(
                n_data, rdm2_no_data, pairs, pattern, rtol)
        if X is None:
            if subset == "inter":
                continue          # single geminal: no inter pairs exist
            return (None,) * 5
        F = X[:, [names.index("n_p"), names.index("n_q")]]
        if use_int:
            Lc, Jc = _pair_integral_columns(n_data, same_pair, subset,
                                            molecule, basis)
            if Lc is None or len(Lc) != len(F):
                raise ValueError(
                    f"integral columns misaligned for {pattern}|{subset}: "
                    f"{0 if Lc is None else len(Lc)} vs {len(F)} rows")
            F = np.hstack([F, Lc[:, None], Jc[:, None]])
        ind = np.zeros((len(y), n_ind))
        ind[:, k] = 1.0
        parts.append(np.hstack([F, ind]))
        if residual_mode:
            # Fit Delta - PNOF5 instead of Delta. The sub-expressions then mean
            # the CORRECTION to PNOF5, and the reconstruction adds PNOF5 back.
            # Self-limiting: where PNOF5 is exact (H2, H4_2H2) this target is
            # numerically zero, so no correction can be learned and those
            # systems cannot be broken by it.
            y = y - _pnof5_reference(F, pattern, subset)
        targets.append(y)
        weights.append(np.ones(len(y)))
        block_scales.append(float(np.mean(np.abs(y))))
        sizes[pattern if subset == "intra" else f"{pattern}|inter"] = int(len(y))
        grids.setdefault(subset, F)
    # Per-block scale normalisation. An unweighted L1 is dominated by whichever
    # block has the largest target: on LiH, J's is ~27x L's, so the search spends
    # its budget re-deriving a law we already know exactly. Dividing each block by
    # its own mean|y| makes the blocks contribute their RELATIVE error instead.
    # The floor stops a numerically-zero block (H4_2H2 inter, ~1e-7) from having
    # its noise amplified into the dominant term.
    s_ref = max(block_scales) if block_scales else 1.0
    if bool(getattr(cfg, "JKL_BLOCK_SCALE_NORM", False)) and s_ref > 0.0:
        frac = float(getattr(cfg, "JKL_BLOCK_SCALE_FLOOR", 1e-2))
        floor = frac * s_ref
        weights = [np.ones_like(w) / max(sc, floor)
                   for w, sc in zip(weights, block_scales)]
        con_w = float(constraint_weight) / s_ref
    else:
        con_w = float(constraint_weight)
    for j, subset in enumerate(subsets):
        grid = grids.get(subset)          # constraint rows reuse that subset's grid
        if grid is None:
            continue
        ind = np.zeros((len(grid), n_ind))
        ind[:, len(jobs) + j] = 1.0
        parts.append(np.hstack([grid, ind]))
        targets.append(np.zeros(len(grid)))
        weights.append(con_w * np.ones(len(grid)))
        sizes["constraint" if subset == "intra" else "constraint|inter"] = int(len(grid))
    letter = {"ppqq": "J", "pqqp": "K", "pqpq": "L"}
    tags = [f"i{letter[pat]}{'' if sub == 'intra' else 'x'}" for pat, sub in jobs]
    ctags = [f"iC{'' if sub == 'intra' else 'x'}" for sub in subsets]
    X = np.float64(np.vstack(parts))
    names = (["n_p", "n_q"] + (["L_int", "J_int"] if use_int else [])
             + tags + ctags)
    if float(getattr(cfg, "JKL_TRACE_WEIGHT", 0.0)) > 0.0:
        tw, gidx, tdef = _trace_columns(n_data, rdm2_no_data, same_pair,
                                        jobs, sizes, len(X))
        X = np.hstack([X, tw[:, None], gidx[:, None], tdef[:, None]])
        names = names + ["tw", "gidx", "tdef"]
    return (X, np.float64(np.concatenate(targets)),
            np.float64(np.concatenate(weights)), names, sizes)


def _trace_loss_expression(names, alpha):
    """Julia full-dataset loss: weighted L1 plus the paper's trace penalty.

    Implements Eq. 19 of the SyNOF paper,
        L = L_data + alpha * [Tr(Gamma) - N(N-1)]^2,
    with Tr rebuilt per geometry from the J rows (see _trace_columns). An
    elementwise loss cannot express it because the trace is a sum ACROSS rows.

    The ReLU(-lambda_min) term of Eq. 19 is not added here: it is already
    carried analytically by the D-condition rows, and it is inert at the
    solution because PNOF5 saturates the boundary exactly.
    """
    tw = names.index("tw") + 1        # Julia is 1-based; X is (features, rows)
    gi = names.index("gidx") + 1
    td = names.index("tdef") + 1
    return f"""
function jkl_trace_loss(ex, dataset::Dataset{{T,L}}, options)::L where {{T,L}}
    prediction, flag = eval_tree_array(ex, dataset.X, options)
    if !flag
        return L(Inf)
    end
    w = dataset.weights
    base = sum(w .* abs.(prediction .- dataset.y)) / sum(w)
    tw = @view dataset.X[{tw}, :]
    gi = @view dataset.X[{gi}, :]
    td = @view dataset.X[{td}, :]
    ng = 0
    @inbounds for i in eachindex(gi)
        g = Int(gi[i])
        if g > ng
            ng = g
        end
    end
    if ng == 0
        return L(base)
    end
    acc = zeros(T, ng)
    tgt = zeros(T, ng)
    @inbounds for i in eachindex(gi)
        g = Int(gi[i])
        if g > 0 && tw[i] != 0
            acc[g] += tw[i] * prediction[i]
            tgt[g] = td[i]
        end
    end
    pen = zero(T)
    @inbounds for g in 1:ng
        d = acc[g] - tgt[g]
        pen += d * d
    end
    return L(base + {alpha!r} * pen / ng)
end
"""


def _pnof5_guess(include_inter):
    """PNOF5 as a PySR `guesses` entry, in the template's placeholder form.

    #1 and #2 are the first and second arguments of each sub-expression, i.e.
    n_p and n_q -- the same convention _split_template_equation reads back.
    The pqpq target has the Loewdin-Shull sign folded out, so its guess is the
    bare magnitude. Inter blocks get PNOF5's independent-pair prediction, zero.

    `guesses` seeds the initial population; it is a constructor argument, added
    in PySR 2.0.0a2. On older PySR it is dropped by the signature guard in
    _fit_symbolic_regression, so enabling this on 1.5.x is a silent no-op
    (a WARNING is printed).
    """
    g = {"fJ": "-2 * #1 * #2", "fK": "#1 * #2", "fL": "sqrt(#1 * #2)"}
    if include_inter:
        g.update({"fJx": "0.0", "fKx": "0.0", "fLx": "0.0"})
    return [g]


# PNOF5 as literal template text, for JKL_FREEZE_JK. Written in the template's
# own variable names so it can be substituted directly into `combine`.
_FROZEN_JK = {"fJ": "(-2 * n_p * n_q)", "fK": "(n_p * n_q)",
              "fJx": "(0.0)", "fKx": "(0.0)"}


def _jk_frozen():
    return bool(getattr(cfg, "JKL_FREEZE_JK", False))


def _integral_scope():
    """Which sub-expressions get (pq|pq) and (pp|qq): "off", "L", or "all"."""
    v = getattr(cfg, "JKL_INTEGRAL_FEATURES",
                getattr(cfg, "JKL_L_INTEGRAL_FEATURES", False))
    if v is True:
        return "all"
    if not v:
        return "off"
    v = str(v).strip().lower()
    return v if v in {"off", "l", "all"} else "off"


def _joint_combine(include_inter):
    """Template combine string; the D-condition block is repeated per subset.

    The constraint is ReLU(margin - slack), i.e. it asks for J >= |K| + margin
    rather than J >= |K|. With margin = 0 the penalty is inert here: PNOF5
    SATURATES the D-condition (measured pred_JK_min_eig = 0.0 exactly at all 100
    LiH geometries, full-matrix lambda_min = -1.3e-15), so ReLU(-lambda_min) has
    nothing to push against and the weight never binds. A positive margin is
    what gives it a gradient.
    """
    m = float(getattr(cfg, "JKL_CONSTRAINT_MARGIN", 0.0))
    froz = _jk_frozen()
    scope = _integral_scope()
    largs = "n_p, n_q, L_int, J_int" if scope in {"l", "all"} else "n_p, n_q"
    jkargs = "n_p, n_q, L_int, J_int" if scope == "all" else "n_p, n_q"

    resid = bool(getattr(cfg, "JKL_FIT_RESIDUAL", False))

    def ref(name):
        """Searched sub-expression, or the frozen literal for J/K.

        In residual mode the target is Delta - PNOF5, so the frozen J/K value is
        ZERO (their correction), not PNOF5 itself -- freezing them at PNOF5 there
        would predict the full law against a residual target and be wrong by the
        whole of PNOF5.
        """
        if froz and name in _FROZEN_JK:
            return "(0.0)" if resid else _FROZEN_JK[name]
        return f"{name}({jkargs})"

    def blk(sfx):
        return (f"iJ{sfx} * {ref('fJ'+sfx)} + iK{sfx} * {ref('fK'+sfx)} + "
                f"iL{sfx} * fL{sfx}({largs})")
    mt = "" if m == 0.0 else f"{m!r} + "   # margin 0 -> string identical to before
    def con(sfx):
        return (f"iC{sfx} * (max(0.0, {mt}abs(-2*n_p*n_q + 2*{ref('fK'+sfx)}) "
                f"- (4*n_p*n_q + 2*{ref('fJ'+sfx)}))"
                f" + max(0.0, {mt}abs(fL{sfx}({largs})) "
                f"- sqrt(max(n_p*n_q, 0.0))))")
    if not include_inter:
        return blk("") + " + " + con("")
    return " + ".join([blk(""), blk("x"), con(""), con("x")])


def _joint_expressions(include_inter):
    """Sub-expressions PySR actually searches. With JKL_FREEZE_JK the J and K
    laws are literals inside `combine`, so only the L channels are searched and
    the whole complexity budget goes there."""
    base = ["fJ", "fK", "fL"]
    out = base + [f"{b}x" for b in base] if include_inter else base
    if _jk_frozen():
        out = [e for e in out if e.startswith("fL")]
    return out


# Mean-field coefficients, verified exactly against hf_rdm2:
#   Gamma_ppqq = 4 n_p n_q + 2 fJ     Gamma_pqqp = -2 n_p n_q + 2 fK
#   Gamma_pqpq = 2 fL                 Gamma_pppp = 2 n_p
# so the D-condition 2x2 sectors are  J >= |K|  and  sqrt(n_p n_q) >= |fL|.
_JOINT_COMBINE = (
    "iJ * fJ(n_p, n_q) + iK * fK(n_p, n_q) + iL * fL(n_p, n_q) + "
    "iC * (max(0.0, abs(-2*n_p*n_q + 2*fK(n_p, n_q)) "
    "              - (4*n_p*n_q + 2*fJ(n_p, n_q)))"
    "    + max(0.0, abs(fL(n_p, n_q)) - sqrt(max(n_p*n_q, 0.0))))"
)


def _split_template_equation(text):
    """'fJ = ...; fK = ...; fL = ...' -> {'fJ': ..., ...} with #1,#2 renamed."""
    out = {}
    for piece in str(text).split(";"):
        if "=" not in piece:
            continue
        lhs, rhs = piece.split("=", 1)
        expr = (rhs.strip().replace("#4", "J_int").replace("#3", "L_int")
                .replace("#1", "n_p").replace("#2", "n_q"))
        out[lhs.strip()] = expr
    return out


_ERI_CACHE = {}


def _no_basis_eri(molecule, basis):
    """Two-electron integrals in the NO basis, one array per geometry.

    Cached: for LiH/STO-3G this is 100 x 6^4 and instant, but it scales as
    norb^4 per geometry and is the reason integral features are opt-in.
    """
    key = (molecule, basis)
    if key in _ERI_CACHE:
        return _ERI_CACHE[key]
    from synof.calculations import _build_integrals_no, _parse_R_from_folder
    mol_name = get_calculation_name(TEMPLATE, molecule=molecule)
    base = get_calculation_directory(TEMPLATE, molecule=molecule, basis=basis)
    cno = natsorted([os.path.join(r, f) for r, _, fs in os.walk(base)
                     for f in fs if f.endswith("_C_no.npy")])
    out = []
    for f in cno:
        R = _parse_R_from_folder(os.path.basename(os.path.dirname(f)), mol_name)
        _, _, eri = _build_integrals_no(R, np.load(f), mol_name, basis,
                                        molecule=molecule)
        out.append(eri)
    _ERI_CACHE[key] = np.asarray(out)
    return _ERI_CACHE[key]


def _pair_integral_columns(n_data, same_pair, subset, molecule, basis):
    """(pq|pq) and (pp|qq) per row, in the SAME order _block_dataset emits.

    Measured on the LiH L-intra residual, pair-blocked k-NN R^2:
      n_p,n_q alone 0.516 -> +(pq|pq) 0.614 -> +(pq|pq),(pp|qq) 0.745
    while adding more OCCUPATIONS lowers it (subspace sum 0.447, other
    occupations 0.449). The integrals are the only features measured to carry
    information the occupations do not.
    """
    eri = _no_basis_eri(molecule, basis)
    n_samples, norb = n_data.shape
    active = _active_orbitals(same_pair)
    Lc, Jc = [], []
    for p in range(norb):
        if active is not None and p not in active:
            continue
        for q in range(p + 1, norb):
            if active is not None and q not in active:
                continue
            if subset == "intra" and same_pair[p, q] <= 0.5:
                continue
            if subset == "inter" and same_pair[p, q] > 0.5:
                continue
            Lc.append(eri[:, p, q, p, q])
            Jc.append(eri[:, p, p, q, q])
    if not Lc:
        return None, None
    return np.concatenate(Lc), np.concatenate(Jc)


def _block_dataset(n_data, rdm2_no_data, same_pair, ls_sign, pattern, subset):
    """Build one signed cumulant dataset for an off-diagonal J/K/L block.

    Pools every geometry and canonical orbital pair p < q. The target uses
    per-spin occupations n in [0,1] and the pair-normalized 2-RDM D=Gamma/2:

        Delta = D - D^(0) = (Gamma - Gamma^(0)) / 2.

    """
    if subset not in {"intra", "inter"}:
        raise ValueError(f"unknown block subset '{subset}'")
    if same_pair is None:
        raise ValueError("intra/inter block fitting requires orbital subspaces")
    if ls_sign is None:
        raise ValueError("every J/K/L block fit requires Loewdin-Shull signs")
    n = n_data / 2.0
    sep = 0.5 * hf_rdm2(n_data)
    D = 0.5 * rdm2_no_data
    n_samples, norb = n.shape
    active = _active_orbitals(same_pair)
    Xs, ys = [], []
    for p in range(norb):
        if active is not None and p not in active:
            continue
        for q in range(p + 1, norb):
            if active is not None and q not in active:
                continue
            if subset == "intra" and same_pair[p, q] <= 0.5:
                continue
            if subset == "inter" and same_pair[p, q] > 0.5:
                continue
            slots = _block_equivalent_indices(pattern, p, q)
            target_slots = np.stack(
                [D[(slice(None),) + idx] - sep[(slice(None),) + idx]
                 for idx in slots],
                axis=1,
            )
            max_symmetry_error = float(
                np.max(np.abs(target_slots - target_slots[:, :1]))
            )
            if max_symmetry_error > RDM2_SYM_TOL:
                raise ValueError(
                    f"Delta[{pattern}] symmetry mismatch for ({p}, {q}): "
                    f"{max_symmetry_error:.3e} > {RDM2_SYM_TOL:.3e}"
                )
            y = target_slots.mean(axis=1)
            if pattern == "pqpq":
                # Only block linear in c, so the only one whose sign the
                # occupations cannot express: regress the magnitude and
                # reapply s_p*s_q at reconstruction. J/K go as |c|^2.
                y = y * ls_sign[:, p] * ls_sign[:, q]
            cols = [n[:, p], n[:, q], 1.0 - n[:, p], 1.0 - n[:, q]]
            names = ["n_p", "n_q", "h_p", "h_q"]
            Xs.append(np.column_stack(cols))
            ys.append(y)
    if not Xs:
        return None, None, None
    return np.vstack(Xs), np.concatenate(ys), names


# ---------------------------------------------------------------------------
# Full-index (3- and 4-orbital) cumulant slots.
#
# PNOF5 and every PNOF variant are supported only on J/K/L + the diagonal, so
# these slots are exactly what an APSG ansatz has no room for. Measured share of
# ||Delta||^2: 0.0001% (H4_2H2), 0.024% (LiH), 46.6% (H4_linear).
# ---------------------------------------------------------------------------

_THREE_PATTERNS = {"ppqr": (0, 1), "pqpr": (0, 2), "pqrp": (0, 3),
                   "pqqr": (1, 2), "pqrq": (1, 3), "pqrr": (2, 3)}


def _repeat_signature(idx):
    """Which two positions carry the repeated orbital, canonicalised."""
    best = None
    for e in _equivalent_indices(*idx):
        pos = {}
        for i, v in enumerate(e):
            pos.setdefault(v, []).append(i)
        rep = sorted(tuple(v) for v in pos.values() if len(v) == 2)
        if not rep:
            return None
        if best is None or rep[0] < best:
            best = rep[0]
    return best


def _full_index_slots(norb, ndistinct, pattern=None):
    """Symmetry-unique slots with exactly `ndistinct` different orbitals.

    pattern (3-orbital only) restricts to one repeat signature, e.g. "pqpr".
    Lumping the signatures together inflates any learnability estimate, because
    they differ in scale by ~10x -- keep them apart.
    """
    if ndistinct not in (3, 4):
        raise ValueError("ndistinct must be 3 or 4")
    if pattern is not None and ndistinct != 3:
        raise ValueError("pattern applies to 3-orbital slots only")
    want = None if pattern is None else _THREE_PATTERNS[pattern]
    out = set()
    for p in range(norb):
        for q in range(norb):
            for r in range(norb):
                for t in range(norb):
                    if len({p, q, r, t}) != ndistinct:
                        continue
                    if want is not None and _repeat_signature((p, q, r, t)) != want:
                        continue
                    out.add(_canonical_indices(p, q, r, t))
    return sorted(out)


def _full_index_dataset(n_data, rdm2_no_data, ndistinct, pattern=None,
                        same_pair=None, subset="all", live_tol=0.0,
                        target="signed"):
    """Pooled dataset for the 3-/4-orbital cumulant slots.

    Features are the four occupations in CANONICAL index order (the symmetry
    representative fixes the order, so the law is well defined) plus their holes.
    subset: "all", "intra" (every index in one subspace) or "inter".
    target: "signed" or "abs" -- no Loewdin-Shull anchor exists for a 3-/4-index
    element, and folding s_q*s_r out of pqpr measured WORSE than |Delta|, so the
    sign is left to the caller rather than guessed.
    """
    if target not in {"signed", "abs"}:
        raise ValueError("target must be 'signed' or 'abs'")
    if subset not in {"all", "intra", "inter"}:
        raise ValueError("subset must be 'all', 'intra' or 'inter'")
    if subset != "all" and same_pair is None:
        raise ValueError("intra/inter selection needs same_pair")
    n = n_data / 2.0
    delta = 0.5 * rdm2_no_data - 0.5 * hf_rdm2(n_data)
    n_samples, norb = n.shape
    names = ["n_p", "n_q", "n_r", "n_s", "h_p", "h_q", "h_r", "h_s"]
    Xs, ys, tags = [], [], []
    for idx in _full_index_slots(norb, ndistinct, pattern):
        if subset != "all":
            uniq = sorted(set(idx))
            same = all(same_pair[a, b] > 0.5 for a in uniq for b in uniq)
            if (subset == "intra") != same:
                continue
        y = delta[(slice(None),) + idx]
        if target == "abs":
            y = np.abs(y)
        cols = [n[:, i] for i in idx] + [1.0 - n[:, i] for i in idx]
        Xs.append(np.column_stack(cols))
        ys.append(y)
        tags += [str(idx)] * n_samples
    if not Xs:
        return None, None, None, []
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    if live_tol > 0.0:
        keep = np.abs(y) > live_tol
        X, y = X[keep], y[keep]
        tags = [t for t, k in zip(tags, keep) if k]
    return X, y, names, tags


def get_full_index_output_directory(molecule=None, basis=None):
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis
    )
    return os.path.join(calculation_dir, "block_discovery", "full_index")


def run_full_index_discovery(molecule=None, basis=None, jobs=None,
                             subset="all", live_tol=None, target=None):
    """Fit the 3-/4-orbital cumulant slots, one law per pattern.

    jobs: list of (ndistinct, pattern). Default from cfg.FULL_INDEX_JOBS.
    Every measurement so far says these slots are NOT occupation functions
    (4-orbital k-NN R^2 is negative with occupations AND integrals; pqpr admits
    no closed form). This runs the fit anyway so the negative result is on the
    record rather than inferred.
    """
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    if jobs is None:
        jobs = [tuple(j) for j in getattr(
            cfg, "FULL_INDEX_JOBS", [(4, None), (3, "pqpr"),
                                     (3, "ppqr"), (3, "pqrp")])]
    if live_tol is None:
        live_tol = float(getattr(cfg, "FULL_INDEX_LIVE_TOL", 1e-9))
    if target is None:
        target = str(getattr(cfg, "FULL_INDEX_TARGET", "signed"))

    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=basis)
    pairs = _mutual_information_pairing(
        n_data, molecule=molecule, basis=basis)
    same_pair, _ = _orbital_pairing(n_data.mean(0), pairs)

    outdir = get_full_index_output_directory(molecule=molecule, basis=basis)
    os.makedirs(outdir, exist_ok=True)
    pysr_root = os.path.join(outdir, "pysr_runs")
    os.makedirs(pysr_root, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("full_%Y%m%d_%H%M%S_%f")
    settings = _get_pysr_settings()
    log_path = os.path.join(outdir, "full_index_equations.log")

    results, details = {}, {}
    header = [
        "# dataset = " + get_calculation_name(TEMPLATE, molecule=molecule),
        f"# basis = {basis}",
        f"# subset = {subset}   target = {target}   live_tol = {live_tol:g}",
        f"# elementwise_loss = {settings['elementwise_loss']}",
        f"# early_stop_condition = {settings['early_stop_condition']}",
        f"# random_state = {settings['random_state']}",
    ]

    def _save(status):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"# status = {status}\n")
            for line in header:
                f.write(line + "\n")
            for key, (raw, clean) in results.items():
                f.write(f"Delta[{key}] = {raw}\n")
                f.write(f"Delta_clean[{key}] = {clean}\n")
                d = details.get(key, {})
                f.write(f"# L1[{key}] raw = {d.get('raw_l1')}, "
                        f"clean = {d.get('clean_l1')}, "
                        f"rows = {d.get('rows')}, "
                        f"target mean|y| = {d.get('mean_abs')}\n")

    _save("running")
    for ndistinct, pattern in jobs:
        key = f"{ndistinct}orb" + (f"|{pattern}" if pattern else "")
        X, y, names, _tags = _full_index_dataset(
            n_data, rdm2_no_data, ndistinct, pattern=pattern,
            same_pair=same_pair, subset=subset, live_tol=live_tol,
            target=target)
        if X is None or len(y) == 0:
            print(f"[{key}] no slots, skipped")
            continue
        print(f"\n[{key}] {len(y)} rows, mean|y| = {np.mean(np.abs(y)):.4e}")
        model = _fit_symbolic_regression(
            X, y.reshape(-1, 1), variable_names=names,
            output_directory=pysr_root, run_id=f"{run_id}_{key}")
        raw = best_equation_strings(model)[0]
        clean = _snap_equation(raw)
        results[key] = (raw, clean)
        details[key] = {
            "raw_l1": _expression_l1_loss(raw, X, names, y),
            "clean_l1": _expression_l1_loss(clean, X, names, y),
            "rows": int(len(y)),
            "mean_abs": float(np.mean(np.abs(y))),
        }
        print(f"  [{key}] raw:   {raw}")
        print(f"  [{key}] clean: {clean}")
        print(f"  [{key}] L1 raw {details[key]['raw_l1']} "
              f"-> clean {details[key]['clean_l1']}  "
              f"(predicting 0 gives {details[key]['mean_abs']:.4e})")
        _save("running")
    _save("complete")
    print(f"\nWrote {log_path}")
    return results


def get_jkl_block_output_directory(molecule=None, basis=None,
                                   inter_suffix=None):
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    subdir = str(getattr(cfg, "JKL_BLOCK_OUTPUT_SUBDIR", "jkl_blocks")).strip()
    if (not subdir or subdir in {".", ".."}
            or os.path.basename(subdir) != subdir
            or any(token in subdir for token in ("/", "\\"))):
        raise ValueError(
            "JKL_BLOCK_OUTPUT_SUBDIR must be one simple directory name"
        )
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis
    )
    # Tag the leaf with the regression-time flags so the combinations of
    # target x joint-loss x inter-handling coexist instead of overwriting.
    joint = bool(getattr(cfg, "JKL_JOINT_LOSS", False))
    root = os.path.join(calculation_dir, "block_discovery")
    if inter_suffix is None:
        want = getattr(cfg, "JKL_JOINT_INTER", False)
        auto = isinstance(want, str) and want.strip().lower() == "auto"
        if auto:
            # The fit recorded its own decision as a folder; read it back.
            base = f"{subdir}_{_jkl_target()}" + ("_joint" if joint else "_perblock")
            inter_suffix = next(
                (suf for suf in ("_zerointer", "_inter", "")
                 if os.path.isdir(os.path.join(root, base + suf))), "")
        elif bool(want):
            inter_suffix = ("_zerointer"
                            if bool(getattr(cfg, "JKL_ZERO_INTER", False))
                            else "_inter")
        else:
            inter_suffix = ""
    tag = f"{subdir}_{_jkl_target()}"
    if joint:
        tag += "_joint"
        tag += str(inter_suffix or "")
    else:
        tag += "_perblock"
    return os.path.join(calculation_dir, "block_discovery", tag)


def _write_block_expression_artifact(
        path, results, jobs, pairs, active, inactive, job_details, *,
        molecule, basis, status, run_id, started_at, finished_at,
        elapsed_seconds, pysr_settings):
    """Persist recovered block laws and their conventions as structured JSON."""
    job_lookup = {
        key: {"pattern": pattern, "regime": subset, "label": note}
        for key, pattern, subset, note in jobs
    }
    expressions = {}
    for key, (raw, clean) in results.items():
        expressions[key] = {
            **job_lookup[key],
            "features": job_details.get(key, {}).get("features", []),
            "training_rows": job_details.get(key, {}).get("training_rows"),
            "raw": str(raw),
            "clean": str(clean),
            "raw_l1_loss": job_details.get(key, {}).get("raw_l1_loss"),
            "clean_l1_loss": job_details.get(key, {}).get("clean_l1_loss"),
            "clean_minus_raw_l1_loss":
                job_details.get(key, {}).get("clean_minus_raw_l1_loss"),
            "clean_relative_l1_loss_increase":
                job_details.get(key, {}).get("clean_relative_l1_loss_increase"),
            "target_mean_abs": job_details.get(key, {}).get("target_mean_abs"),
            "snapping_changed_expression":
                job_details.get(key, {}).get("snapping_changed_expression"),
        }
    payload = {
        "schema_version": 2,
        "status": status,
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "elapsed_seconds": float(elapsed_seconds),
        "dataset": get_calculation_name(TEMPLATE, molecule=molecule),
        "geometry_mode": molecule,
        "basis": basis,
        "target": "Delta = D - D0 = (Gamma - Gamma0) / 2",
        "occupation_convention": "n_p = occupation_spin_summed / 2 in [0,1]",
        "pair_order": "p < q; predictions copied to tensor-equivalent slots",
        "pairing": "orbital mutual information",
        "orbital_subspaces": [list(map(int, group)) for group in (pairs or [])],
        "active_orbitals": list(map(int, active or [])),
        "inactive_orbitals": list(map(int, inactive)),
        "symbolic_regression": {
            "model_selection": pysr_settings["model_selection"],
            "batching": pysr_settings["batching"],
            "batch_size": pysr_settings["batch_size"],
            "elementwise_loss": pysr_settings["elementwise_loss"],
            "precision": int(pysr_settings["precision"]),
            "binary_operators": list(pysr_settings["binary_operators"]),
            "unary_operators": list(pysr_settings["unary_operators"]),
            "maxsize": int(pysr_settings["maxsize"]),
            "maxdepth": int(pysr_settings["maxdepth"]),
            "populations": int(pysr_settings["populations"]),
            "population_size": int(pysr_settings["population_size"]),
            "niterations": int(pysr_settings["niterations"]),
            "timeout_hours_per_block": float(pysr_settings["timeout_hours"]),
            "early_stop_condition": pysr_settings["early_stop_condition"],
            "warmup_maxsize_by": float(pysr_settings["warmup_maxsize_by"]),
            "random_state": pysr_settings["random_state"],
            "configured_procs": int(pysr_settings["procs"]),
            "parallelism": (
                "multiprocessing"
                if pysr_settings["random_state"] is None else "serial"
            ),
            "deterministic": pysr_settings["random_state"] is not None,
            "effective_procs": (
                int(pysr_settings["procs"])
                if pysr_settings["random_state"] is None else 1
            ),
        },
        "jobs": job_details,
        "expressions": expressions,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def run_jkl_block_discovery(molecule=None, basis=None, output_dir=None):
    """Fit signed occupation-based laws for the off-diagonal J/K/L cumulants.

    Mutual information supplies fixed orbital subspaces. Separate laws are fitted
    for intra- and inter-subspace pairs. Only p < q is fitted, and sgn is passed
    to every J/K/L fit.
    """
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    molecule = str(molecule)
    basis = str(basis)
    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=basis
    )
    pairs = _mutual_information_pairing(
        n_data, molecule=molecule, basis=basis
    )
    print(f"auto-derived orbital subspaces (mutual information): {pairs}")
    same_pair, sgn = _orbital_pairing(n_data.mean(0), pairs)
    ls_sign = _ls_signs(n_data, rdm2_no_data, same_pair)
    bad, checked = _ls_sign_consistency(n_data, rdm2_no_data, same_pair, ls_sign)
    print(f"Loewdin-Shull signs: {checked} pair signs checked, "
          f"{bad} not reproduced by s_p*s_q "
          f"({100.0 * bad / max(checked, 1):.2f}%)")
    if bad:
        print("  WARNING: the sign structure does not factorise; folding it "
              "out of the pqpq target discards information")
    flips = int(np.count_nonzero(np.any(np.diff(ls_sign, axis=0) != 0, axis=1)))
    print(f"  s_p changes at {flips} of {ls_sign.shape[0] - 1} geometry steps")
    active = _active_orbitals(same_pair)
    print(f"active orbitals (in a subspace): {active}")
    inactive = sorted(set(range(norb)) - set(active))
    if inactive:
        print(f"excluded orbitals (no MI-subspace partner): {inactive}")
    for p in active:
        partners = [f"{q}(sgn{int(sgn[p, q]):+d})"
                    for q in range(norb) if q != p and same_pair[p, q] > 0.5]
        print(f"  orbital {p}: {', '.join(partners) if partners else '(none)'}")

    subsets = ("intra", "inter")
    blocks = [("ppqq", "direct/J"),
              ("pqqp", "exchange/K"),
              ("pqpq", "transfer/L")]
    jobs = [(f"{pattern}|{subset}", pattern, subset, note)
            for pattern, note in blocks for subset in subsets]

    fit_inter, inter_suffix = _jkl_inter_mode(n_data, pairs, molecule, basis)
    # output_dir redirects every artifact of this run. Use it for short test
    # fits: without it a 2-iteration run overwrites the real result in place.
    outdir = output_dir or get_jkl_block_output_directory(
        molecule=molecule, basis=basis, inter_suffix=inter_suffix
    )
    outdir = os.fspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    pysr_root = os.path.join(outdir, "pysr_runs")
    os.makedirs(pysr_root, exist_ok=True)
    log_path = os.path.join(outdir, "jkl_block_equations.log")
    artifact_path = os.path.join(outdir, "jkl_block_results.json")
    timing_path = os.path.join(outdir, "jkl_block_timing.log")
    run_id = datetime.now(timezone.utc).strftime("jkl_%Y%m%d_%H%M%S_%f")
    started_at = datetime.now(timezone.utc).isoformat()
    started_clock = time.monotonic()
    pysr_settings = _get_pysr_settings()
    job_details = {}

    def _save(results, status, finished_at=None):
        elapsed_seconds = time.monotonic() - started_clock
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"# status = {status}\n")
            f.write(f"# dataset = {get_calculation_name(TEMPLATE, molecule=molecule)}\n")
            f.write(f"# geometry_mode = {molecule}\n")
            f.write(f"# basis = {basis}\n")
            f.write(
                f"# elementwise_loss = {pysr_settings['elementwise_loss']}\n"
            )
            f.write(
                "# early_stop_condition = "
                f"{pysr_settings['early_stop_condition']}\n"
            )
            f.write(f"# random_state = {pysr_settings['random_state']}\n")
            f.write(
                "# execution = "
                + (
                    "multiprocessing/stochastic\n"
                    if pysr_settings["random_state"] is None
                    else "serial/deterministic\n"
                )
            )
            for k, _, _, _ in jobs:
                if k in results:
                    raw, clean = results[k]
                    detail = job_details.get(k, {})
                    f.write(f"Delta[{k}] = {raw}\n")
                    f.write(f"Delta_clean[{k}] = {clean}\n")
                    rl, cl = detail.get("raw_l1_loss"), detail.get("clean_l1_loss")
                    if rl is not None and cl is not None:
                        rel = detail.get("clean_relative_l1_loss_increase")
                        f.write(
                            f"# L1[{k}] raw = {rl:.6e}, clean = {cl:.6e}"
                            + (f", clean/raw - 1 = {rel:+.4%}" if rel is not None
                               else "")
                            + f", target mean|y| = {detail.get('target_mean_abs'):.6e}\n"
                        )
        _write_block_expression_artifact(
            artifact_path, results, jobs, pairs, active, inactive, job_details,
            molecule=molecule, basis=basis, status=status, run_id=run_id,
            started_at=started_at, finished_at=finished_at,
            elapsed_seconds=elapsed_seconds, pysr_settings=pysr_settings,
        )
        with open(timing_path, "w", encoding="utf-8") as f:
            skipped_jobs = sum(
                bool(details.get("skipped"))
                for details in job_details.values()
            )
            f.write(f"status = {status}\n")
            f.write(f"run_id = {run_id}\n")
            f.write(f"started_at_utc = {started_at}\n")
            f.write(f"finished_at_utc = {finished_at}\n")
            f.write(f"elapsed_seconds = {elapsed_seconds:.6f}\n")
            f.write(f"completed_fit_jobs = {len(results)}\n")
            f.write(f"skipped_jobs = {skipped_jobs}\n")
            f.write(
                f"accounted_jobs = {len(results) + skipped_jobs}/{len(jobs)}\n"
            )

    results, key, sink = {}, None, {}
    _save(results, "running")

    if bool(getattr(cfg, "JKL_JOINT_LOSS", False)):
        # ONE PySR run, ONE scalar loss, three sub-expressions searched together,
        # with the D-condition as extra rows whose target is zero. Only possible
        # jointly: J >= |K| is a property of the 2x2 sector the two share, so a
        # loss that sees one block at a time is structurally blind to it.
        from pysr import TemplateExpressionSpec
        cw = float(getattr(cfg, "JKL_CONSTRAINT_WEIGHT", 1.0))
        want_inter = fit_inter
        X, y, w, names, sizes = _joint_jkl_dataset(
            n_data, rdm2_no_data, pairs,
            float(getattr(cfg, "JKL_BLOCK_RTOL", 1e-5)), cw,
            include_inter=want_inter, molecule=molecule, basis=basis)
        if X is None:
            raise ValueError("joint J/K/L fit found no usable block pairs")
        # A single geminal has no inter pairs, so the inter blocks drop out on
        # their own and the template must not ask for them.
        has_inter = any(k.endswith("|inter") and k != "constraint|inter"
                        for k in sizes)
        print(f"\nJoint J/K/L fit: {sizes} -> {len(y)} rows in ONE dataset, "
              f"constraint weight {cw}, inter blocks {'ON' if has_inter else 'off'}")
        spec = TemplateExpressionSpec(
            expressions=_joint_expressions(has_inter), variable_names=names,
            combine=_joint_combine(has_inter))
        guesses = None
        if bool(getattr(cfg, "JKL_SEED_PNOF5", False)):
            if bool(getattr(cfg, "JKL_FIT_RESIDUAL", False)):
                print("JKL_SEED_PNOF5 ignored: the target is already the "
                      "residual to PNOF5, so the correct seed is zero.")
            else:
                guesses = _pnof5_guess(has_inter)
                print(f"seeding the population with PNOF5: {guesses[0]}")
        alpha = float(getattr(cfg, "JKL_TRACE_WEIGHT", 0.0))
        lfe = None
        if alpha > 0.0 and "tw" in names:
            lfe = _trace_loss_expression(names, alpha)
            print(f"trace condition ON: alpha={alpha:g}, "
                  f"Tr(Gamma) target N(N-1) rebuilt per geometry from the J rows")
            if getattr(cfg, "BATCHING", False) is True:
                print("  WARNING: BATCHING is on. The trace sums ALL J rows of a "
                      "geometry; a batch holds a random subset, so the penalty is "
                      "computed on partial sums and is WRONG (silently).")
        model = _fit_symbolic_regression(
            X, y.reshape(-1, 1), variable_names=names, sink=sink,
            weights=w, expression_spec=spec, loss_function_expression=lfe,
            guesses=guesses,
            output_directory=pysr_root, run_id=f"{run_id}_joint")
        text = best_equation_strings(model)[0]
        subs = _split_template_equation(text)
        if _jk_frozen():
            # J and K were literals in the template, so PySR reports no
            # sub-expression for them. Put PNOF5 back so the reconstruction and
            # the logs see all six blocks as usual.
            _rz = bool(getattr(cfg, "JKL_FIT_RESIDUAL", False))
            subs.setdefault("fJ", "0" if _rz else "-2*n_p*n_q")
            subs.setdefault("fK", "0" if _rz else "n_p*n_q")
            if has_inter:
                subs.setdefault("fJx", "0")
                subs.setdefault("fKx", "0")
        mapping = [("fJ", "ppqq", "intra"), ("fK", "pqqp", "intra"),
                   ("fL", "pqpq", "intra")]
        if has_inter:
            mapping += [("fJx", "ppqq", "inter"), ("fKx", "pqqp", "inter"),
                        ("fLx", "pqpq", "inter")]
        for tag, pattern, subset in mapping:
            key = f"{pattern}|{subset}"
            raw = subs.get(tag)
            if raw is None:
                continue
            clean = _snap_equation(raw)
            results[key] = (raw, clean)
            if _jkl_target() == "element":
                sp_, _ = _orbital_pairing(n_data.mean(0), pairs)
                Xb, yb, nb = _block_dataset(
                    n_data, rdm2_no_data, sp_,
                    _ls_signs(n_data, rdm2_no_data, sp_), pattern, subset)
            else:
                Xb, yb, nb, _ = _block_invariant_dataset(
                    n_data, rdm2_no_data, pairs, pattern,
                    float(getattr(cfg, "JKL_BLOCK_RTOL", 1e-5)))
            rl = _expression_l1_loss(raw, Xb, nb, yb)
            cl = _expression_l1_loss(clean, Xb, nb, yb)
            job_details[key] = {
                "features": list(nb), "training_rows": int(len(yb)),
                "joint_fit": True, "raw_l1_loss": rl, "clean_l1_loss": cl,
                "target_mean_abs": float(np.mean(np.abs(yb))),
                "snapping_changed_expression": clean != raw,
            }
            print(f"  [{key}] raw:   {raw}")
            print(f"  [{key}] clean: {clean}")
            if rl is not None:
                print(f"  [{key}] L1 raw {rl:.3e} -> clean {cl:.3e}")
        _save(results, "complete", datetime.now(timezone.utc).isoformat())
        return results

    try:
        for key, pattern, subset, note in jobs:
            sink.clear()
            if _jkl_target() == "blockinvariant":
                # The block contraction has no intra/inter split: each block pair
                # carries N_intra copies of the intra law and the inter pairs
                # contribute zero, so the sum divided by N_intra IS the intra
                # law. Inter jobs are therefore skipped, and the reconstruction
                # leaves those pairs at the mean field -- exactly PNOF5's
                # inter = 0.
                if subset == "inter":
                    X = y = names = None
                    blocks = None
                else:
                    X, y, names, blocks = _block_invariant_dataset(
                        n_data, rdm2_no_data, pairs, pattern,
                        float(getattr(cfg, "JKL_BLOCK_RTOL", 1e-5))
                    )
                    if X is not None:
                        print(f"  {key}: blocks {[len(b) for b in blocks]} "
                              f"-> {X.shape[0]} gauge-invariant rows")
            else:
                X, y, names = _block_dataset(
                    n_data, rdm2_no_data, same_pair, ls_sign, pattern, subset
                )
            if X is None:
                job_details[key] = {"skipped": True, "training_rows": 0}
                _save(results, "running")
                continue
            pysr_run_id = f"{run_id}_{pattern}_{subset}"
            job_details[key] = {
                "features": list(names),
                "training_rows": int(X.shape[0]),
                "pysr_run_id": pysr_run_id,
            }
            print(f"\n--- Delta[{key}] ({note}) rows={X.shape[0]} feats={names} ---")
            model = _fit_symbolic_regression(
                X, y, variable_names=names, sink=sink,
                output_directory=pysr_root, run_id=pysr_run_id,
            )
            raw = best_equation_strings(model)[0]
            clean = _snap_equation(raw)
            results[key] = (raw, clean)
            # Constant snapping can delete whole terms (any |c| <= 1e-2 becomes
            # zero), so record what the more compact form actually costs.
            raw_loss = _expression_l1_loss(raw, X, names, y)
            clean_loss = _expression_l1_loss(clean, X, names, y)
            scale = float(np.mean(np.abs(y)))
            job_details[key].update({
                "raw_l1_loss": raw_loss,
                "clean_l1_loss": clean_loss,
                "target_mean_abs": scale,
                "clean_minus_raw_l1_loss": (
                    None if raw_loss is None or clean_loss is None
                    else clean_loss - raw_loss
                ),
                "clean_relative_l1_loss_increase": (
                    None if not raw_loss or clean_loss is None
                    else (clean_loss - raw_loss) / raw_loss
                ),
                "snapping_changed_expression": clean != raw,
            })
            print(f"  [{key}] raw:   {raw}")
            print(f"  [{key}] clean: {clean}")
            if raw_loss is not None and clean_loss is not None:
                extra = ("" if not raw_loss else
                         f"  ({100*(clean_loss-raw_loss)/raw_loss:+.2f}% vs raw)")
                print(f"  [{key}] L1 loss raw {raw_loss:.3e} -> "
                      f"clean {clean_loss:.3e}{extra}"
                      f"   [target mean|y| = {scale:.3e}]")
            _save(results, "running")
    except (KeyboardInterrupt, Exception) as err:
        partial = _recover_best_equation(sink.get("model"))
        if partial is not None and key is not None and key not in results:
            results[key] = (partial, _snap_equation(partial))
        status = "interrupted" if isinstance(err, KeyboardInterrupt) else "error"
        finished_at = datetime.now(timezone.utc).isoformat()
        _save(results, status, finished_at=finished_at)
        print(f"\nInterrupted ({type(err).__name__}); saved {len(results)} "
              f"block(s) to {log_path}")
        raise
    finished_at = datetime.now(timezone.utc).isoformat()
    _save(results, "complete", finished_at=finished_at)
    print(f"\nWrote {log_path}")
    print(f"Wrote {artifact_path}")
    print(f"Wrote {timing_path}")
    return results


def run_block_regression(molecule=None, basis=None):
    return run_jkl_block_discovery(molecule=molecule, basis=basis)
