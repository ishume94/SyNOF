import os 
import numpy as np 

from synof.utils import get_molecule_name
from synof.template import TEMPLATE
from natsort import natsorted
from synof import config as cfg

RDM2_SYM_TOL = cfg.RDM2_SYM_TOL

def unflatten_to_2rdm(vec, norb):
    return vec.reshape(norb, norb, norb, norb)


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


def _pass_integrals_enabled():
    return bool(getattr(cfg, "PASS_INTEGRALS", False))


def _prefer_occupations_enabled():
    return bool(getattr(cfg, "PREFER_OCCUPATIONS", False))


def _occupation_feature_names(norb):
    return [f"n_{i}" for i in range(norb)]


def _one_body_integral_indices(norb):
    return [(i, j) for i in range(norb) for j in range(i, norb)]


def _two_body_integral_indices(norb):
    pair_indices = _one_body_integral_indices(norb)
    return [
        (p, q, r, s)
        for pair_pos, (p, q) in enumerate(pair_indices)
        for r, s in pair_indices[pair_pos:]
    ]


def _integral_feature_names(norb):
    h_names = [f"h_{i}_{j}" for i, j in _one_body_integral_indices(norb)]
    g_names = [
        f"g_{p}_{q}_{r}_{s}"
        for p, q, r, s in _two_body_integral_indices(norb)
    ]
    return h_names + g_names


def _occupation_preference_complexities(feature_names):
    occupation_complexity = float(getattr(cfg, "OCCUPATION_VARIABLE_COMPLEXITY", 1))
    integral_complexity = float(getattr(cfg, "INTEGRAL_VARIABLE_COMPLEXITY", 8))
    return [
        occupation_complexity if str(name).startswith("n_") else integral_complexity
        for name in feature_names
    ]


def _select_integral_features(h_no_data, g_no_data, norb):
    h_features = np.stack(
        [h_no_data[:, i, j] for i, j in _one_body_integral_indices(norb)],
        axis=1,
    )
    g_features = np.stack(
        [g_no_data[:, p, q, r, s] for p, q, r, s in _two_body_integral_indices(norb)],
        axis=1,
    )
    return h_features, g_features


def _print_integral_input_reduction(norb):
    h_full = norb**2
    h_unique = len(_one_body_integral_indices(norb))
    g_full = norb**4
    g_unique = len(_two_body_integral_indices(norb))
    print(
        f"One-body integral symmetry. Reducing inputs from {h_full} to "
        f"{h_unique} unique terms."
    )
    print(
        f"Two-body integral symmetry. Reducing inputs from {g_full} to "
        f"{g_unique} unique terms."
    )


def _print_regression_input_summary(n_inputs, norb, feature_names):
    print(f"  Unique input variables for SR: {n_inputs}")
    if feature_names is None or n_inputs == norb:
        print(f"    occupations: {norb}")
        if _prefer_occupations_enabled():
            print(
                "    occupation preference complexities: "
                f"occupations={getattr(cfg, 'OCCUPATION_VARIABLE_COMPLEXITY', 1)}"
            )
        return

    n_occ = norb
    n_h = len(_one_body_integral_indices(norb))
    n_g = len(_two_body_integral_indices(norb))
    print(f"    occupations: {n_occ}")
    print(f"    one-body integrals: {n_h}")
    print(f"    two-body integrals: {n_g}")
    if _prefer_occupations_enabled():
        print(
            "    occupation preference complexities: "
            f"occupations={getattr(cfg, 'OCCUPATION_VARIABLE_COMPLEXITY', 1)}, "
            f"integrals={getattr(cfg, 'INTEGRAL_VARIABLE_COMPLEXITY', 8)}"
        )


def _check_file_alignment(reference_files, candidate_files, label):
    ref_dirs = [os.path.dirname(path) for path in reference_files]
    candidate_dirs = [os.path.dirname(path) for path in candidate_files]
    if ref_dirs != candidate_dirs:
        raise ValueError(
            f"{label} files do not align with occupation files. "
            "Check for missing or extra per-geometry outputs."
        )


def load_regression_data(return_feature_names=False, include_integrals=None):
    mol_name = get_molecule_name(TEMPLATE)
    calc_base_dir = f"{mol_name}_calculations"
    pass_integrals = _pass_integrals_enabled() if include_integrals is None else include_integrals

    file_n_list = []
    file_rdm2_no_list = []
    file_h_no_list = []
    file_g_no_list = []

    for root, dirs, files in os.walk(calc_base_dir):
        for file in files:
            if file.endswith("_occ_spin_summed.npy"):
                file_n_list.append(os.path.join(root, file))
            elif file.endswith("_rdm2_no.npy"):
                file_rdm2_no_list.append(os.path.join(root, file))
            elif file.endswith("_h_no.npy"):
                file_h_no_list.append(os.path.join(root, file))
            elif file.endswith("_g_no.npy"):
                file_g_no_list.append(os.path.join(root, file))

    file_n_list = natsorted(file_n_list)
    file_rdm2_no_list = natsorted(file_rdm2_no_list)
    file_h_no_list = natsorted(file_h_no_list)
    file_g_no_list = natsorted(file_g_no_list)

    print(f"Found {len(file_n_list)} occupation files")
    print(f"Found {len(file_rdm2_no_list)} 2-RDM files")
    if pass_integrals:
        print(f"Found {len(file_h_no_list)} one-body integral files")
        print(f"Found {len(file_g_no_list)} two-body integral files")

    if not file_n_list or not file_rdm2_no_list:
        raise FileNotFoundError(
            f"Missing regression inputs under '{calc_base_dir}'. "
            "Run the calculation pipeline first."
        )
    if pass_integrals and (not file_h_no_list or not file_g_no_list):
        raise FileNotFoundError(
            f"PASS_INTEGRALS=True but missing integral inputs under '{calc_base_dir}'. "
            "Regenerate the calculation data with PASS_INTEGRALS=True."
        )

    n_data = np.array([np.load(fname) for fname in file_n_list])
    rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

    n_samples, norb, _, _, _ = rdm2_no_data.shape
    assert n_data.shape[0] == n_samples, "X and y sample counts differ"
    assert n_data.shape[1] == norb, "Occupations length must match norb"

    X_data = n_data
    feature_names = _occupation_feature_names(norb) if _prefer_occupations_enabled() else None

    if pass_integrals:
        _check_file_alignment(file_n_list, file_h_no_list, "One-body integral")
        _check_file_alignment(file_n_list, file_g_no_list, "Two-body integral")

        h_no_data = np.array([np.load(fname) for fname in file_h_no_list])
        g_no_data = np.array([np.load(fname) for fname in file_g_no_list])
        h_no_data = np.real_if_close(h_no_data, tol=1000)
        g_no_data = np.real_if_close(g_no_data, tol=1000)
        if np.iscomplexobj(h_no_data) or np.iscomplexobj(g_no_data):
            raise ValueError(
                "Integral data contains non-negligible imaginary components; "
                "PySR regression inputs must be real."
            )

        expected_h_shape = (n_samples, norb, norb)
        expected_g_shape = (n_samples, norb, norb, norb, norb)
        if h_no_data.shape != expected_h_shape:
            raise ValueError(
                f"One-body integral data shape {h_no_data.shape} does not match "
                f"expected {expected_h_shape}."
            )
        if g_no_data.shape != expected_g_shape:
            raise ValueError(
                f"Two-body integral data shape {g_no_data.shape} does not match "
                f"expected {expected_g_shape}."
            )

        h_features, g_features = _select_integral_features(h_no_data, g_no_data, norb)
        _print_integral_input_reduction(norb)
        X_data = np.concatenate([n_data, h_features, g_features], axis=1)
        feature_names = _occupation_feature_names(norb) + _integral_feature_names(norb)

    print(
        f"Data shape: {n_samples} samples, {norb} orbitals, "
        f"{X_data.shape[1]} regression inputs"
    )
    if return_feature_names:
        return X_data, rdm2_no_data, norb, feature_names
    return X_data, rdm2_no_data, norb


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
    prefer_occupations = bool(getattr(cfg, "PREFER_OCCUPATIONS", False))
    complexity_of_operators = getattr(
        cfg,
        "COMPLEXITY_OF_OPERATORS",
        getattr(cfg, "PYSR_COMPLEXITY_OF_OPERATORS", None),
    )
    complexity_of_constants = getattr(
        cfg,
        "COMPLEXITY_OF_CONSTANTS",
        getattr(cfg, "PYSR_COMPLEXITY_OF_CONSTANTS", None),
    )
    extra_sympy_mappings = getattr(
        cfg,
        "EXTRA_SYMPY_MAPPINGS",
        getattr(cfg, "PYSR_EXTRA_SYMPY_MAPPINGS", None),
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
        getattr(cfg, "PYSR_EARLY_STOP_CONDITION", "f(loss, complexity) = (loss < 10e-6)"),
    )
    warmup_maxsize_by = float(
        getattr(cfg, "WARMUP_MAXSIZE_BY", getattr(cfg, "PYSR_WARMUP_MAXSIZE_BY", 0.2 * 0.001))
    )
    procs = int(getattr(cfg, "PROCS", getattr(cfg, "PYSR_PROCS", 192)))
    random_state = getattr(cfg, "RANDOM_STATE", getattr(cfg, "PYSR_RANDOM_STATE", None))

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
    unary_operators = list(custom_operators)
    if complexity_of_operators is not None:
        complexity_of_operators = dict(complexity_of_operators)
    if complexity_of_constants is not None:
        if not isinstance(
            complexity_of_constants,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError("COMPLEXITY_OF_CONSTANTS must be numeric when set.")
        complexity_of_constants = float(complexity_of_constants)
        if complexity_of_constants < 0:
            raise ValueError("COMPLEXITY_OF_CONSTANTS must be >= 0 when set.")
    if extra_sympy_mappings is not None:
        extra_sympy_mappings = dict(extra_sympy_mappings)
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
    if not isinstance(early_stop_condition, str) or not early_stop_condition:
        raise TypeError("EARLY_STOP_CONDITION must be a non-empty string.")
    if warmup_maxsize_by < 0:
        raise ValueError("WARMUP_MAXSIZE_BY must be >= 0.")
    if procs <= 0:
        raise ValueError("PROCS must be > 0.")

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
        "unary_operators": unary_operators,
        "prefer_occupations": prefer_occupations,
        "complexity_of_operators": complexity_of_operators,
        "complexity_of_constants": complexity_of_constants,
        "extra_sympy_mappings": extra_sympy_mappings,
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
    print(f"  PySR prefer occupations: {settings['prefer_occupations']}")
    print(f"  PySR complexity_of_operators: {settings['complexity_of_operators']}")
    print(f"  PySR complexity_of_constants: {settings['complexity_of_constants']}")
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


def refresh_loaded_pysr_model(model):
    settings = _get_pysr_settings()
    extra_sympy_mappings = settings["extra_sympy_mappings"]

    if not extra_sympy_mappings:
        return model
    if not hasattr(model, "set_params"):
        raise TypeError("Loaded PySR model does not expose set_params().")
    if not hasattr(model, "refresh"):
        raise TypeError("Loaded PySR model does not expose refresh().")

    model.set_params(extra_sympy_mappings=extra_sympy_mappings)
    model.refresh()
    print(
        "Refreshed loaded PySR model with custom SymPy mappings: "
        f"{sorted(extra_sympy_mappings)}"
    )
    return model


def _fit_symbolic_regression(X, Y, feature_names=None, *, weights=None,
                             occupation_preference=True, **pysr_options):
    from pysr import PySRRegressor
    print("Fitting PySR model...")
    settings = _get_pysr_settings()
    settings.update({key: value for key, value in pysr_options.items() if key in settings})
    settings["prefer_occupations"] &= occupation_preference
    _print_pysr_settings(settings)
    fit_kwargs = {}
    if feature_names is not None:
        if len(feature_names) != X.shape[1]:
            raise ValueError(
                f"Received {len(feature_names)} feature names for "
                f"{X.shape[1]} regression inputs."
            )
        fit_kwargs["variable_names"] = feature_names
        print(f"  PySR variable names: {len(feature_names)} named inputs")
        if occupation_preference and settings["prefer_occupations"]:
            fit_kwargs["complexity_of_variables"] = _occupation_preference_complexities(
                feature_names
            )
            print(
                "  PySR complexity_of_variables: "
                f"{len(fit_kwargs['complexity_of_variables'])} weighted inputs"
            )

    kwargs = dict(
        model_selection=settings["model_selection"],
        elementwise_loss=settings["elementwise_loss"],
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
        procs=settings["procs"],
        random_state=settings["random_state"],
        complexity_of_operators=settings["complexity_of_operators"],
        complexity_of_constants=settings["complexity_of_constants"],
        extra_sympy_mappings=settings["extra_sympy_mappings"],
    )
    kwargs.update(pysr_options)
    model = PySRRegressor(**kwargs)
    if weights is not None:
        fit_kwargs["weights"] = weights
    model.fit(X, Y, **fit_kwargs)
    print("PySR fitting complete!")
    return model


def run_regression():
    print("\n" + "=" * 60)
    print("Starting symbolic regression...")
    print("=" * 60)
    
    n_data, rdm2_no_data, norb, feature_names = load_regression_data(
        return_feature_names=True
    )
    y_reshaped, symmetry_groups = prepare_regression_targets(rdm2_no_data, norb)
    y_processed, active_mask = preprocess_regression_targets(y_reshaped)
    _print_regression_input_summary(n_data.shape[1], norb, feature_names)

    n_samples, n_outputs = y_processed.shape
    yhat_outputs = np.zeros((n_samples, n_outputs), dtype=float)
    eq_outputs = np.full(n_outputs, "0", dtype=object)

    if np.any(active_mask):
        model = _fit_symbolic_regression(
            n_data,
            y_processed[:, active_mask],
            feature_names=feature_names,
        )
        yhat_active = model.predict(n_data)
        if np.ndim(yhat_active) == 1:
            yhat_active = yhat_active[:, None]
        yhat_outputs[:, active_mask] = yhat_active
        eq_outputs[np.where(active_mask)[0]] = np.array(best_equation_strings(model), dtype=object)
    else:
        model = None
        print("All outputs were pruned by PRUNE_ALL_R. Skipping symbolic regression.")

    # 1) Numeric predictions on training (or new) X: Very important to calculate errors with the final results!!
    Yhat_tensor = output_predictions_to_tensor(
        yhat_outputs, norb, symmetry_groups=symmetry_groups
    )   # shape: (n_samples, norb, norb, norb, norb)
    # Symbolic best-fit formulas for each (p,q,r,s):
    eq_tensor = output_equations_to_tensor(
        eq_outputs.tolist(), norb, symmetry_groups=symmetry_groups
    )           # shape: (norb, norb, norb, norb)

    return model, Yhat_tensor, eq_tensor
