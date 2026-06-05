import os
import json
import shutil
import numpy as np
import sympy as sp

from synof.utils import get_molecule_name
from synof.template import TEMPLATE
from natsort import natsorted
from pysr import PySRRegressor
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


def load_regression_data():
    mol_name = get_molecule_name(TEMPLATE)
    calc_base_dir = f"{mol_name}_calculations"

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

    print(f"Found {len(file_n_list)} occupation files")
    print(f"Found {len(file_rdm2_no_list)} 2-RDM files")

    if not file_n_list or not file_rdm2_no_list:
        raise FileNotFoundError(
            f"Missing regression inputs under '{calc_base_dir}'. "
            "Run the calculation pipeline first."
        )

    n_data = np.array([np.load(fname) for fname in file_n_list])
    rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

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


def _fit_symbolic_regression(X, Y, loss_function=None, variable_names=None,
                             extra_unary_operators=None, binary_operators=None,
                             weights=None):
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

    if loss_function is None:
        # Normal production path: built-in elementwise loss + parallel workers.
        kwargs["elementwise_loss"] = settings["elementwise_loss"]
        kwargs["procs"] = settings["procs"]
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

    if "sqrt" in settings["unary_operators"]:
        kwargs["nested_constraints"] = {"sqrt": {"sqrt": 0}}

    model = PySRRegressor(**kwargs)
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
    mol_name = get_molecule_name(TEMPLATE)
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
                f"2-RDM element for {get_molecule_name(TEMPLATE)} (norb={norb}); valid "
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
        "molecule": get_molecule_name(TEMPLATE),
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


def run_regression():
    print("\n" + "=" * 60)
    print("Starting symbolic regression...")
    print("=" * 60)
    
    n_data, rdm2_no_data, norb = load_regression_data()
    y_reshaped, symmetry_groups = prepare_regression_targets(rdm2_no_data, norb)
    y_processed, active_mask = preprocess_regression_targets(y_reshaped)

    # Optional SyFES-style search-trajectory logging (see cfg.SAVE_TRAJECTORY).
    save_traj = bool(getattr(cfg, "SAVE_TRAJECTORY", False))
    traj_targets, traj_loss = (None, None)
    if save_traj and np.any(active_mask):
        traj_targets, traj_loss = _setup_trajectory_logging(
            y_processed, active_mask, norb
        )

    n_samples, n_outputs = y_processed.shape
    yhat_outputs = np.zeros((n_samples, n_outputs), dtype=float)
    eq_outputs = np.full(n_outputs, "0", dtype=object)

    if np.any(active_mask):
        model = _fit_symbolic_regression(
            n_data, y_processed[:, active_mask], loss_function=traj_loss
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

    if traj_targets:
        _finalize_trajectory_logging(traj_targets, eq_tensor)

    return model, Yhat_tensor, eq_tensor


def _orbital_pairing(occ_mean):
    """Target-independent pairing and sign descriptors (never use the 2-RDM).

    sign: s_p = +1 if occ_mean[p] >= 1 else -1 (strong/weak from occupations
    only); sgn[p,q] = s_p*s_q reproduces the geminal-coefficient sign.
    same_pair: cfg.PNOF_PAIRS (the ansatz subspaces) when given. Otherwise, for a
    single geminal (one strongly occupied orbital) every orbital shares that one
    subspace; with >1 geminal the pairing is not a function of occupations, so
    PNOF_PAIRS is required rather than guessed or read off the target.
    Returns (same_pair, sgn) as (norb, norb) float matrices.
    """
    norb = occ_mean.shape[0]
    s = np.where(occ_mean >= 1.0, 1.0, -1.0)
    sgn = np.outer(s, s)
    np.fill_diagonal(sgn, 1.0)

    same_pair = np.zeros((norb, norb))
    np.fill_diagonal(same_pair, 1.0)
    pairs_cfg = getattr(cfg, "PNOF_PAIRS", None)
    if pairs_cfg is not None:
        for group in pairs_cfg:
            for a in group:
                for b in group:
                    same_pair[a, b] = 1.0
    else:
        nstrong = int(np.count_nonzero(occ_mean >= 1.0))
        if nstrong <= 1:
            same_pair[:] = 1.0
        else:
            raise ValueError(
                f"{nstrong} strongly occupied orbitals (>1 geminal); the pairing "
                "is not a function of occupations and is not read from the 2-RDM. "
                "Set cfg.PNOF_PAIRS to the ansatz subspaces, e.g. [[0,1],[2,3]]."
            )
    return same_pair, sgn


def _block_dataset(n_data, rdm2_no_data, same_pair, sgn, pattern,
                   extra=False, discover=False):
    """Pool every (geometry, ordered orbital-pair p!=q) row for one 2-RDM block.

    Both orderings (p,q) and (q,p) are emitted. The block target is symmetric
    under p<->q (e.g. D[p,q,p,q]=D[q,p,q,p]); emitting only p<q lets SR learn a
    one-sided reduction (e.g. sign(1-n_q) instead of sign(n_p-1)*sign(n_q-1))
    that is right on p<q but wrong on the swap. Both orderings forbid that.

    pattern in {"pqpq" (transfer), "ppqq" (direct), "pqqp" (exchange)}.
    discover=True withholds the same_pair/sgn descriptors AND the orbital indices,
    leaving only the occupations (n_p, n_q); paired with a 'sign' operator, SR must
    reconstruct the sign rule sign(n_p-1)*sign(n_q-1) from occupations alone. The
    indices are dropped because sign(q_idx-c) is an exact, cheaper sign-proxy that
    SR would take over the physics.
    extra=True appends red-herring features (R, a third orbital's occupation)
    that the law should NOT need.
    Returns (X, y, feature_names).
    """
    n_samples, norb = n_data.shape
    R_vals = np.linspace(cfg.R_MIN, cfg.R_MAX, n_samples)
    Xs, ys = [], []
    for p in range(norb):
        for q in range(norb):
            if q == p:
                continue
            if pattern == "pqpq":
                y = rdm2_no_data[:, p, q, p, q]
            elif pattern == "ppqq":
                y = rdm2_no_data[:, p, p, q, q]
            elif pattern == "pqqp":
                y = rdm2_no_data[:, p, q, q, p]
            else:
                raise ValueError(f"unknown block pattern '{pattern}'")
            if discover:
                cols = [n_data[:, p], n_data[:, q]]
                names = ["n_p", "n_q"]
            else:
                cols = [n_data[:, p], n_data[:, q],
                        np.full(n_samples, same_pair[p, q])]
                names = ["n_p", "n_q", "same_pair"]
                if pattern == "pqpq":
                    cols.append(np.full(n_samples, sgn[p, q]))
                    names.append("sgn")
            if extra:
                others = [k for k in range(norb) if k not in (p, q)]
                n_other = n_data[:, others].max(axis=1) if others \
                    else np.zeros(n_samples)
                cols.append(R_vals)
                names.append("R")
                if not discover:
                    cols += [np.full(n_samples, float(p)),
                             np.full(n_samples, float(q))]
                    names += ["p_idx", "q_idx"]
                cols.append(n_other)
                names.append("n_other")
            Xs.append(np.column_stack(cols))
            ys.append(y)
    return np.vstack(Xs), np.concatenate(ys), names


def _full_tensor_dataset(n_data, rdm2_no_data, occ_mean, zero_tol=1e-8, discover=False):
    """Pool every (geometry, full index tuple p,q,r,s) row into ONE dataset.

    Where _block_dataset fixes the index pattern per block, this loops over all
    (p,q,r,s) and hands SR the index-coincidence flags, so a single delta-gated
    expression can reproduce the whole 2-RDM: the blocks become one law. Features:
      occupations     n_p, n_q, n_r, n_s
      coincidences    eq_pq, eq_pr, eq_ps, eq_qr, eq_qs, eq_rs   (1.0 / 0.0)
      per-index signs s_p, s_q, s_r, s_s = sign(occ_mean-1), so SR can build the
                      transfer sign s_p*s_q.
    EVERY index tuple is kept, including the structurally-zero ones: dropping them
    made the gate flags eq_pr, eq_qs constant on the surviving support (where
    p==r and q==s always hold), hiding the very gate the single expression needs.
    To stop the structurally-zero majority (~94% of rows) from swamping the L1
    loss, per-row weights balance the zero and nonzero groups equally.
    With discover=True the per-index sign features are withheld so SR must rebuild
    the sign from occupations (paired with a 'sign' operator at fit time).
    Returns (X, y, feature_names, weights).
    """
    n_samples, norb = n_data.shape
    s_idx = np.where(occ_mean >= 1.0, 1.0, -1.0)
    names = ["n_p", "n_q", "n_r", "n_s",
             "eq_pq", "eq_pr", "eq_ps", "eq_qr", "eq_qs", "eq_rs"]
    if not discover:
        names += ["s_p", "s_q", "s_r", "s_s"]
    Xs, ys = [], []
    for p in range(norb):
        for q in range(norb):
            for r in range(norb):
                for s in range(norb):
                    y = rdm2_no_data[:, p, q, r, s]
                    cols = [n_data[:, p], n_data[:, q], n_data[:, r], n_data[:, s]]
                    for val in (p == q, p == r, p == s, q == r, q == s, r == s):
                        cols.append(np.full(n_samples, 1.0 if val else 0.0))
                    if not discover:
                        cols += [np.full(n_samples, s_idx[p]),
                                 np.full(n_samples, s_idx[q]),
                                 np.full(n_samples, s_idx[r]),
                                 np.full(n_samples, s_idx[s])]
                    Xs.append(np.column_stack(cols))
                    ys.append(y)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    nz = np.abs(y) > zero_tol
    weights = np.empty_like(y)
    weights[nz] = 0.5 / max(int(nz.sum()), 1)
    weights[~nz] = 0.5 / max(int((~nz).sum()), 1)

    #print("names:", names)
    #print("X:", X.shape, " y:", y.shape)
    #for i, nm in enumerate(names):
    #    print(f"  {nm:5s} row0={X[0, i]:+.4f}  unique[:8]={np.unique(X[:, i])[:8]}")
    #print(f"  y      min={y.min():+.4f} max={y.max():+.4f} nonzero={int(nz.sum())}")
    #assert 0, "feature inspection"

    return X, y, names, weights


def run_block_regression(overprovide=False, discover=False):
    """Recover one pooled symbolic expression per PNOF5 2-RDM block.

    Instead of fitting each Gamma_pqrs separately, pool all orbital pairs and
    geometries within a block and fit a single law. The same_pair/sgn descriptors
    come from occupations + the PNOF ansatz (cfg.PNOF_PAIRS), never from the 2-RDM.
    With overprovide=True, extra red-herring features are added so you can see
    whether SR discards them (a check that the law is genuinely general).
    With discover=True, same_pair/sgn AND the orbital indices are withheld; SR gets
    only the occupations (n_p, n_q) plus a 'sign' operator, so it must reconstruct
    the sign rule sign(n_p-1)*sign(n_q-1) from occupations alone.
    """
    print("\n" + "=" * 60)
    print("PNOF5 block regression (one pooled expression per block)")
    if discover:
        print("  discover mode: NO pairing/sgn/indices; features = n_p,n_q + 'sign' operator")
    else:
        print(f"  descriptors: occupations + PNOF_PAIRS ansatz (target-independent)")
    print(f"  overprovide red-herring features: {overprovide}")
    print("=" * 60)

    n_data, rdm2_no_data, norb = load_regression_data()
    occ_mean = n_data.mean(0)

    print("Mean natural occupations (spin-summed, 0..2):")
    print("  " + ", ".join(f"n{p}={occ_mean[p]:.4f}" for p in range(norb)))

    if discover:
        same_pair = sgn = None
        nstrong = int(np.count_nonzero(occ_mean >= 1.0))
        if nstrong <= 1:
            print("NOTE: single geminal (<=1 strongly occupied orbital). The pairing "
                  "is trivial, so this tests SIGN recovery only; success looks like "
                  "sign(n_p-1)*sign(n_q-1)*sqrt(n_p*n_q) for pqpq. Genuine pairing "
                  "discovery needs a multi-geminal molecule (e.g. LiH, H4).")
    else:
        same_pair, sgn = _orbital_pairing(occ_mean)
        print("Same-pair partners (from occupations + ansatz, not the 2-RDM):")
        for p in range(norb):
            partners = [
                f"{q}(sgn{int(sgn[p, q]):+d})"
                for q in range(norb) if q != p and same_pair[p, q] > 0.5
            ]
            print(f"  orbital {p}: {', '.join(partners) if partners else '(none)'}")

    blocks = [
        ("pqpq", "transfer ~ sgn*sqrt(same_pair*n_p*n_q)"),
        ("ppqq", "direct ~ (1-same_pair)*n_p*n_q; vanishes for a single geminal"),
        ("pqqp", "exchange ~ inter-pair only; vanishes for a single geminal"),
    ]
    results = {}
    for pattern, note in blocks:
        X, y, names = _block_dataset(
            n_data, rdm2_no_data, same_pair, sgn, pattern,
            extra=overprovide, discover=discover,
        )
        print(f"\n--- block D[{pattern}] ({note}) ---")
        print(f"    rows={X.shape[0]}, features={names}")
        model = _fit_symbolic_regression(
            X, y, variable_names=names,
            extra_unary_operators=["sign"] if discover else None,
        )
        eq = best_equation_strings(model)[0]
        results[pattern] = eq
        print(f"  [{pattern}] best: {eq}")

    outdir = f"{get_molecule_name(TEMPLATE)}_calculations"
    os.makedirs(outdir, exist_ok=True)
    suffix = ("_discover" if discover else "") + ("_overprovide" if overprovide else "")
    log_path = os.path.join(outdir, f"block_equations{suffix}.log")
    with open(log_path, "w") as f:
        for pattern, _ in blocks:
            f.write(f"D[{pattern}] = {results[pattern]}\n")
    print(f"\nWrote {log_path}")
    return results


def _canonicalize_equation(eq_str, names):
    """Reduce an SR equation with the exact identities its features obey, so the
    printed law drops meaningless artifacts without changing any prediction:
      eq_xy**k -> eq_xy   (coincidence flags are 0/1, hence idempotent)
      s_x**even -> 1, s_x**odd -> s_x, 1/s_x -> s_x   (per-index signs are +-1)
    These hold on every row, so the value is untouched; only the surface form
    shrinks. Conditional identities (e.g. n_r == n_p behind the gate) are NOT
    applied, since they only hold on the support, not globally.
    """
    syms = {nm: sp.Symbol(nm, real=True) for nm in names}
    expr = sp.sympify(eq_str, locals=syms)
    delta = {syms[nm] for nm in names if nm.startswith("eq_")}
    sign = {syms[nm] for nm in names if nm.startswith("s_")}

    def _is_reducible(e):
        return e.is_Pow and (
            (e.base in delta and e.exp.is_number and e.exp.is_positive)
            or (e.base in sign and e.exp.is_integer)
        )

    def _reduce(e):
        if e.base in delta:
            return e.base
        return e.base if int(e.exp) % 2 else sp.Integer(1)

    expr = sp.expand_power_base(expr, force=True)
    expr = expr.replace(_is_reducible, _reduce)
    expr = sp.powsimp(expr, force=True)
    return str(expr)


def run_full_tensor_regression(discover=False):
    """Fit ONE symbolic expression for the entire 2-RDM (all p,q,r,s).

    Generalizes run_block_regression: instead of one pooled law per block, pool
    every index tuple AND geometry and give SR the index-coincidence flags, so a
    single delta-gated expression reproduces the whole Gamma_pqrs. Loewdin-Shull
    guarantees this closed form exists and is exact for a 2-electron system (H2).
    With discover=True the per-index sign features are withheld and a 'sign'
    operator is supplied, so SR must reconstruct the Loewdin-Shull sign from the
    occupations (sign(n_p-1)*sign(n_q-1)) rather than being handed it.
    """
    print("\n" + "=" * 60)
    print("Full-tensor regression (ONE expression for all of Gamma_pqrs)")
    if discover:
        print("  discover mode: NO sign features; features = occupations + coincidence flags")
        print("  operators: + - * / sqrt sign (SR must rebuild the sign from occupations)")
    else:
        print("  features: occupations + coincidence flags + per-index signs")
        print("  operators: + - * / sqrt")
    print("=" * 60)

    n_data, rdm2_no_data, norb = load_regression_data()
    occ_mean = n_data.mean(0)
    print("Mean natural occupations (spin-summed, 0..2):")
    print("  " + ", ".join(f"n{p}={occ_mean[p]:.4f}" for p in range(norb)))
    if discover:
        nstrong = int(np.count_nonzero(occ_mean >= 1.0))
        if nstrong <= 1:
            print("NOTE: single geminal (<=1 strongly occupied orbital), so this tests "
                  "SIGN recovery only; success looks like "
                  "sign(n_p-1)*sign(n_q-1)*sqrt(n_p*n_q) on the transfer support.")

    X, y, names, weights = _full_tensor_dataset(n_data, rdm2_no_data, occ_mean,
                                                discover=discover)
    nnz = int((np.abs(y) > 1e-8).sum())
    print(f"\nPooled {X.shape[0]} rows over all index tuples x geometries "
          f"({nnz} nonzero; weights balance the structurally-zero majority)")
    print(f"    features = {names}")

    model = _fit_symbolic_regression(
        X, y, variable_names=names,
        binary_operators=["+", "-", "*", "/"],
        extra_unary_operators=["sign"] if discover else None,
        weights=weights,
    )
    eq = best_equation_strings(model)[0]
    eq = _canonicalize_equation(eq, names)
    print(f"\n[full tensor] best: {eq}")

    outdir = f"{get_molecule_name(TEMPLATE)}_calculations"
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "full_tensor_equation.log")
    with open(log_path, "w") as f:
        f.write(f"Gamma[p,q,r,s] = {eq}\n")
    print(f"Wrote {log_path}")
    return eq
