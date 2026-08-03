import os
import re
import json
import shutil
import numpy as np
import sympy as sp
from fractions import Fraction

from synof.utils import get_molecule_name, get_molecule_name_from_geometry
from synof.template import TEMPLATE, generate_atom_geometry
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
    """R (Angstrom) parsed from a <mol>_<R>/ folder name, e.g. HLi_2_5000 -> 2.5."""
    mt = re.search(r"_(\d+)_(\d+)$", os.path.basename(os.path.dirname(path)))
    return float(f"{mt.group(1)}.{mt.group(2)}") if mt else None


def load_regression_data(molecule=None, rmin=None, rmax=None):
    """Load occupations + NO-basis 2-RDMs for one molecule's R scan.

    molecule: MOLECULE-style name (e.g. "H4_linear") to read a system other than
    the configured one (its <mol>_calculations/ must already exist);
    None = the configured cfg.MOLECULE.
    rmin, rmax: keep only geometries with rmin <= R <= rmax (None = no bound).
    """
    if molecule is None:
        mol_name = get_molecule_name(TEMPLATE)
    else:
        mol_name = get_molecule_name_from_geometry(
            generate_atom_geometry(1.0, molecule))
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
                             weights=None, sink=None, print_settings=True):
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


def _orbital_pairing(occ_mean, pairs="config"):
    """Target-independent pairing and sign descriptors (never use the 2-RDM).

    sign: s_p = +1 if occ_mean[p] >= 1 else -1 (strong/weak from occupations
    only); sgn[p,q] = s_p*s_q reproduces the geminal-coefficient sign.
    same_pair: the ansatz subspaces when given -- pairs="config" reads
    cfg.PNOF_PAIRS, an explicit list/None overrides it (per-molecule pairing for
    pooled fits). Otherwise, for a single geminal (one strongly occupied orbital)
    every orbital shares that one subspace; with >1 geminal the pairing is not a
    function of occupations, so the pairs are required rather than guessed or
    read off the target.
    Returns (same_pair, sgn) as (norb, norb) float matrices.
    """
    norb = occ_mean.shape[0]
    s = np.where(occ_mean >= 1.0, 1.0, -1.0)
    sgn = np.outer(s, s)
    np.fill_diagonal(sgn, 1.0)

    same_pair = np.zeros((norb, norb))
    np.fill_diagonal(same_pair, 1.0)
    pairs_cfg = getattr(cfg, "PNOF_PAIRS", None) if pairs == "config" else pairs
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
                "Set the ansatz subspaces, e.g. [[0,1],[2,3]] (cfg.PNOF_PAIRS, or "
                "the molecule's cfg.POOL_MOLECULES entry when pooling)."
            )
    return same_pair, sgn


def _active_orbitals(same_pair):
    """Orbitals that belong to a geminal (have an off-diagonal same-pair partner).

    Unpaired orbitals -- e.g. the empty virtual NOs of a larger basis, frozen at
    ~0 occupation and absent from cfg.PNOF_PAIRS -- carry no pairing structure and
    only contribute ~0 rows that would swamp the pooled fit, so they are excluded.
    Returns a sorted list of active indices, or None (= keep all) when same_pair
    is None.
    """
    if same_pair is None:
        return None
    norb = same_pair.shape[0]
    off = ~np.eye(norb, dtype=bool)
    return [p for p in range(norb) if np.any((same_pair[p] > 0.5) & off[p])]


def _pairhop_pairing(n_data, rdm2_no_data, floor=1e-3):
    """Derive the geminal subspaces (PNOF_PAIRS) from the FCI pair-hop coupling
    c_ij = <|Gamma[i,j,i,j]| / sqrt(ni nj)>_R, which is ~1 within a geminal and ~0
    across. Strongly occupied orbitals are geminal heads; each weak orbital joins
    the head it couples to most strongly. Returns the subspace list, or None when
    no multi-orbital geminal is found (single-geminal fallback).
    """
    n = n_data / 2.0
    occ_mean = n_data.mean(0)
    G = 0.5 * rdm2_no_data
    norb = n.shape[1]
    C = np.zeros((norb, norb))
    for i in range(norb):
        for j in range(norb):
            if i == j:
                continue
            d = np.sqrt(n[:, i] * n[:, j])
            m = d > floor
            if m.any():
                C[i, j] = np.mean(np.abs(G[m, i, j, i, j]) / d[m])
    heads = [p for p in range(norb) if occ_mean[p] > 1.0]
    groups = {h: [h] for h in heads}
    for q in range(norb):
        if q in heads or occ_mean[q] < floor:
            continue
        h = max(heads, key=lambda hh: C[hh, q])
        if C[h, q] > 0.5:
            groups[h].append(q)
    pairs = [sorted(g) for g in groups.values() if len(g) > 1]
    return pairs or None


def _geminal_pairing(n_data, rdm2_no_data, floor=1e-3):
    """Derive geminal subspaces (PNOF_PAIRS) from the natural geminals, with NO
    sqrt(n) assumption. Build the singlet pair matrix M[i,j] = <Gamma[i,j,i,j]>_R
    (pair occupation on the diagonal, pair-hop off-diagonal); for disjoint
    geminals M = sum_g c_g c_g^T, so its leading N/2 eigenvectors ARE the geminals.
    Each occupied orbital joins the geminal where it carries the most weight. This
    is well-defined even when the geminals are degenerate (symmetric systems),
    unlike the pair-hop threshold. Returns the subspace list, or None.
    """
    occ_mean = (n_data / 2.0).mean(0)
    norb = n_data.shape[1]
    M = np.einsum("gijij->ij", 0.5 * rdm2_no_data) / n_data.shape[0]
    M = 0.5 * (M + M.T)
    npair = int(round(occ_mean.sum()))
    w, V = np.linalg.eigh(M)
    gems = np.argsort(-w)[:npair]
    groups = {}
    for i in range(norb):
        if occ_mean[i] < floor:
            continue
        g = int(np.argmax([V[i, k] ** 2 for k in gems]))
        groups.setdefault(g, []).append(i)
    pairs = [sorted(v) for v in groups.values() if len(v) > 1]
    return pairs or None


def _entanglement_pairing(molecule=None, threshold=1e-2):
    """Derive geminal subspaces from orbital mutual information
    I_ij = s(1)_i + s(1)_j - s(2)_ij (saved per geometry as _mutual_info.npy by the
    template). Strongly occupied orbitals are geminal heads; each weaker orbital
    joins the head it is most entangled with (mean_R I_ij) above `threshold`.
    Unlike the pair-hop coupling, I_ij captures every correlation channel and ranks
    them. Returns the subspace list, or None.
    """
    if molecule is None:
        mol_name = get_molecule_name(TEMPLATE)
    else:
        mol_name = get_molecule_name_from_geometry(generate_atom_geometry(1.0, molecule))
    files = []
    for root, _, fs in os.walk(f"{mol_name}_calculations"):
        for fn in fs:
            if fn.endswith("_mutual_info.npy"):
                files.append(os.path.join(root, fn))
    if not files:
        raise FileNotFoundError(
            f"No *_mutual_info.npy under {mol_name}_calculations; regenerate the "
            "data with the current template to get orbital mutual information.")
    I = np.mean([np.load(f) for f in natsorted(files)], axis=0)
    n_data, _, norb = load_regression_data(molecule=molecule)
    occ_mean = n_data.mean(0)
    heads = [p for p in range(norb) if occ_mean[p] > 1.0]
    groups = {h: [h] for h in heads}
    for q in range(norb):
        if q in heads or occ_mean[q] < 1e-3:
            continue
        h = max(heads, key=lambda hh: I[hh, q])
        if I[h, q] > threshold:
            groups[h].append(q)
    pairs = [sorted(g) for g in groups.values() if len(g) > 1]
    return pairs or None


def _pair_integrals(molecule=None):
    """Per-geometry NO-basis pair integrals mirroring the J/K/L blocks:
    vJ[g,p,q]=(pp|qq), vK[g,p,q]=(pq|qp), vL[g,p,q]=(pq|pq). Natsorted to match
    load_regression_data. Returns (vJ, vK, vL), each (n_geo, norb, norb).
    """
    from synof.calculations import _build_integrals_no
    if molecule is None:
        mol_name = get_molecule_name(TEMPLATE)
    else:
        mol_name = get_molecule_name_from_geometry(generate_atom_geometry(1.0, molecule))
    basis = getattr(cfg, "BASIS", "6-31g")
    cno_files = []
    for root, _, files in os.walk(f"{mol_name}_calculations"):
        for fn in files:
            if fn.endswith("_C_no.npy"):
                cno_files.append(os.path.join(root, fn))
    cno_files = natsorted(cno_files)
    vJ, vK, vL = [], [], []
    for f in cno_files:
        eri = _build_integrals_no(_R_of_path(f), np.load(f), mol_name, basis)[2]
        vJ.append(np.einsum("ppqq->pq", eri))
        vK.append(np.einsum("pqqp->pq", eri))
        vL.append(np.einsum("pqpq->pq", eri))
    return np.array(vJ), np.array(vK), np.array(vL)


def _block_dataset(n_data, rdm2_no_data, same_pair, sgn, pattern, subset="all",
                   integrals=None, use_abs=False):
    """Pool every (geometry, ordered pair p!=q) row for one 2-RDM block, fitting
    the cumulant Delta = Gamma - Gamma_HF (per-spin n in [0,1], halved 2-RDM).
    pattern: "pqpq" transfer/L, "ppqq" direct/J, "pqqp" exchange/K. subset:
    "intra" same-geminal (PNOF5), "inter" cross (beyond-PNOF5, uses h=1-n),
    "all" both. Features n_p,n_q,h_p,h_q (+ same_pair for "all", + sgn for pqpq,
    + NO-basis pair integrals vJ,vK,vL when integrals is given).
    use_abs=True fits |Delta| (form only) and drops the sgn feature; the sign
    (-J, +K, sgn*L) is reapplied analytically at reconstruction.
    Only geminal-member orbitals are pooled. Returns (X, y, names) or (None,)*3.
    """
    n = n_data / 2.0
    sep = 0.5 * hf_rdm2(n_data)
    D = 0.5 * rdm2_no_data
    n_samples, norb = n.shape
    if same_pair is None:
        active = [p for p in range(norb) if n[:, p].mean() > 1e-2]
    else:
        active = _active_orbitals(same_pair)
    Xs, ys = [], []
    for p in range(norb):
        if active is not None and p not in active:
            continue
        for q in range(norb):
            if q == p or (active is not None and q not in active):
                continue
            if subset == "intra" and same_pair[p, q] <= 0.5:
                continue
            if subset == "inter" and same_pair[p, q] > 0.5:
                continue
            if pattern == "pqpq":
                y = D[:, p, q, p, q] - sep[:, p, q, p, q]
            elif pattern == "ppqq":
                y = D[:, p, p, q, q] - sep[:, p, p, q, q]
            elif pattern == "pqqp":
                y = D[:, p, q, q, p] - sep[:, p, q, q, p]
            else:
                raise ValueError(f"unknown block pattern '{pattern}'")
            if use_abs:
                y = np.abs(y)
            #cols = [n[:, p], n[:, q]]
            #names = ["n_p", "n_q"] 
            cols = [n[:, p], n[:, q], 1.0 - n[:, p], 1.0 - n[:, q]]
            names = ["n_p", "n_q", "h_p", "h_q"]
            if subset == "all" and same_pair is not None:
                cols.append(np.full(n_samples, same_pair[p, q]))
                names.append("same_pair")
            if pattern == "pqpq" and sgn is not None and not use_abs:
                cols.append(np.full(n_samples, sgn[p, q]))
                names.append("sgn")

            if integrals is not None:
                vJ, vK, vL = integrals
                cols += [vJ[:, p, q], vK[:, p, q], vL[:, p, q]]
                names += ["vJ", "vK", "vL"]
            Xs.append(np.column_stack(cols))
            ys.append(y)
    if not Xs:
        return None, None, None
    return np.vstack(Xs), np.concatenate(ys), names


def _pooled_block_dataset(contexts, pattern, subset="all", use_abs=False):
    """Concatenate one block/subset dataset across molecules; contexts is a list
    of (mol, n_data, rdm2_no_data, same_pair, sgn, integrals). Rows stack into one
    fit, so the law is a functional. Returns (X, y, names, counts) or (None,)*3, [].
    """
    Xs, ys, counts, names = [], [], [], None
    for mol, n_data, rdm2_no_data, same_pair, sgn, integrals in contexts:
        X, y, nm = _block_dataset(n_data, rdm2_no_data, same_pair, sgn,
                                  pattern, subset=subset, integrals=integrals,
                                  use_abs=use_abs)
        if X is None:
            continue
        Xs.append(X)
        ys.append(y)
        names = nm
        counts.append(f"{mol}:{X.shape[0]}")
    if not Xs:
        return None, None, None, []
    return np.vstack(Xs), np.concatenate(ys), names, counts


def run_block_regression(pool=False, loose=False, use_integrals=False,
                         pairing="pairhop", use_abs=False):
    """Fit one pooled law per 2-RDM block cumulant Delta = Gamma - Gamma_HF, split
    into intra (same-geminal -> PNOF5) and inter (cross -> beyond-PNOF5). Pairing
    from cfg.PNOF_PAIRS, never the 2-RDM. pool=True concatenates cfg.POOL_MOLECULES
    into one functional fit. loose=True drops the pairing entirely -- no same flag,
    no intra/inter split -- and pools every occupied-orbital pair per block (only
    occupation features n,h and sgn), to see what SR recovers with no geminal
    information. use_integrals=True adds the NO-basis pair integrals (pp|qq),
    (pq|qp),(pq|pq) as features vJ,vK,vL so SR can gate on them (self-emergent
    pairing / dynamic correlation). pairing="geminal" derives the pairing by
    diagonalizing the natural-geminal pair matrix (no sqrt-form assumption)
    instead of the pair-hop threshold. use_abs=True fits |Delta| (form only,
    no sgn); the sign is reapplied analytically when reconstructing. Log name
    reflects the mode (_loose/_gem/_int/_abs).
    """
    if pool:
        pool_cfg = getattr(cfg, "POOL_MOLECULES", None)
        if not pool_cfg:
            raise ValueError("pool=True needs cfg.POOL_MOLECULES {molecule: PNOF_PAIRS}.")
    else:
        pool_cfg = {cfg.MOLECULE: getattr(cfg, "PNOF_PAIRS", None)}

    contexts = []
    for mol, pairs in pool_cfg.items():
        n_data, rdm2_no_data, norb = load_regression_data(molecule=mol)
        #import glob; print("n_data_diag", np.array([np.load(f) for f in natsorted(glob.glob(f"{get_molecule_name_from_geometry(generate_atom_geometry(1.0, mol))}_calculations/*/*_occ_spin_summed_diag.npy"))]))
        #print("n_data",n_data)
        #print("norb",norb) 
        #assert 0 
        if loose:
            s = np.where(n_data.mean(0) >= 1.0, 1.0, -1.0)
            sgn = np.outer(s, s)
            np.fill_diagonal(sgn, 1.0)
            same_pair = None
            print(f"[{mol}] LOOSE: no pairing; all occupied-orbital pairs pooled per block")
        else:
            if pairs is None:
                if pairing == "geminal":
                    pairs = _geminal_pairing(n_data, rdm2_no_data)
                elif pairing == "entanglement":
                    pairs = _entanglement_pairing(mol)
                else:
                    pairs = _pairhop_pairing(n_data, rdm2_no_data)
                print(f"[{mol}] auto-derived PNOF_PAIRS ({pairing}): {pairs}")
            same_pair, sgn = _orbital_pairing(n_data.mean(0), pairs)
            active = _active_orbitals(same_pair)
            print(f"[{mol}] active orbitals (in a geminal): {active}")
            for p in active:
                partners = [f"{q}(sgn{int(sgn[p, q]):+d})"
                            for q in range(norb) if q != p and same_pair[p, q] > 0.5]
                print(f"  orbital {p}: {', '.join(partners) if partners else '(none)'}")
        integrals = _pair_integrals(mol) if use_integrals else None
        contexts.append((mol, n_data, rdm2_no_data, same_pair, sgn, integrals))

    if loose:
        subsets = ["all"]
    else:
        has_intra = has_inter = False
        for _, _, _, same_pair, _, _ in contexts:
            off = ~np.eye(same_pair.shape[0], dtype=bool)
            has_intra |= bool(np.any((same_pair > 0.5) & off))
            has_inter |= bool(np.any((same_pair <= 0.5) & off))
        subsets = [s for s, ok in (("intra", has_intra), ("inter", has_inter)) if ok]

    blocks = [("pqpq", "transfer/L"), ("ppqq", "direct/J"), ("pqqp", "exchange/K")]
    jobs = [(pat if sub == "all" else f"{pat}|{sub}", pat, sub, note)
            for pat, note in blocks for sub in subsets]

    outdir = "pooled_calculations" if pool \
        else f"{get_molecule_name(TEMPLATE)}_calculations"
    os.makedirs(outdir, exist_ok=True)
    log_name = ("block_equations"
                + ("_loose" if loose else "_gem" if pairing == "geminal"
                   else "_ent" if pairing == "entanglement" else "")
                + ("_int" if use_integrals else "")
                + ("_abs" if use_abs else "") + ".log")
    log_path = os.path.join(outdir, log_name)

    def _save(results):
        with open(log_path, "w") as f:
            for k, _, _, _ in jobs:
                if k in results:
                    raw, clean = results[k]
                    f.write(f"Delta[{k}] = {raw}\n")
                    f.write(f"Delta_clean[{k}] = {clean}\n")

    results, key, sink = {}, None, {}
    try:
        for key, pattern, subset, note in jobs:
            sink.clear()
            X, y, names, counts = _pooled_block_dataset(contexts, pattern,
                                                        subset=subset, use_abs=use_abs)
            if X is None:
                continue
            print(f"\n--- Delta[{key}] ({note}) rows={X.shape[0]} "
                  f"({', '.join(counts)}) feats={names} ---")
            model = _fit_symbolic_regression(X, y, variable_names=names, sink=sink)
            raw = best_equation_strings(model)[0]
            results[key] = (raw, _snap_equation(raw))
            print(f"  [{key}] raw:   {raw}")
            print(f"  [{key}] clean: {results[key][1]}")
            _save(results)
    except (KeyboardInterrupt, Exception) as err:
        partial = _recover_best_equation(sink.get("model"))
        if partial is not None and key is not None and key not in results:
            results[key] = (partial, _snap_equation(partial))
        _save(results)
        print(f"\nInterrupted ({type(err).__name__}); saved {len(results)} "
              f"block(s) to {log_path}")
        raise
    print(f"\nWrote {log_path}")
    return results

