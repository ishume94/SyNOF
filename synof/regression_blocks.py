"""Shared J/K/L cumulant laws and optional non-JKL regression."""

import json
import os
from concurrent.futures import as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from natsort import natsorted
from joblib import cpu_count
from joblib.externals import cloudpickle
from joblib.externals.loky import ProcessPoolExecutor

from synof import config as cfg
from synof.block_utils import (
    hf_rdm2, _equivalent_indices, _orbital_pairing,
    _ls_signs, _ls_sign_consistency, _block_equivalent_indices, block_constraint_diagnostics,
)
from synof.regression import (
    load_regression_data, rdm2_symmetry_groups, check_rdm2_symmetry,
    _fit_symbolic_regression, best_equation_strings,
)
from synof.template import TEMPLATE
from synof.utils import get_molecule_name
from synof.convergence import ConvergenceLoggerSpec, plot_block_convergence


def validate_block_config():
    if cfg.REGRESSION_MODE not in {"jkl", "jkl_nonjkl"}:
        raise ValueError("Block regression requires REGRESSION_MODE='jkl' or 'jkl_nonjkl'.")
    if cfg.NONJKL_REGRESSION_MODE not in {"shared", "element"}:
        raise ValueError("NONJKL_REGRESSION_MODE must be 'shared' or 'element'.")
    if cfg.BLOCK_JOINT_LOSS_TYPE not in {"Standard", "Trace_penalties"}:
        raise ValueError("BLOCK_JOINT_LOSS_TYPE must be 'Standard' or 'Trace_penalties'.")
    if cfg.BLOCK_JOINT_LOSS_TYPE == "Trace_penalties" and not cfg.JKL_JOINT_LOSS:
        raise ValueError("Trace_penalties requires JKL_JOINT_LOSS=True: it constrains the complete tensor.")
    if cfg.JKL_RECONSTRUCTION not in {"pnof", "hybrid"}:
        raise ValueError("JKL_RECONSTRUCTION must be 'pnof' or 'hybrid'.")
    if cfg.JKL_JOINT_INTER not in (True, False, "auto"):
        raise ValueError("JKL_JOINT_INTER must be True, False, or 'auto'.")
    for name in ("BLOCK_TRACE_ALPHA", "BLOCK_PSD_BETA"):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not 0 < cfg.JKL_BLOCK_SCALE_FLOOR <= 1:
        raise ValueError("JKL_BLOCK_SCALE_FLOOR must be in (0, 1].")
    if cfg.DENOISE or cfg.SELECT_K_FEATURES is not None:
        raise ValueError("Block fits require DENOISE=False and SELECT_K_FEATURES=None.")
    if getattr(cfg, "BLOCK_CONVERGENCE", False):
        interval = getattr(cfg, "BLOCK_CONVERGENCE_INTERVAL", 1)
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("BLOCK_CONVERGENCE_INTERVAL must be a positive integer.")


def _geometry_folders(n_data):
    base = f"{get_molecule_name(TEMPLATE)}_calculations"
    files = natsorted([os.path.join(root, name) for root, _, names in os.walk(base)
                      for name in names if name.endswith("_occ_spin_summed.npy")])
    saved = np.array([np.load(name) for name in files])
    if saved.shape != n_data.shape or not np.allclose(saved, n_data):
        raise ValueError("Block geometry order does not match the regression occupations.")
    return [os.path.dirname(name) for name in files]


def mutual_information_pairing(n_data, folders):
    """One fixed subspace per strongly occupied head, using PES-averaged MI."""
    mol_name = get_molecule_name(TEMPLATE)
    mi = np.mean([np.load(os.path.join(folder, mol_name + "_mutual_info.npy"))
                  for folder in folders], axis=0)
    heads = np.flatnonzero(n_data.mean(axis=0) > 1.0)
    if not len(heads):
        raise ValueError("Mutual-information pairing found no mean occupation > 1.")
    groups = {int(head): [int(head)] for head in heads}
    for q in range(n_data.shape[1]):
        if q not in groups:
            head = max(groups, key=lambda p: mi[p, q])
            groups[head].append(q)
    return [sorted(group) for group in groups.values()]


def _fit_inter(n_data, same_pair, folders):
    if cfg.JKL_ZERO_INTER:
        return False
    if cfg.JKL_JOINT_INTER != "auto":
        return bool(cfg.JKL_JOINT_INTER)
    from synof.calculations import _build_integrals_no
    mol_name = get_molecule_name(TEMPLATE)
    maximum = 0.0
    for i in sorted(set(np.linspace(0, len(folders) - 1, min(3, len(folders))).round().astype(int))):
        live = [(p, q) for p in range(n_data.shape[1]) for q in range(p + 1, n_data.shape[1])
                if same_pair[p, q] < 0.5 and min(n_data[i, p], n_data[i, q]) > cfg.JKL_INTER_LIVE_TOL]
        if not live:
            continue
        prefix = os.path.join(folders[i], mol_name)
        with open(prefix + "_geometry.json") as stream:
            R = json.load(stream)["R"]
        _, _, eri = _build_integrals_no(R, np.load(prefix + "_C_no.npy"), mol_name,
                                       cfg.BASIS, geometry_folder=folders[i])
        maximum = max(maximum, max(abs(eri[p, q, q, p]) for p, q in live))
    enabled = bool(maximum > cfg.JKL_INTER_K_TOL)
    print(f"Inter-block heuristic: max|K|={maximum:.3e}; fit_inter={enabled}")
    return enabled


def _index_pattern(indices):
    """Equality pattern, e.g. (0,0,2,3) -> aabc, independent of orbital names."""
    labels = {}
    return "".join(labels.setdefault(i, chr(97 + len(labels))) for i in indices)


def _is_jkl(indices):
    p, q, r, s = indices
    return (p == q and r == s) or (p == s and q == r) or (p == r and q == s)


def build_block_datasets(n_data, gamma, same_pair, signs, fit_inter, mode, nonjkl_mode):
    """Pool exact Delta=(Gamma-Gamma0)/2 by block; retain each tensor-slot map.

    Non-JKL targets equal Gamma/2. Shared non-JKL laws are grouped by their
    equality pattern under the same real 2-RDM symmetries as element regression.
    """
    ns, norb = n_data.shape
    hf = hf_rdm2(n_data)
    jobs = {}

    def add(key, indices, slots, orbitals, sign):
        slots = tuple(dict.fromkeys(slots))
        values = np.stack([0.5 * (gamma[(slice(None),) + slot] - hf[(slice(None),) + slot])
                           for slot in slots], axis=1)
        if np.max(np.abs(values - values[:, :1])) > cfg.RDM2_SYM_TOL:
            raise ValueError(f"2-RDM symmetry mismatch in block {key}, indices {indices}.")
        job = jobs.setdefault(key, {"arity": len(orbitals), "records": []})
        job["records"].append({
            "indices": tuple(indices), "slots": slots, "orbitals": tuple(orbitals),
            "X": n_data[:, orbitals] / 2.0,
            "y": values.mean(axis=1) * sign,
            "factor": 2.0 * np.asarray(sign),
        })

    for subset in ("intra", "inter"):
        if subset == "inter" and not fit_inter:
            continue
        for label, pattern in (("J", "ppqq"), ("K", "pqqp"), ("L", "pqpq")):
            for p in range(norb):
                for q in range(p + 1, norb):
                    if (same_pair[p, q] > 0.5) != (subset == "intra"):
                        continue
                    slots = _block_equivalent_indices(pattern, p, q)
                    sign = signs[:, p] * signs[:, q] if label == "L" else np.ones(ns)
                    add(f"{label}_{subset}", slots[0], slots, (p, q), sign)
    if mode == "jkl_nonjkl":
        unique, groups = rdm2_symmetry_groups(norb)
        for indices, slots in zip(unique, groups):
            if _is_jkl(indices):
                continue
            indices = min(_equivalent_indices(*indices), key=lambda v: (_index_pattern(v), v))
            suffix = _index_pattern(indices) if nonjkl_mode == "shared" else "_".join(map(str, indices))
            add("nonJKL_" + suffix, indices, slots, indices, np.ones(ns))
    offset = 0
    for number, (key, job) in enumerate(jobs.items()):
        job["tag"] = f"f{number}"
        job["names"] = ["n_p", "n_q", "n_r", "n_s"][:job["arity"]]
        for record in job["records"]:
            record["start"] = offset
            offset += ns
        job["X"] = np.vstack([r["X"] for r in job["records"]])
        job["y"] = np.concatenate([r["y"] for r in job["records"]])
    return jobs


def joint_block_dataset(jobs):
    """Indicator-selected template dataset; two inputs per JKL law, four otherwise."""
    arity = max(job["arity"] for job in jobs.values())
    names = ["n_p", "n_q", "n_r", "n_s"][:arity]
    names += [f"i{k}" for k in range(len(jobs))]
    parts, targets, scales, sizes = [], [], [], []
    for k, job in enumerate(jobs.values()):
        X = job["X"]
        if job["arity"] < arity:
            X = np.tile(X, (1, 2))[:, :arity]
        indicator = np.zeros((len(X), len(jobs)))
        indicator[:, k] = 1.0
        parts.append(np.column_stack((X, indicator)))
        targets.append(job["y"])
        scales.append(float(np.mean(np.abs(job["y"]))))
        sizes.append(len(X))
    weights = np.ones(sum(sizes))
    if cfg.JKL_BLOCK_SCALE_NORM and max(scales) > 0:
        floor = cfg.JKL_BLOCK_SCALE_FLOOR * max(scales)
        weights = np.concatenate([np.full(size, 1.0 / max(scale, floor))
                                  for size, scale in zip(sizes, scales)])
    combine = " + ".join(f"i{k} * {job['tag']}({', '.join(job['names'])})"
                         for k, job in enumerate(jobs.values()))
    return np.vstack(parts), np.concatenate(targets), weights, names, combine


def reconstruction_base(n_data, gamma, jobs, same_pair):
    """The same fixed entries are used in both the objective and final output."""
    hf = hf_rdm2(n_data)
    base = gamma.copy() if cfg.JKL_RECONSTRUCTION == "hybrid" else hf.copy()
    if cfg.JKL_RECONSTRUCTION == "pnof":
        for p in range(n_data.shape[1]):
            base[:, p, p, p, p] = n_data[:, p]
    if cfg.JKL_ZERO_INTER:
        for p in range(n_data.shape[1]):
            for q in range(p + 1, n_data.shape[1]):
                if same_pair[p, q] < 0.5:
                    for pattern in ("ppqq", "pqqp", "pqpq"):
                        for slot in _block_equivalent_indices(pattern, p, q):
                            base[(slice(None),) + slot] = hf[(slice(None),) + slot]
    for job in jobs.values():
        for record in job["records"]:
            for slot in record["slots"]:
                base[(slice(None),) + slot] = hf[(slice(None),) + slot]
    return base


def reconstruct_predictions(base, jobs, predictions):
    gamma = base.copy()
    ns = len(base)
    for job in jobs.values():
        for record in job["records"]:
            start = record["start"]
            delta = record["factor"] * predictions[start:start + ns]
            for slot in record["slots"]:
                gamma[(slice(None),) + slot] += delta
    return gamma


def make_trace_penalty_loss(base, jobs, n_data, output_dir):
    """Julia expression-level loss: unweighted MSE plus per-geometry penalties.

    Constants are read once into the closure. Every candidate restores baseline,
    L signs, tensor symmetries and diagonals before trace/eigenvalue evaluation.
    """
    ns, norb = n_data.shape
    size = norb*norb
    matrices = base.transpose(1, 3, 2, 4, 0).reshape(size, size, ns)
    destinations, rows, factors = [], [], []
    for job in jobs.values():
        for record in job["records"]:
            for p, q, r, s in record["slots"]:
                for g in range(ns):
                    destinations.append((p*norb+r) + size*(q*norb+s) + size*size*g + 1)
                    rows.append(record["start"] + g + 1)
                    factors.append(record["factor"][g])
    arrays = {"base": np.asarray(matrices, dtype=np.float64),
              "destinations": np.asarray(destinations, dtype=np.int64),
              "rows": np.asarray(rows, dtype=np.int64),
              "factors": np.asarray(factors, dtype=np.float64)}
    inputs = Path(output_dir).resolve()/"penalty_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    bindings = []
    for name, values in arrays.items():
        path = inputs/f"{name}.bin"
        path.write_bytes(values.tobytes(order="F"))
        kind = "Int64" if values.dtype == np.int64 else "Float64"
        dimensions = ", ".join(str(n) for n in values.shape)
        quoted = json.dumps(str(path)).replace("$", "\\$")
        bindings.append(f'{name} = open(io -> read!(io, Array{{{kind}}}(undef, {dimensions})), {quoted})')
    nelec = n_data.sum(axis=1)
    targets = repr((nelec*(nelec-1.0)).tolist())
    return f'''begin
    import LinearAlgebra
    let {', '.join(bindings)}, targets = {targets},
        eigmin = LinearAlgebra.eigmin, Symmetric = LinearAlgebra.Symmetric
        function block_loss(ex, dataset, options)
            prediction, complete = eval_tree_array(ex, dataset.X, options)
            (!complete || !all(isfinite, prediction)) && return Inf
            mse = sum(abs2, prediction .- dataset.y) / length(dataset.y)
            !isfinite(mse) && return Inf
            P = copy(base)
            for k in eachindex(destinations)
                P[destinations[k]] += factors[k] * prediction[rows[k]]
            end
            !all(isfinite, P) && return Inf
            trace_penalty = 0.0
            psd_penalty = 0.0
            for g in 1:{ns}
                A = @view P[:, :, g]
                trace_error = sum(A[i,i] for i in 1:{size}) - targets[g]
                trace_penalty += trace_error^2
                psd_penalty += max(0.0, -eigmin(Symmetric(A/2 + transpose(A)/2)))
            end
            return mse + {float(cfg.BLOCK_TRACE_ALPHA)} * trace_penalty/{ns} + {float(cfg.BLOCK_PSD_BETA)} * psd_penalty/{ns}
        end
    end
end'''


def _parse_joint_equation(text, jobs):
    parts = {}
    for item in str(text).split(";"):
        if "=" in item:
            name, expression = item.split("=", 1)
            parts[name.strip()] = expression.strip()
    equations = {}
    for key, job in jobs.items():
        expression = parts[job["tag"]]
        for i, name in reversed(list(enumerate(job["names"], 1))):
            expression = expression.replace(f"#{i}", name)
        equations[key] = expression
    return equations


def _write_pareto_front(model, path, label=None, mode="w", *, jobs=None):
    """Save all retained candidates with PySR's search loss and complexity.

    Pass ``jobs`` to name the laws in each joint template candidate; its loss
    and complexity belong to the complete template. Independent fits append
    separate sections using ``label`` and ``mode='a'``. Only the selected
    candidate is used for reconstruction and diagnostic plots.
    Returns the path, or None if the model has no equations.
    """
    if model is None:
        return None
    try:
        model.refresh()
    except Exception:
        # Keep the in-memory front if the saved PySR files are unavailable.
        pass
    eqs = getattr(model, "equations_", None)
    if isinstance(eqs, list):
        eqs = eqs[0] if eqs else None
    if eqs is None or len(eqs) == 0:
        return None
    with open(path, mode, encoding="utf-8") as stream:
        if mode == "w":
            stream.write("# Pareto front: all retained PySR candidates.\n")
            stream.write("# Loss and complexity are those of the search objective; "
                         "joint values refer to the complete template.\n")
            stream.write("# Selected equations: block_equations.log.\n")
        if label:
            stream.write(f"\n=== {label} ===\n")
        for _, row in eqs.iterrows():
            stream.write(f"\ncomplexity {int(row['complexity']):3d}   "
                         f"loss = {float(row['loss']):.6e}\n")
            text = str(row["equation"])
            if jobs is not None:
                for key, expression in _parse_joint_equation(text, jobs).items():
                    stream.write(f"    Delta[{key}] = {expression}\n")
            else:
                stream.write(f"    {text}\n")
    return path


def _snap_equation(text):
    expression = sp.sympify(text, locals=cfg.EXTRA_SYMPY_MAPPINGS)
    changes = {}
    for value in expression.atoms(sp.Float):
        x = float(value)
        if abs(x) <= 1e-2:
            changes[value] = sp.Integer(0)
        else:
            fraction = Fraction(x).limit_denominator(16)
            if abs(x-float(fraction)) <= 1e-2*max(1.0, abs(x)):
                changes[value] = sp.Rational(fraction.numerator, fraction.denominator)
    return str(expression.xreplace(changes))


def evaluate_block_equations(equations, jobs):
    predictions = []
    for key, job in jobs.items():
        names = job["names"]
        symbols = {name: sp.Symbol(name) for name in names}
        holes = {name.replace("n_", "h_"): 1-symbols[name] for name in names}
        expression = sp.sympify(equations[key], locals={**cfg.EXTRA_SYMPY_MAPPINGS, **symbols, **holes})
        # Match PySR's export backend: defaults include SciPy special functions
        # (e.g. vectorized erf), which NumPy alone can map to scalar math calls.
        func = sp.lambdify(list(symbols.values()), expression)
        values = np.asarray(func(*job["X"].T), dtype=float)
        values = np.broadcast_to(values, job["y"].shape)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite block expression: {key}")
        predictions.append(values)
    return np.concatenate(predictions) if predictions else np.empty(0)


def _equation_tensor(norb, jobs, equations, same_pair):
    result = np.empty((norb,)*4, dtype=object)
    for p,q,r,s in np.ndindex(result.shape):
        fixed_inter = (cfg.JKL_ZERO_INTER and _is_jkl((p,q,r,s))
                       and same_pair[p, q if p != q else r] < 0.5)
        if cfg.JKL_RECONSTRUCTION == "hybrid" and not fixed_inter:
            result[p,q,r,s] = f"FCI[{p},{q},{r},{s}]"
        elif p == q == r == s:
            result[p,q,r,s] = f"n{p}"
        elif p == q and r == s:
            result[p,q,r,s] = f"n{p}*n{r}"
        elif p == s and q == r:
            result[p,q,r,s] = f"-n{p}*n{q}/2"
        else:
            result[p,q,r,s] = "0"
    for key, job in jobs.items():
        for record in job["records"]:
            substitutions = {}
            for name, p in zip(job["names"], record["orbitals"]):
                substitutions[sp.Symbol(name)] = sp.Symbol(f"n{p}")/2
                substitutions[sp.Symbol(name.replace("n_", "h_"))] = 1-sp.Symbol(f"n{p}")/2
            expression = sp.sympify(equations[key], locals=cfg.EXTRA_SYMPY_MAPPINGS).subs(substitutions, simultaneous=True)
            if key.startswith("L_"):
                p,q = record["orbitals"]
                expression *= sp.Symbol(f"sgn_{p}_{q}")
            for p,q,r,s in record["slots"]:
                baseline = (sp.Symbol(f"n{p}")*sp.Symbol(f"n{r}") if p == q and r == s
                            else -sp.Symbol(f"n{p}")*sp.Symbol(f"n{q}")/2 if p == s and q == r
                            else 0)
                result[p,q,r,s] = str(baseline + 2*expression)
    return result


def _fit_independent_block(key, X, y, names, options, settings):
    """Fit one law in an isolated process and return a serialized model."""
    # Preserve the caller's settings, including custom operator mappings.
    for name, value in settings.items():
        setattr(cfg, name, value)
    X = np.column_stack((X, 1-X))
    names = names + [name.replace("n_", "h_") for name in names]
    if getattr(cfg, "BLOCK_CONVERGENCE", False):
        history = Path(options["output_directory"]).parent/"convergence"/f"{key}.csv"
        options = dict(options, worker_imports=["SyNOFConvergence"], logger_spec=ConvergenceLoggerSpec(
            str(history), getattr(cfg, "BLOCK_CONVERGENCE_INTERVAL", 1)))
    model = _fit_symbolic_regression(X, y, feature_names=names,
                                    occupation_preference=False, run_id=key, **options)
    predictions = np.asarray(model.predict(X)).reshape(-1)
    equation = best_equation_strings(model)[0]
    model.show_pickle_warnings_ = False
    # Deserialize on the parent's main thread: importing PySR initializes Julia.
    return cloudpickle.dumps((model, predictions, equation))


def _load_independent_block(run_directory, job):
    """Recover a saved independent fit, including CSV-only PySR outputs."""
    from pysr import PySRRegressor

    names = job["names"] + [name.replace("n_", "h_") for name in job["names"]]
    options = {"extra_sympy_mappings": cfg.EXTRA_SYMPY_MAPPINGS}
    if not (run_directory / "checkpoint.pkl").is_file():
        options.update(binary_operators=cfg.BINARY_OPERATORS,
                       unary_operators=cfg.CUSTOM_OPERATORS,
                       model_selection=cfg.MODEL_SELECTION,
                       n_features_in=len(names), feature_names_in=names)
    model = PySRRegressor.from_file(run_directory=str(run_directory), **options)
    # Refresh the final hall of fame, including after moving a saved run.
    model.refresh(run_directory=str(run_directory))
    if list(model.feature_names_in_) != names:
        raise ValueError(f"Saved block features do not match the current dataset: {run_directory}")
    X = np.column_stack((job["X"], 1-job["X"]))
    return model, np.asarray(model.predict(X)).reshape(-1), best_equation_strings(model)[0]


def run_block_regression(output_dir=None, *, load_saved=False):
    """Return block fit metadata, Gamma and equations; save block_pareto.log.

    ``load_saved=True`` skips search and recovers independent fits from
    ``output_dir/pysr_runs``. Use the original run's config and input data.
    """
    validate_block_config()
    if load_saved and cfg.JKL_JOINT_LOSS:
        raise ValueError("load_saved currently requires independent block fits (JKL_JOINT_LOSS=False).")
    n_data, gamma, norb = load_regression_data(include_integrals=False)
    n_data = np.clip(n_data, 0.0, 2.0)
    if not check_rdm2_symmetry(gamma)[0]:
        raise ValueError("Block regression requires the real spin-summed 2-RDM symmetries.")
    folders = _geometry_folders(n_data)
    pairs = mutual_information_pairing(n_data, folders)
    same_pair, _ = _orbital_pairing(n_data.mean(axis=0), pairs)
    signs = _ls_signs(n_data, gamma, same_pair)
    bad, checked = _ls_sign_consistency(n_data, gamma, same_pair, signs)
    print(f"Orbital subspaces: {pairs}; L sign mismatches: {bad}/{checked}")
    if bad:
        print("WARNING: reference L signs do not factorize within all subspaces.")
    fit_inter = _fit_inter(n_data, same_pair, folders)
    jobs = build_block_datasets(n_data, gamma, same_pair, signs, fit_inter,
                                cfg.REGRESSION_MODE, cfg.NONJKL_REGRESSION_MODE)
    base = reconstruction_base(n_data, gamma, jobs, same_pair)
    tag = cfg.REGRESSION_MODE
    if cfg.REGRESSION_MODE == "jkl_nonjkl":
        tag += "_" + cfg.NONJKL_REGRESSION_MODE
    tag += "_joint_" + cfg.BLOCK_JOINT_LOSS_TYPE if cfg.JKL_JOINT_LOSS else "_perblock"
    tag += "_inter" if fit_inter else "_zerointer" if cfg.JKL_ZERO_INTER else "_intra"
    tag += "_" + cfg.JKL_RECONSTRUCTION
    outdir = Path(output_dir or Path(f"{get_molecule_name(TEMPLATE)}_calculations")/
                  "block_discovery"/cfg.JKL_BLOCK_OUTPUT_SUBDIR/tag)
    outdir.mkdir(parents=True, exist_ok=True)
    front_path = outdir/"block_pareto.log"
    options = dict(batching=cfg.BATCHING, batch_size=cfg.BATCH_SIZE,
                   parallelism="serial" if cfg.RANDOM_STATE is not None else "multiprocessing",
                   deterministic=cfg.RANDOM_STATE is not None,
                   procs=None if cfg.RANDOM_STATE is not None else cfg.PROCS,
                   complexity_of_variables=cfg.COMPLEXITY_OF_VARIABLES,
                   should_optimize_constants=cfg.SHOULD_OPTIMIZE_CONSTANTS,
                   output_directory=str(outdir/"pysr_runs"))
    if "sqrt" in cfg.CUSTOM_OPERATORS:
        options["nested_constraints"] = {"sqrt": {"sqrt": 0}}
    equations, models = {}, {}
    if load_saved:
        separate_predictions = []
        front_mode = "w"
        for key, job in jobs.items():
            model, prediction, equation = _load_independent_block(outdir/"pysr_runs"/key, job)
            if _write_pareto_front(model, front_path, label=key, mode=front_mode):
                front_mode = "a"
            models[key] = model
            separate_predictions.append(prediction)
            equations[key] = equation
            print(f"Loaded independent block fit: {key}")
        numeric_predictions = np.concatenate(separate_predictions) if jobs else np.empty(0)
    elif jobs and cfg.JKL_JOINT_LOSS:
        from pysr import TemplateExpressionSpec
        if getattr(cfg, "BLOCK_CONVERGENCE", False):
            options["worker_imports"] = ["SyNOFConvergence"]
            options["logger_spec"] = ConvergenceLoggerSpec(
                str(outdir/"convergence"/"joint.csv"),
                getattr(cfg, "BLOCK_CONVERGENCE_INTERVAL", 1))
        X,y,weights,names,combine = joint_block_dataset(jobs)
        spec = TemplateExpressionSpec(expressions=[j["tag"] for j in jobs.values()],
                                      variable_names=names, combine=combine)
        options["expression_spec"] = spec
        if cfg.BLOCK_JOINT_LOSS_TYPE == "Trace_penalties":
            options.update(elementwise_loss=None, batching=False,
                           loss_function_expression=make_trace_penalty_loss(base, jobs, n_data, outdir))
            weights = None
            print("Trace_penalties: plain MSE and complete-geometry trace/PSD penalties; batching disabled.")
        # Each extra element law needs its own expression tree in a joint template.
        if cfg.REGRESSION_MODE == "jkl_nonjkl" and cfg.NONJKL_REGRESSION_MODE == "element":
            options["maxsize"] = cfg.MAXSIZE * len(jobs)
            print(f"Joint element laws: total complexity budget {options['maxsize']} ({cfg.MAXSIZE} times {len(jobs)} laws).")
        model = _fit_symbolic_regression(X, y, feature_names=names, weights=weights,
                                        occupation_preference=False, run_id="joint", **options)
        _write_pareto_front(model, front_path, label="joint", jobs=jobs)
        models["joint"] = model
        equations = _parse_joint_equation(best_equation_strings(model)[0], jobs)
        numeric_predictions = np.asarray(model.predict(X)).reshape(-1)
    else:
        separate_predictions = []
        if jobs:
            if int(cfg.PROCS) <= 0:
                raise ValueError("PROCS must be > 0.")
            budget = min(int(cfg.PROCS), cpu_count())
            workers = min(len(jobs), budget)
            per_fit, extra = divmod(budget, workers)
            worker_counts = [per_fit + (i < extra) if cfg.RANDOM_STATE is None else 1
                             for i in range(len(jobs))]
            allocation = (str(worker_counts[0]) if len(set(worker_counts)) == 1
                          else f"{min(worker_counts)}–{max(worker_counts)}")
            print(f"Fitting {len(jobs)} independent block laws on {workers} concurrent "
                  f"processes; {allocation} PySR workers per fit (CPU budget: {budget}).")
            settings = {name: value for name, value in vars(cfg).items() if name.isupper()}
            # Set limits before workers import NumPy or initialize Julia.
            worker_env = dict.fromkeys((
                "PYTHON_JULIACALL_THREADS", "JULIA_NUM_THREADS", "JULIA_NUM_GC_THREADS",
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
            ), "1")
            pool = ProcessPoolExecutor(max_workers=workers, env=worker_env)
            fitted = {}
            try:
                futures = {}
                for (key, job), count in zip(jobs.items(), worker_counts):
                    fit_options = dict(options,
                                       parallelism="multiprocessing" if count > 1 else "serial",
                                       procs=count if count > 1 else None)
                    future = pool.submit(_fit_independent_block, key, job["X"], job["y"],
                                         job["names"], fit_options, settings)
                    futures[future] = key
                for future in as_completed(futures):
                    key = futures[future]
                    fitted[key] = future.result()
                    print(f"Finished independent block fit: {key}")
            finally:
                pool.shutdown(wait=True, kill_workers=len(fitted) != len(jobs))
            # Completion order must not change the tensor-slot mapping.
            front_mode = "w"
            for key in jobs:
                model, prediction, equation = cloudpickle.loads(fitted[key])
                model.set_params(extra_sympy_mappings=cfg.EXTRA_SYMPY_MAPPINGS)
                if _write_pareto_front(model, front_path, label=key, mode=front_mode):
                    front_mode = "a"
                models[key] = model
                separate_predictions.append(prediction)
                equations[key] = equation
        numeric_predictions = np.concatenate(separate_predictions) if jobs else np.empty(0)
    raw_predictions = evaluate_block_equations(equations, jobs)
    if not np.allclose(raw_predictions, numeric_predictions, rtol=1e-7, atol=1e-9):
        raise ValueError("Exported block expressions disagree with PySR predictions.")
    clean = {key: _snap_equation(eq) for key,eq in equations.items()}
    try:
        clean_predictions = evaluate_block_equations(clean, jobs)
    except (ValueError, TypeError, ZeroDivisionError):
        clean = equations.copy()
        clean_predictions = raw_predictions.copy()
    raw_gamma = reconstruct_predictions(base, jobs, raw_predictions)
    clean_gamma = reconstruct_predictions(base, jobs, clean_predictions)
    target = np.concatenate([j["y"] for j in jobs.values()]) if jobs else np.empty(0)
    results = {"mode": cfg.REGRESSION_MODE, "nonjkl_mode": cfg.NONJKL_REGRESSION_MODE,
               "joint": cfg.JKL_JOINT_LOSS, "loss_type": cfg.BLOCK_JOINT_LOSS_TYPE,
               "alpha": cfg.BLOCK_TRACE_ALPHA, "beta": cfg.BLOCK_PSD_BETA,
               "fit_inter": fit_inter, "reconstruction": cfg.JKL_RECONSTRUCTION,
               "occupation_convention": "n_p = spin-summed occupation / 2",
               "target": "Delta = (Gamma - Gamma0) / 2; L signs folded out",
               "subspaces": pairs, "sign_mismatches": int(bad),
               "output_dir": str(outdir), "equations": equations, "clean_equations": clean,
               "fits": {}}
    np.save(outdir/"ls_signs.npy", signs)
    for variant,pred,tensor in (("raw",raw_predictions,raw_gamma),("clean",clean_predictions,clean_gamma)):
        np.save(outdir/f"Gamma_{variant}.npy", tensor)
        diagnostics = block_constraint_diagnostics(tensor,n_data)
        diagnostics = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in diagnostics.items()}
        diagnostics["mse"] = float(np.mean((pred-target)**2)) if len(target) else 0.0
        diagnostics["mae"] = float(np.mean(np.abs(pred-target))) if len(target) else 0.0
        diagnostics["penalized_loss"] = (diagnostics["mse"] + cfg.BLOCK_TRACE_ALPHA*diagnostics["trace_penalty"]
                                         + cfg.BLOCK_PSD_BETA*diagnostics["psd_penalty"])
        results[variant] = diagnostics
    for key, job in jobs.items():
        start = job["records"][0]["start"]
        stop = start + len(job["y"])
        results["fits"][key] = {"rows": len(job["y"]), "features": job["names"],
            "raw_l1_loss": float(np.mean(np.abs(raw_predictions[start:stop]-job["y"]))),
            "clean_l1_loss": float(np.mean(np.abs(clean_predictions[start:stop]-job["y"])))}
    with (outdir/"block_results.json").open('w') as stream:
        json.dump(results,stream,indent=2)
    with (outdir/"block_equations.log").open('w') as stream:
        for key in equations:
            stream.write(f"Delta[{key}] = {equations[key]}\nDelta_clean[{key}] = {clean[key]}\n")
    print(f"Saved block regression to {outdir}")
    if models and getattr(cfg, "BLOCK_CONVERGENCE", False):
        plot_block_convergence(outdir, fits=models)
    results["models"] = models
    return results, raw_gamma, _equation_tensor(norb, jobs, equations, same_pair)
