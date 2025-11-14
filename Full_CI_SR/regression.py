import os 
import numpy as np 

from utils import get_molecule_name
from template import TEMPLATE
from natsort import natsorted
from pysr import PySRRegressor

def unflatten_to_2rdm(vec, norb):
    return vec.reshape(norb, norb, norb, norb)

def predict_2rdm_tensor(model, X, norb):
    """
    Numeric predictions from a fitted PySRRegressor, reshaped to 2-RDM tensors.
    X: (n_samples, n_features) e.g., occupations
    Returns: (n_samples, norb, norb, norb, norb)
    """
    y_pred = model.predict(X)   # (n_samples, norb**4)
    return y_pred.reshape(len(X), norb, norb, norb, norb)

def predict_2rdm_tensor(model, X, norb):
    """
    Numeric predictions from a fitted PySRRegressor, reshaped to 2-RDM tensors.
    X: (n_samples, n_features) e.g., occupations
    Returns: (n_samples, norb, norb, norb, norb)
    """
    y_pred = model.predict(X)   # (n_samples, norb**4)
    return y_pred.reshape(len(X), norb, norb, norb, norb)

def best_equations_tensor(model, norb):
    """
    Symbolic 'best' equations from PySR for each output, reshaped to a 4-D tensor.
    Returns: (norb, norb, norb, norb) array of strings (SymPy format).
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

    # Reshape to (norb, norb, norb, norb)
    if len(eq_strings) != norb**4:
        raise ValueError(
            f"PySR produced {len(eq_strings)} outputs, but norb**4 = {norb**4}. "
            "Ensure you trained with y reshaped to (n_samples, norb**4)."
        )
    return np.array(eq_strings, dtype=object).reshape(norb, norb, norb, norb)



def run_regression():
    print("\n" + "=" * 60)
    print("Starting symbolic regression...")
    print("=" * 60)
    
    mol_name = get_molecule_name(TEMPLATE)
    calc_base_dir =f"{mol_name}_calculations"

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

    n_data = np.array([np.load(fname) for fname in file_n_list])
    rdm2_no_data = np.array([np.load(fname) for fname in file_rdm2_no_list])

    n_samples, norb, _, _, _ = rdm2_no_data.shape
    assert n_data.shape[0] == n_samples, "X and y sample counts differ"
    assert n_data.shape[1] == norb, "Occupations length must match norb"

    print(f"Data shape: {n_samples} samples, {norb} orbitals")

    y_reshaped = rdm2_no_data.reshape(n_samples, norb**4)
    # keep an index map just in case
    idx_map = list(np.ndindex(norb, norb, norb, norb))  # linear -> (p,q,r,s)

    def multi_output_symbolic_regression(X, Y):
        print("Fitting PySR model...")
        custom_operators = [
            "sqrt",
        ]
        standard_operators = [
            "square",
            "cube",
        ]
        warmup_time_in_minutes = 10
        model = PySRRegressor(
            model_selection="best",
            elementwise_loss="L1DistLoss()",
            progress=False,
            update=False,
            precision=64,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=custom_operators,
            maxsize=30,
            maxdepth=20,
            populations = 200,
            population_size = 30,
            niterations=10000,
            timeout_in_seconds=60 * (720 - warmup_time_in_minutes), #Timeout after 12 hours minus warmup
            early_stop_condition="f(loss, complexity) = (loss < 10e-8)" ,
            # Warmup until 2% finished:
            warmup_maxsize_by=0.2 * 0.001,
            #procs=64, #Number of CPU cores to use by Julia
        )
        model.fit(X, Y)  # X: (n_samples, norb), Y: (n_samples, norb**4)
        print("PySR fitting complete!")
        return model

    model = multi_output_symbolic_regression(n_data, y_reshaped)
    # 1) Numeric predictions on training (or new) X: Very important to calculate errors with the final results!!
    Yhat_tensor = predict_2rdm_tensor(model, n_data, norb)   # shape: (n_samples, norb, norb, norb, norb)
    #Symbolic best-fit formulas for each (p,q,r,s):
    eq_tensor = best_equations_tensor(model, norb)           # shape: (norb, norb, norb, norb)

    return model, Yhat_tensor, eq_tensor