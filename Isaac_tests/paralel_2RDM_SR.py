import pynof
import numpy as np
import os
import subprocess
import signal
from natsort import natsorted
import pandas as pd
from pysr import PySRRegressor

# ========== FIRST CODE (PyNOF Generation) ==========
TEMPLATE = '''
import pynof
import numpy as np
import os

mol = pynof.molecule("""
 0 1
 H       0.000000    0.000000    0.000000
 H       0.000000    0.000000    {R}
""")

p = pynof.param(mol,"6-31g")
p.ipnof = 5
p.RI = True
p.title = "{NAME}".split('_')[0]

main_folder = p.title+"_calculations"
molecule_name = "{NAME}" 
molecule_folder = os.path.join(main_folder, molecule_name)

if not os.path.exists(molecule_folder):
    os.makedirs(molecule_folder)

original_dir = os.getcwd()
os.chdir(molecule_folder)

try:
    E,C,n,fmiug0 = pynof.compute_energy(mol,p,printmode=True)
    Daa, Dab = pynof.compute_2RDM(p,n)

    np.save(p.title+"_Daa.npy", np.array(Daa))
    np.save(p.title+"_Dab.npy", np.array(Dab))
    np.save(p.title+"_n.npy", np.array(n))

finally:
    os.chdir(original_dir)
'''

def timeout_handler(signum, frame):
    raise TimeoutError

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(60)

try:
    points = input("How many points?: ")
    signal.alarm(0)
except TimeoutError:
    points = "100"  

try:
    points = int(points)
except ValueError:
    print("You must enter a valid integer.")
    exit(1)

R_values = np.linspace(0.1, 5, points)

def files_creator(py_file, R_value, filename):
    nr = 0
    if not os.path.exists(py_file):
        with open(py_file, "w") as f:
            f.write(TEMPLATE.format(R=R_value, NAME=filename))
            nr += 1
    return nr

def get_molecule_name(template):
    # Get all atom lines (ignoring charge/multiplicity line)
    atom_lines = [line.strip() for line in template.split('molecule("""\n')[1].split('\n"""')[0].split('\n')[1:] if line.strip()]
    
    # Count unique atoms (case-insensitive)
    atoms = [line.split()[0].lower() for line in atom_lines]
    unique_atoms = sorted(set(atoms))
    
    return "".join(f"{atom}{atoms.count(atom)}" for atom in unique_atoms)

def run_files_organized():
    mol_name = get_molecule_name(TEMPLATE)
    main_results_folder = f"{mol_name}_calculations"
    if not os.path.exists(main_results_folder):
        os.makedirs(main_results_folder)
    
    total_new_files = 0
    
    for R_value in R_values:
        filename = f"{mol_name}_{R_value:.2f}".replace('.', '_')
        molecule_folder = os.path.join(main_results_folder, filename)
        os.makedirs(molecule_folder, exist_ok=True)
        
        py_file = os.path.join(molecule_folder, filename + ".py")
	
        if not os.path.exists(py_file):
            with open(py_file, "w") as f:
                f.write(TEMPLATE.format(R=R_value, NAME=filename))
            total_new_files += 1

        # Run the python file
        print(f"Running {py_file}...")
        output = subprocess.run(["python", py_file], capture_output=True, text=True)

        # Save the .out file in the same molecule folder
        out_file_path = os.path.join(molecule_folder, filename + ".out")

        with open(out_file_path, "w", encoding="utf-8") as f:
            f.write(output.stdout)
            if output.stderr:
                # Filter out OMP deprecation warnings
                stderr_lines = [
                    line for line in output.stderr.split('\n') 
                    if "OMP: Info #276" not in line and line.strip()
                ]
                
            if stderr_lines:  # Only write if non-OMP errors exist
                f.write("\n--- Error ---\n")
                f.write("\n".join(stderr_lines))
                print(f"Error in {py_file}")
           
        print(f"Completed {filename} - all files saved in '{molecule_folder}'")

    print(f"\n{total_new_files} new Python files created")
    print(f"All files organized in '{main_results_folder}' with subfolders for each molecule")

def run_regression():
    mol_name = get_molecule_name(TEMPLATE)
    calc_base_dir =f"{mol_name}_calculations"

    file_n_list = []
    file_dab_list = []
    file_daa_list = []

    for root, dirs, files in os.walk(calc_base_dir):
        for file in files:
            if file.endswith("_n.npy"):
                file_n_list.append(os.path.join(root, file))
            elif file.endswith("_Dab.npy"):
                file_dab_list.append(os.path.join(root, file))
            elif file.endswith("_Daa.npy"):
                file_daa_list.append(os.path.join(root, file))

    file_n_list = natsorted(file_n_list)
    file_dab_list = natsorted(file_dab_list)
    file_daa_list = natsorted(file_daa_list)

    n_data = np.array([np.load(fname) for fname in file_n_list])
    Dab_data = np.array([np.load(fname) for fname in file_dab_list])
    Daa_data = np.array([np.load(fname) for fname in file_daa_list])

    def multi_output_symbolic_regression(X, y):
        n_samples = X.shape[0]
        n_features = y.shape[1]
        n_outputs = n_features * n_features
        y_reshaped = np.zeros((n_samples, n_outputs))
        
        output_indices = []
        idx = 0
        for j in range(n_features):
            for i in range(n_features):
                y_reshaped[:, idx] = y[:, j, j, i, i]
                output_indices.append((j, i))
                idx += 1
         
        model = PySRRegressor(
            niterations=50,
            populations=30,
            maxsize=7,
            maxdepth=10,
            binary_operators=["*"],
            unary_operators=["sqrt"],
        )
        #print('n_data',X) 
        #print('Dab_data',Dab_data)
        #print('y_reshaped',y_reshaped.shape) 
        #assert 0 
        model.fit(X, y_reshaped)
        equations = []
        for output_idx in range(n_outputs):
            try:
                #eq = model.sympy(output_idx)
                eq = model.sympy([output_idx])
                j, i = output_indices[output_idx]
                equations.append([j, i, output_idx, eq])
            except Exception as e:
                j, i = output_indices[output_idx]
                equations.append([j, i, f"Bababue: {str(e)}"])
        equations_df = pd.DataFrame(equations, columns=['j', 'i', 'equation'])
        equations_df.to_csv('pno5_eqs.csv',columns=['j', 'i', 'equation'])
        return model, equations_df

    model1, equations = multi_output_symbolic_regression(n_data, Dab_data)
    #df = eqs 
    #df.to_csv(f'pno5_equations_{mol_name}.csv', index=False) 
    return model1, equations

# ========== RUN BOTH ==========
if __name__ == "__main__":
    run_files_organized()
    model, results = run_regression()
