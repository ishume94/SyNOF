# Template for SP (dissociation curve)

import subprocess
import os
import numpy as np
import signal

# Template for pynof
TEMPLATE = '''\
import pynof
import numpy as np

mol = pynof.molecule("""
0 1
  Li  0.0000  0.0000 0.0000
  H  0.0000  0.0000 {R}
""")

p = pynof.param(mol,"6-31g")

p.ipnof = 5


p.RI = True
p.gpu = True

p.title = "{NAME}"
E,C,n,fmiug0 = pynof.compute_energy(mol,p,printmode=True)
Daa, Dab = pynof.compute_2RDM(p,n)

np.save(p.title+"_Daa.npy",np.array(Daa))
np.save(p.title+"_Dab.npy",np.array(Dab))
'''

def timeout_handler(signum, frame):
    raise TimeoutError

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(60)

try:
    points = input("How many points?: ")
    signal.alarm(0)
except TimeoutError:
    print("\n Using default value (100)...")
    points = "100"  

try:
    points = int(points)
except ValueError:
    print("You must enter a valid integer.")
    exit(1)

# Definir los valores de R
R_values = np.linspace(0.1, 5, points)

# Crear los archivos para cada valor de R
def files_creator(py_file,R_value,filename):
    nr = 0
    if not os.path.exists(py_file):
        with open(py_file, "w") as f:
            f.write(TEMPLATE.format(R=R_value, NAME=filename))
            nr += 1
    return nr

def run_files():
    
    for R_value in R_values:
        filename = f"h2_{R_value:.2f}".replace('.', '_')
        py_file = filename+".py"
        nr = files_creator(py_file,R_value,filename)
        output = subprocess.run(["python", py_file], capture_output=True, text=True) 
        if not os.path.exists(filename+".out"):
            with open(f"{os.path.splitext(py_file)[0]}.out", "w", encoding="utf-8") as f:
                f.write(output.stdout)
                if output.stderr:
                    f.write("\n--- Error ---\n")
                    f.write(output.stderr)
                    print("Error in ",py_file)
    print(nr," new files have been created")


run_files()
