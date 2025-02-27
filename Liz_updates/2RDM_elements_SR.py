import pysr
#from pysr.sr import (
#    idx_model_selection,
#)
import sympy as sp
import numpy as np
from matplotlib import pyplot as plt
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split
import pandas as pd
import os

import glob

#R_values = np.linspace(0.1, 6, 100)
R_values = np.arange(0,6,0.1)
print(len(R_values))
R_values = set(map(lambda x: str(x).replace(".", "_"), R_values))
print(len(R_values))

file_n_list = [
    f for f in os.listdir('.') 
    if "_n.npy" in f and any(r in f for r in R_values)
]

file_d_list = [
    f for f in os.listdir('.')
    if "_Daa.npy" in f and any(r in f for r in R_values)
]

n_data = [np.load(fname) for fname in file_n_list]
n_data = np.array(n_data)
Dab_data = [np.load(fname) for fname in file_d_list]
Dab_data = np.array(Dab_data)

print(Dab_data[7])

default_pysr_params = dict(
    #populations=30,
    model_selection="best",
)

# Learn equations
model = PySRRegressor(
    niterations=500,#00,
    populations=50,
    binary_operators=["+", "*", "-"],
    unary_operators=["sqrt"], #, "sqr(x)=x^2"], #, "omx(x)=1-x"],  # Custom operator
    #extra_sympy_mappings={"sqr": lambda x: x**2},
    #extra_sympy_mappings={"omx": lambda x: 1-x},
)


equations = []
#scores = []

for j in range(n_data.shape[1]):
    for i in range(n_data.shape[1]):
        n_ji = n_data[:,[j,i]]
        Dab_ele = Dab_data[:,j,j,i,i]
        model.fit(n_ji,Dab_ele)
        x0 = sp.symbols('x0')
        x1 = sp.symbols('x1')
        eq = model.sympy()
        eq_num = sp.lambdify((x0, x1), eq, 'numpy')
        Dab_ele_sr = eq_num(n_data[:,j], n_data[:,i])
        mse = np.mean((Dab_ele_sr-Dab_ele)**2)
        loss = model.equations_["loss"].max()
        #print(loss)
        indx = model.equations_["loss"].idxmax()
        print(indx)
        #print(model.equations_)
        score = model.equations_.iloc[indx]["score"]
        print(score)
        x0, x1 = sp.symbols("x0 x1")
        xj, xi = sp.symbols(f"x{j+1} x{i+1}")
        feq = eq.subs({x0: xj, x1: xi})
        equations.append([j+1,i+1,feq])#,loss,score,mse,Dab_ele,Dab_ele_sr])
    
#print(equations[4])
results = pd.DataFrame(equations, columns=['xj','xi','eq'])#,'loss','score','mse','Dab original', 'Dab pysr'])#,'MSE'])
print(results)
#print(results.to_latex(index=False))

