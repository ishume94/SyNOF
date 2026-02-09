import pysr
import sympy as sp
import numpy as np
from matplotlib import pyplot as plt
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split
import pandas as pd
import os

import glob

#R_values = np.linspace(0.5, 5.5, 10)

#R_values = set(map(lambda x: str(x).replace(".", "_"), R_values))
#print(R_values)
file_n_list = [f for f in os.listdir('.') if f.endswith("_n.npy")]
file_dab_list = [f for f in os.listdir('.') if f.endswith("_Dab.npy")]
file_daa_list = [f for f in os.listdir('.') if f.endswith("_Daa.npy")]

#file_n_list = [
#    f for f in os.listdir('.')
#    if "_n.npy" in f and any(r in f for r in R_values)
#]
#file_dab_list = [
#    f for f in os.listdir('.')
#    if "_Dab.npy" in f and any(r in f for r in R_values)
#]

#file_daa_list = [
#    f for f in os.listdir('.')
#    if "_Daa.npy" in f and any(r in f for r in R_values)
#]

n_data = [np.load(fname) for fname in file_n_list]
n_data = np.array(n_data)
print('Occ Number data')
print(n_data)
Dab_data = [np.load(fname) for fname in file_dab_list]
Dab_data = np.array(Dab_data)
Daa_data = [np.load(fname) for fname in file_daa_list]
Daa_data = np.array(Daa_data)

Dab_test=np.sqrt(n_data[:,1]*n_data[:,3])

default_pysr_params = dict(
    populations=30,
    model_selection="best",
)
# Custom Loss
elementwise_loss = """function loss_fnc(prediction, target)
    scatter_loss = abs(log((abs(prediction)+1e-20) / (abs(target)+1e-20)))
    sign_loss = 10 * (sign(prediction) - sign(target))^2
    return scatter_loss + sign_loss
end
"""
# Learn equations
model = PySRRegressor(
    niterations=10,
    populations=100,
    maxsize=7,
    maxdepth=10,
    #complexity_of_constants=4,
    #elementwise_loss=elementwise_loss,
    binary_operators=["*"],#, "+", "-"],
    unary_operators=["sqrt"], #, "sqr(x)=x^2"], #, "omx(x)=1-x"],  # Custom operator
    #extra_sympy_mappings={"sqr": lambda x: x**2},
    #extra_sympy_mappings={"omx": lambda x: 1-x},
)

model.fit(n_data,Dab_test)
#model.fit(n_data,Dab_data[:,1,1,1,1])
print(model.sympy())
