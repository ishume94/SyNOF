import pysr
import sympy as sp
import numpy as np
from matplotlib import pyplot as plt
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split
import pandas as pd
import os
from natsort import natsorted
import glob

#R_values = np.linspace(0.5, 5.5, 10)

#R_values = set(map(lambda x: str(x).replace(".", "_"), R_values))
#print(R_values)
file_n_list = [f for f in os.listdir('.') if f.endswith("_n.npy")]
file_dab_list = [f for f in os.listdir('.') if f.endswith("_Dab.npy")]
file_daa_list = [f for f in os.listdir('.') if f.endswith("_Daa.npy")]
file_n_list = natsorted(file_n_list)
file_dab_list = natsorted(file_dab_list)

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


print(0.5*n_data[0,0]-Dab_data[0,0,1,0,1])
#print('Density matrix data, ab')
#print(Dab_data)
#print('Density matrix data, aa')
#print(Daa_data)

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
    niterations=50,
    populations=30,
    maxsize=7,
    maxdepth=10,
    #complexity_of_constants=4,
    #elementwise_loss=elementwise_loss,
    binary_operators=["*"],#, "+", "-"],
    unary_operators=["sqrt"], #, "sqr(x)=x^2"], #, "omx(x)=1-x"],  # Custom operator
    #extra_sympy_mappings={"sqr": lambda x: x**2},
    #extra_sympy_mappings={"omx": lambda x: 1-x},
)


equations = []

for j in range(n_data.shape[1]):
    for i in range(n_data.shape[1]):
        n_ji = n_data[:,[j,i]]
        Dab_ele = Dab_data[:,j,j,i,i]
        print('Matrix element to fit')
        print(Dab_ele.shape)
        model.fit(n_data,Dab_ele)
        eq = model.sympy()
        #x0, x1 = sp.symbols("x0 x1")
        #xj, xi = sp.symbols(f"x{j+1} x{i+1}")
        #feq = eq.subs({x0: xj, x1: xi})
        equations.append([j,i,eq])
    
print(pd.DataFrame(equations, columns=['xj','xi','eq']))

