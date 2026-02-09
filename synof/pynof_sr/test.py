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
file_n_list = [f for f in os.listdir('.') if f.endswith("_n2.npy")]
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
print('Chuncho')
print(np.array(np.load("h2_1_19_n.npy")))
print(np.array(np.load("h2_1_19_Dab.npy")))
n_data = [np.load(fname) for fname in file_n_list]
n_data = np.array(n_data)
#print('Occ Number data')
#print(n_data)
Dab_data = [np.load(fname) for fname in file_dab_list]
Dab_data = np.array(Dab_data)
Daa_data = [np.load(fname) for fname in file_daa_list]
Daa_data = np.array(Daa_data)

#print(sum(n_data[300,:]))
#print(Dab_data[:,0,0,0,0].shape)
print('2-RDM')
print(Dab_data[3,:,:,:])
print('n_i')
print(n_data[3,:])
print('Element ab 0000')
print(Dab_data[3,0,0,0,0])
print('Element ab 1111')
print(Dab_data[3,1,1,1,1])
print('Element ab 2222')
print(Dab_data[3,2,2,2,2])
print('Element ab 3333')
print(Dab_data[3,3,3,3,3])
print('Element ab 0011')
print(Dab_data[3,0,0,1,1])
print('Element ab 0022')
print(Dab_data[3,0,0,2,2])
print('Element ab 0033')
print(Dab_data[3,0,0,3,3])
print('Element ab 1122')
print(Dab_data[3,1,1,2,2])
print('Element ab 1133')
print(Dab_data[3,1,1,3,3])
print('Element ab 2233')
print(Dab_data[3,2,2,3,3])

print('List of n_i*n_j')
print('i=0')
print(n_data[3,0]*n_data[3,1])
print(n_data[3,0]*n_data[3,2])
print(n_data[3,0]*n_data[3,3])
print('i=1')
print(n_data[3,1]*n_data[3,2])
print(n_data[3,1]*n_data[3,3])
print('i=2')
print(n_data[3,2]*n_data[3,3])


print('List of Sqrt(ni*nj)')
print('i=0')
print(np.sqrt(n_data[3,0]*n_data[3,1]))
print(np.sqrt(n_data[3,0]*n_data[3,2]))
print(np.sqrt(n_data[3,0]*n_data[3,3]))
print('i=1')
print(np.sqrt(n_data[3,1]*n_data[3,2]))
print(np.sqrt(n_data[3,1]*n_data[3,3]))
print('i=2')
print(np.sqrt(n_data[3,2]*n_data[3,3]))

print('List of n_i^2')
print(n_data[3,:]**2)
