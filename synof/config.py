"""Imports the values from the current config file in the running folder. Maybe it can be done cleaner with a parser?"""

from config import *

try:
    PASS_INTEGRALS
except NameError:
    PASS_INTEGRALS = False

try:
    PREFER_OCCUPATIONS
except NameError:
    PREFER_OCCUPATIONS = False

try:
    OCCUPATION_VARIABLE_COMPLEXITY
except NameError:
    OCCUPATION_VARIABLE_COMPLEXITY = 1

try:
    INTEGRAL_VARIABLE_COMPLEXITY
except NameError:
    INTEGRAL_VARIABLE_COMPLEXITY = 8

try:
    COMPLEXITY_OF_CONSTANTS
except NameError:
    COMPLEXITY_OF_CONSTANTS = None
