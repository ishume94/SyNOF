"""Imports the values from the current config file in the running folder. Maybe it can be done cleaner with a parser?"""

from config import *

try:
    PASS_INTEGRALS
except NameError:
    PASS_INTEGRALS = False
