import array
import numpy as np
import pyvista as pv
from scipy.linalg import ldl, solve_triangular
import os
import sys
import inspect
import time
import csv
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 
from utilities import *
import matplotlib.pyplot as plt
import pickle
from ESEE_CDPR_sys import ESEE_CDPR_sys

if __name__ == '__main__':
    esee_cdpr = ESEE_CDPR_sys("models/robot_exp.pickle", motorPort="/dev/ttyUSB0")
    print("ESEE CDPR system initialized.")
    time.sleep(0.1)
    esee_cdpr.retrive_last_executed_length('last_cable_length.pickle')
    esee_cdpr.checkpoint("System reset to initial cable lengths.")
    esee_cdpr.exit_all()