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



execute_cl_file = "trajectories/traj4_papercan.pkl"
with open(execute_cl_file, 'rb') as f:
    # Load the pick-and-place command list from the pickle file
    traj_data = pickle.load(f)

cl_list = traj_data['cable_length_list']
time_list = traj_data['time_stamp_list']
waypoints_all = traj_data['waypoints_all']
print("Loaded waypoints:", waypoints_all)

