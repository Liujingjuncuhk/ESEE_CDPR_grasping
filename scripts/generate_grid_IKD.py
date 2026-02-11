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
from ESEE_CDPR import ESEE_CDPR

if __name__ == "__main__":
    robot_description_file = './models/robot_exp.pickle'
    folder_name = 'grid_IKD_data'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    robot = ESEE_CDPR(robot_description_file)
    shorten_list = list(range(40, 120, 5))
    for shorten in shorten_list:
        ee_pickle_file = "shape_primitives/sp_" + str(shorten) + "mm.pkl"
        grid_file = os.path.join(folder_name, "gridIKD_" + str(shorten) + "mm.pkl")
        
        step = [0.01, 0.02, 0.02]
        xyzrange = [[0.24, 0.32], [0.23, 0.53], [0.08, 0.3]]
        mid_point_list, cable_length_list, diff_list = robot.generate_grid_IKD(xyzrange, step, ee_pickle_file)
        with open(grid_file, 'wb') as f:
            pickle.dump({"cable_length_list": cable_length_list, "mid_point_list": mid_point_list, "diff_list": diff_list}, f)
        print(f"grid_file data saved to {grid_file}")

