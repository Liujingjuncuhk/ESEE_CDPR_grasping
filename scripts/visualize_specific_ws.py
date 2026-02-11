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
    # robot_description_file = './models/robot_grasping_thin.pickle'
    robot = ESEE_CDPR(robot_description_file)
    folder_name = 'grid_IKD_data'
    shorten = 90
    
    grid_ikd_file = os.path.join(folder_name, "gridIKD_" + str(shorten) + "mm.pkl")
    with open(grid_ikd_file, 'rb') as f:
        grid_ikd_data = pickle.load(f)
    cable_length_list = grid_ikd_data['cable_length_list']
    mid_point_list = grid_ikd_data['mid_point_list']
    diff_list = grid_ikd_data['diff_list']

    mid_point_pos = np.array([0.28, 0.03, 0.08])
    print("type of mid_point_pos:", type(mid_point_list))
    # find the matching point of mid_point_pos in mid_point_list, with corresponding cable length
    for i in range(len(mid_point_list)):
        if np.linalg.norm(np.array(mid_point_list[i]) - mid_point_pos) < 1e-6:
            print("Found matching point at index:", i)
            print("Corresponding cable lengths:", cable_length_list[i])
            cable_length = cable_length_list[i]
            break
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(cable_length, robot.vertices)
    # print("shape of mid_point_pos:", mid_point_pos.shape)
    
