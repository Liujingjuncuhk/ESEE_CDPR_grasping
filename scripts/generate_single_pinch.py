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
    # robot.update_ee(np.array([[0, -120, -7.5],[0,120,-7.5]])*1e-3)
    robot.update_ee(np.array([[0, -100, 0],[0, 100, 0]])*1e-3)
    icl = robot.get_cable_length(robot.vertices)
    tcl = [icl[0]-0.06, icl[1]-0.06, icl[2]-0.06, icl[3]-0.06, icl[4], icl[5], icl[6], icl[7]]
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
    # print ee poses
    ee_pos = robot.get_ee_pos(vert_length)
    print("End-Effector Positions:")
    for i in range(robot.n_ee):
        print(f"EE {i+1}: ", ee_pos[i,:])
    # robot.visulize_mesh(vert_length)
    # exit(0)

    middle_1 = np.array([0.28, 0.38, 0.15])
    distance = 0.06
    Q_list_all, vert, tar_ee_pos = robot.ikd_pinch(middle_1, distance, vert_length)
    robot.visulize_mesh_w_tar_ee_pos(vert, tar_ee_pos)