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
    robot = ESEE_CDPR(robot_description_file)
    # robot.update_ee(np.array([[65, -120, -7.5],[65,120,-7.5]])*1e-3)
    robot.update_ee(np.array([[0, -100, 0.0],[0,100,0]])*1e-3)
    icl = robot.get_cable_length(robot.vertices)
    tcl = [icl[0]-0.05, icl[1]-0.05, icl[2]-0.05, icl[3]-0.05, icl[4], icl[5], icl[6], icl[7]]
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)


    start_middle_pos = np.array([0.23, 0.3, 0.10])
    end_middle_pos = np.array([0.35, 0.58, 0.10])
    vert_list, cable_length_list, pinch_ee_list = robot.pinch_grasping_planning(start_middle_pos, end_middle_pos, pinch_distance=0.06, elevation_height=0.05, starting_vertices=robot.vertices, n_waypoint=7)
    # save to a pickle:
    with open('./pinch_grasping_waypoints.pkl', 'wb') as f:
        pickle.dump({'pinch_ee_list': pinch_ee_list, 'vert_list': vert_list, 'cable_length_list': cable_length_list}, f)
    


    with open('./pinch_grasping_waypoints.pkl', 'rb') as f:
        data = pickle.load(f)
        waypoints = data['pinch_ee_list']
        vert_list = data['vert_list']
    robot.save_pinch_grasping_sim_pics(waypoints, vert_list)
    