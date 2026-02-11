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
    
    # robot.update_pinch_ee_w_pp(np.array([[0, -120, -7.5],[0,120,-7.5]])*1e-3)
    # robot.update_pinch_ee_w_pp(np.array([[0, -100, 0],[0, -100, 0]])*1e-3)
    icl = robot.initial_cable_length.copy()
    print("Initial Cable Lengths:", icl)
    print("robot srs width:", robot.srs_width)
    # shorten list from 40 to 115, step 5 mm
    shorten_list = list(range(40, 120, 5))
    for shorten in shorten_list:
        tcl = [icl[0]-shorten*1e-3, icl[1]-shorten*1e-3, icl[2]-shorten*1e-3, icl[3]-shorten*1e-3, icl[4], icl[5], icl[6], icl[7]]
        print("Target Cable Lengths:", tcl)
        # Q_list, vert_length = robot.FKD_time(tcl, 0.2, robot.vertices)
        Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
        print("Cable Tensions:", cable_tension)
        # mid pos is the middle point between first four ee
        pp_verts = vert_length[robot.pp_idx]        
        robot.update_ee(np.array([[0, -100, 0],[0, 100, 0]])*1e-3)
        pinch_vertices = robot.get_ee_pos(vert_length)
        print("Pinch Vertices (m):", pinch_vertices)
        distance = abs(pinch_vertices[0,1]-pinch_vertices[1,1])
        mid_pos = np.mean(pinch_vertices, axis=0)
        ee_centered = pp_verts - mid_pos
        vert_centered = vert_length - np.mean(vert_length, axis=0)
        print("Pinch Distance (m):", distance)
        print("EE Centered Positions (m):", ee_centered)
        # pickle_filename = "shape_primitives/sp_" + str(shorten) + "mm.pkl"
        pickle_filename = "sp_vert_forpaper/vert_" + str(shorten) + "mm.pkl"
        shape_primitive = {"vert_centered": vert_centered}
        with open(pickle_filename, 'wb') as f:
            pickle.dump(shape_primitive, f)
    exit(0)
    # # robot.animate_sequence(Q_list)


    tcl = [icl[0]-80*1e-3, icl[1]-80*1e-3, icl[2]-60*1e-3, icl[3]-60*1e-3, icl[4], icl[5], icl[6], icl[7]]
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
    print("Cable Tensions:", cable_tension)
    robot.visulize_mesh(vert_length)
    # exit(0)
    mid_x = (np.max(vert_length[:,0]) - np.min(vert_length[:,0]))/2
    mid_y = (np.max(vert_length[:,1]) - np.min(vert_length[:,1]))/2
    min_z = np.min(vert_length[:,2])
    mid_pos = np.array([mid_x, mid_y, min_z])
    pp_verts = vert_length[robot.pp_idx]
    ee_centered = pp_verts - mid_pos
    pickle_filename = "shape_primitives/sp_insymmetric.pkl"
    shape_primitive = {"mid_pos": mid_pos, "ee_centered": ee_centered}
    with open(pickle_filename, 'wb') as f:
        pickle.dump(shape_primitive, f)
    
    # mid_pos = 

