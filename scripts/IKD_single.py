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
    shorten = 80
    # robot.visulize_mesh(robot.vertices)
    # exit(0)
    ee_pickle_file = "shape_primitives/sp_" + str(shorten) + "mm.pkl"
    with open(ee_pickle_file, 'rb') as f:
        ee_data = pickle.load(f)
    mid_pos_init = ee_data['mid_pos']
    distance = ee_data['distance']
    ee_centered = ee_data['ee_centered']
    ee_centered  = add_rotation(ee_centered, 'y', 15)
    ee_shape_initial = ee_centered + mid_pos_init
    saved_picklefile = f'shape_primitives/sp_{shorten}mm_xrot15.pkl'
    # with open(saved_picklefile, 'wb') as f:
    #     pickle.dump({'mid_pos': mid_pos_init, 'distance': distance, 'ee_centered': ee_centered}, f)
    starting_vertices, diff = robot.shape_servoing_forws(ee_shape_initial, robot.vertices)
    robot.visulize_mesh_w_tar_ee_pos(starting_vertices, ee_shape_initial)
    exit(0)
    # save starting vertices to a pickle
    with open(f'shape_primitives/sp_{shorten}mm_xrot15_starting_vertices.pkl', 'wb') as f:
        pickle.dump({'starting_vertices': starting_vertices}, f)
    exit(0)
    mid_pos = np.array([0.24, 0.45, 0.16])
    tar_ee_pos = ee_centered + mid_pos
    starting_vertices, diff = robot.shape_servoing_forws(tar_ee_pos, starting_vertices)
    robot.visulize_mesh_w_tar_ee_pos(starting_vertices, tar_ee_pos)