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


def visualize_ws_points(robot, vert_length, is_ws_point, mid_point_list):
    p = pv.Plotter()
    n_points = len(is_ws_point)
    mesh = pv.PolyData(vert_length)
    mesh.faces = np.hstack([[4, *tet] for tet in robot.tetrahedra])

    p.add_mesh(mesh, color='lightgrey', opacity=0.5, show_edges=True)
    # add cable lines
    for j in range(robot.nCable):
        p.add_lines(np.array([robot.pulley_location[j], vert_length[robot.pp_idx[j]]]), color='green', width=0.01)
    # p.add_mesh(robot.mesh, color='lightgrey', opacity=0.5, show_edges=True)
    for i in range(n_points):
        if is_ws_point[i] == 1:
            sphere = pv.Sphere(radius=0.004, center=mid_point_list[i])
            p.add_mesh(sphere, color='green')
        else:
            sphere = pv.Sphere(radius=0.004, center=mid_point_list[i])
            p.add_mesh(sphere, color='red')
    # p.add_legend()
    p.show_grid()
    # p.show_axes()
    # make axis equal
    p.set_scale(1, 1, 1)
    p.show()
    # save to picture
    p.screenshot("ws_points_visualization_60mm_rot15.png")


if __name__ == "__main__":
    robot_description_file = './models/robot_exp.pickle'
    # robot_description_file = './models/robot_grasping_thin.pickle'
    robot = ESEE_CDPR(robot_description_file)
    folder_name = 'grid_IKD_data'
    shorten = 60
    icl = robot.initial_cable_length.copy()
    tcl = [icl[0]-shorten*1e-3, icl[1]-shorten*1e-3, icl[2]-shorten*1e-3, icl[3]-shorten*1e-3, icl[4], icl[5], icl[6], icl[7]]
    # Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
    vert_pickle = 'shape_primitives/sp_60mm_rot15_starting_vertices.pkl'
    with open(vert_pickle, 'rb') as f:
        vert_data = pickle.load(f)
    vert_length = vert_data['starting_vertices']
    minz_vert = min(vert_length[:, 2])
    maxz_vert = max(vert_length[:, 2])
    offset = maxz_vert - minz_vert
    tol = 2e-4
    # grid_ikd_file = os.path.join(folder_name, "gridIKD_" + str(shorten) + "mm.pkl")
    grid_ikd_file = os.path.join(folder_name, "gridIKD_60mm_rot15.pkl")
    with open(grid_ikd_file, 'rb') as f:
        grid_ikd_data = pickle.load(f)
    cable_length_list = grid_ikd_data['cable_length_list']
    mid_point_list = grid_ikd_data['mid_point_list']
    for mid_point in mid_point_list:
        mid_point[2] += offset

    diff_list = grid_ikd_data['diff_list']
    is_ws_point = [0 for _ in range(len(mid_point_list))]
    for i in range(len(cable_length_list)):
        diff = diff_list[i]
        if diff < tol:
            is_ws_point[i] = 1
    
    visualize_ws_points(robot, vert_length, is_ws_point, mid_point_list)