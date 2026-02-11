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
import networkx as nx
from scipy.spatial import KDTree

robot_description_file = './models/robot_exp.pickle'
grid_folder_name = 'grid_IKD_data'
path_folder_name = 'path_planning_data'
if os.path.exists(path_folder_name) is False:
    os.mkdir(path_folder_name)

robot = ESEE_CDPR(robot_description_file)
tol = 4e-4
shorten_list = list(range(40, 120, 5))
for shorten in shorten_list:
    filename_path_planning_data = os.path.join(path_folder_name, "path_planning_" + str(shorten) + "mm.pkl")
    icl = robot.initial_cable_length.copy()
    tcl = [icl[0]-shorten*1e-3, icl[1]-shorten*1e-3, icl[2]-shorten*1e-3, icl[3]-shorten*1e-3, icl[4], icl[5], icl[6], icl[7]]
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
    minz_vert = min(vert_length[:, 2])
    maxz_vert = max(vert_length[:, 2])
    offset = maxz_vert - minz_vert
    grid_ikd_file = os.path.join(grid_folder_name, "gridIKD_" + str(shorten) + "mm.pkl")
    with open(grid_ikd_file, 'rb') as f:
        grid_ikd_data = pickle.load(f)
    cable_length_list = grid_ikd_data['cable_length_list']
    mid_point_list = grid_ikd_data['mid_point_list']
    diff_list = grid_ikd_data['diff_list']
    n_ws_points = 0
    is_ws_point = [0 for _ in range(len(mid_point_list))]
    cl_ws = []
    mid_point_ws = []
    for i in range(len(cable_length_list)):
        diff = diff_list[i]
        if diff < tol:
            is_ws_point[i] = 1
            cl_ws.append(cable_length_list[i])
            mid_point_ws.append(mid_point_list[i])
            n_ws_points += 1

    ws_pointset = np.array(mid_point_ws)
    graph = nx.Graph()
    kdtree = KDTree(ws_pointset)
    for i in range(n_ws_points):
        point = ws_pointset[i]
        indices = kdtree.query_ball_point(point, r=0.03)
        for idx in indices:
            if i != idx:
                dist = np.linalg.norm(ws_pointset[i] - ws_pointset[idx])
                graph.add_edge(i, idx, weight=dist)

    path_planning_data = {
        'cable_length_ws': cl_ws,
        'ws_pointset': ws_pointset,
        'graph': graph,
        'kdtree': kdtree
    }

    with open(filename_path_planning_data, 'wb') as f:
        pickle.dump(path_planning_data, f)