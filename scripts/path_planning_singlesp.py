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

def visualize_path(robot:ESEE_CDPR, path_points, ws_pointset=None):
    p = pv.Plotter()
    n_points = len(path_points)
    
    if ws_pointset is not None:
        for wp in ws_pointset:
            sphere = pv.Sphere(radius=0.002, center=wp)
            p.add_mesh(sphere, color='green')
    for i in range(n_points-1):
        p.add_lines(np.array([path_points[i], path_points[i+1]]), color='blue', width=0.01)
        sphere = pv.Sphere(radius=0.004, center=path_points[i])
        p.add_mesh(sphere, color='yellow')
    # add ESEE_CDPR pulley locations
    for j in range(robot.nCable):
        sphere = pv.Sphere(radius=0.005, center=robot.pulley_location[j])
        p.add_mesh(sphere, color='white')
    sphere = pv.Sphere(radius=0.004, center=path_points[-1])
    p.add_mesh(sphere, color='yellow')
    p.show_grid()
    p.show_axes()
    # make axis equal
    p.set_scale(1, 1, 1)
    p.show()



robot_description_file = './models/robot_exp.pickle'
robot = ESEE_CDPR(robot_description_file)
path_folder_name = 'path_planning_data'
shorten = 100
filename_path_planning_data = os.path.join(path_folder_name, "path_planning_" + str(shorten) + "mm.pkl")
with open(filename_path_planning_data, 'rb') as f:
    path_planning_data = pickle.load(f)
graph = path_planning_data['graph']
ws_pointset = path_planning_data['ws_pointset']
kdtree = KDTree(ws_pointset)
cable_length_ws = path_planning_data['cable_length_ws']
icl = robot.initial_cable_length.copy()
tcl = [icl[0]-shorten*1e-3, icl[1]-shorten*1e-3, icl[2]-shorten*1e-3, icl[3]-shorten*1e-3, icl[4], icl[5], icl[6], icl[7]]
Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
start_point = np.array([0.27, 0.25, 0.08])
end_point = np.array([0.3, 0.51, 0.08])
waypoints = [np.array([0.27, 0.25, 0.08]),np.array([0.27, 0.4, 0.2]), np.array([0.3, 0.51, 0.08])]
full_path = []
for i in range(len(waypoints)-1):
    start_pos = waypoints[i]
    end_pos = waypoints[i+1]
    _, start_idx = kdtree.query(start_pos)
    _, end_idx = kdtree.query(end_pos)
    path_indices = nx.astar_path(
                    graph, 
                    start_idx, 
                    end_idx, 
                    heuristic=lambda u, v: np.linalg.norm(ws_pointset[u] - ws_pointset[v]),
                    weight='weight'
                )
    segment_points = ws_pointset[path_indices]
    if i == 0:
        full_path.append(start_pos)
    full_path.extend(segment_points[1:])
    if i == len(waypoints) - 2:
        full_path.append(end_pos)

actual_path = np.array(full_path)
visualize_path(robot, actual_path, ws_pointset)
