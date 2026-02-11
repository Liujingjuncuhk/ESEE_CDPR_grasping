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


def path_planning_point_samemm(waypoints_config_samemm):
    shorten = waypoints_config_samemm[0][0]
    for i in range(len(waypoints_config_samemm)-1):
        if waypoints_config_samemm[i][0] != waypoints_config_samemm[i+1][0]:
            print("wrong shorten in waypoints_config_samemm, replanning")
            return None
    waypoints = [wp[1] for wp in waypoints_config_samemm]
    path_folder_name = 'path_planning_data'
    path_folder_file = os.path.join(path_folder_name, "path_planning_" + str(shorten) + "mm.pkl")
    with open(path_folder_file, 'rb') as f:
        path_planning_data = pickle.load(f)
    graph = path_planning_data['graph']
    ws_pointset = path_planning_data['ws_pointset']
    kdtree = KDTree(ws_pointset)
    cable_length_ws = path_planning_data['cable_length_ws']
    path = []
    cls = []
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
        # delete the last element of cls
        
        if i == 0:
            path.append(segment_points[0])
            cls.append(cable_length_ws[path_indices[0]])
        path.extend(segment_points[1:])
        for j in range(1, len(path_indices)):
            cls.append(cable_length_ws[path_indices[j]])
        # if i == len(waypoints) - 2:
        #     path.append(end_pos)
        #     cls.append(cable_length_ws[end_idx])
    print("planned path :", path)
    print("planned cable lengths:", cls)
    return path, cls
    
def divide_waypoints_by_shorten(waypoints_all):
    waypoints_list = []
    current_shorten = waypoints_all[0][0]
    current_waypoints = []
    for i in range(len(waypoints_all)):
        shorten = waypoints_all[i][0]
        if shorten == current_shorten:
            current_waypoints.append(waypoints_all[i])
        else:
            current_shorten = shorten
            if np.linalg.norm(current_waypoints[-1][1] - waypoints_all[i][1]) > 1e-6:
                print("replanning needed between different shortens")
                return None
            waypoints_list.append(current_waypoints)
            current_waypoints = [waypoints_all[i]]
    waypoints_list.append(current_waypoints)
    return waypoints_list


def trajectory_planning_all(waypoints_all, moving_speed_mm_per_s=30, time_between_sps = 1):
    divided_points = divide_waypoints_by_shorten(waypoints_all)
    cl_list = []
    t_list = []
    for i in range(len(divided_points)):
        waypoints_config_samemm = divided_points[i]
        path_points, cable_lengths = path_planning_point_samemm(waypoints_config_samemm)
        if path_points is None:
            print("Path planning failed for waypoints:", waypoints_config_samemm)
            return None, None
        # compute time stamps based on moving speed
        n_points = len(path_points)
        t_list.append(time_between_sps)
        cl_list.append(cable_lengths[0])
        for i in range(n_points-1):
            dist = np.linalg.norm(path_points[i+1] - path_points[i])
            dist_mm = dist * 1e3  # convert to mm
            move_time = dist_mm / moving_speed_mm_per_s
            t_list.append(move_time)
            cl_list.append(cable_lengths[i])
        # add time for staying at the last point
        t_list.append(time_between_sps)
        cl_list.append(cable_lengths[-1])
        
    # delete the final t val
    t_list = t_list[0:-1]
    return cl_list, t_list

robot_description_file = './models/robot_exp.pickle'
robot = ESEE_CDPR(robot_description_file)
path_folder_name = 'path_planning_data'

waypoints_all = [[40, np.array([0.27, 0.3, 0.25])],
                 [40, np.array([0.28, 0.18, 0.25])],
                 [40, np.array([0.28, 0.18, 0.16])],
                 [115, np.array([0.28, 0.18, 0.16])],
                 [115, np.array([0.28, 0.18, 0.20])],
                 [115, np.array([0.28, 0.60, 0.20])], 
                 [115, np.array([0.28, 0.60, 0.16])], 
                 [40, np.array([0.28, 0.60, 0.16])],
                 [40, np.array([0.28, 0.60, 0.25])], 
                 [40, np.array([0.28, 0.4, 0.25])]]

# waypoints_divided = divide_waypoints_by_shorten(waypoints_all)
# print("Divided waypoints:", waypoints_divided)
# path, cls = path_planning_point_samemm(waypoints_all[0:3])
# print("length of path points:", len(path))
# print("length of cable lengths:", len(cls))
# print("Path points:", path)
# print("Cable lengths:", cls)
cl_list, t_list = trajectory_planning_all(waypoints_all, moving_speed_mm_per_s=40, time_between_sps=1)
print("length of final cable lengths list:", len(cl_list))
print("length of final time stamps list:", len(t_list))
print("Final cable lengths list:", cl_list)
print("Final time stamps list:", t_list)

pkl_filename = 'traj4_papercan.pkl'
with open(pkl_filename, 'wb') as f:
    pickle.dump({'waypoints_all': waypoints_all, 'cable_length_list': cl_list, 'time_stamp_list': t_list}, f)
