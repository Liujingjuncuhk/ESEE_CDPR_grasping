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
import cv2

def save_sequence_to_folder(robot: ESEE_CDPR, verts_all, folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    for i in range(len(verts_all)):
        verts = verts_all[i]
        # visualize and save each frame
        plotter = pv.Plotter(off_screen=True)
        mesh = pv.PolyData(verts)
        mesh.faces = np.hstack([[4, *tet] for tet in robot.tetrahedra])
        plotter.add_mesh(mesh, color='lightblue', show_edges=True)
        
        # draw cables   
        plotter.add_points(robot.pulley_location, color='green', point_size=10, render_points_as_spheres=True)
        for j in range(robot.nCable):
            plotter.add_lines(np.array([robot.pulley_location[j], verts[robot.pp_idx[j]]]), color='green')
        plotter.show_grid()
        plotter.show_axes()
        img_path = os.path.join(folder_path, f'frame_{i:04d}.png')
        frame = plotter.screenshot(return_img=True)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(img_path, frame_bgr)
        plotter.close()


traj_folder = 'trajectories'
traj_filename = 'traj5_cup.pkl'
traj_file = os.path.join(traj_folder, traj_filename)
with open(traj_file, 'rb') as f:
    traj_data = pickle.load(f)
planning_waypoints = traj_data['waypoints_all']
cl_list = traj_data['cable_length_list']
time_list = traj_data['time_stamp_list']
print("planning waypoints for:", traj_filename, ":", planning_waypoints)
exit(0)
robot_description_file = './models/robot_exp.pickle'
robot = ESEE_CDPR(robot_description_file)


verts_all = robot.FKD_sequence_static(cl_list, robot.vertices)
print("Total frames to visualize:", len(verts_all))
output_folder = os.path.join('visualization_output', traj_filename.replace('.pkl', ''))
save_sequence_to_folder(robot, verts_all, output_folder)

