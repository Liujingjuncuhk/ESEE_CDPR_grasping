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

def visualize_vertices(robot: ESEE_CDPR, vert_centered_list):
    p = pv.Plotter()
    for i, vert_centered in enumerate(vert_centered_list):
        mesh = pv.PolyData(vert_centered)
        # there are a total of 16 tetrahedra, make all plot into a 4x4 grid
        mesh.points[:, 1] += (i % 4) * 0.2
        mesh.points[:, 2] -= (i // 4) * 0.15
        mesh.faces = np.hstack([[4, *tet] for tet in robot.tetrahedra])
        # opacity = 0.2 + 0.8 * i / len(vert_centered_list)
        p.add_mesh(mesh, color='lightblue', show_edges=True)

    p.show()
    # save to picture
    p.screenshot("sp_vertices_visualization_all.png")

if __name__ == "__main__":
    robot_description_file = './models/robot_exp.pickle'
    # folder_name = 'grid_IKD_data'
    # if not os.path.exists(folder_name):
    #     os.makedirs(folder_name)
    robot = ESEE_CDPR(robot_description_file)
    shorten_list = list(range(40, 120, 5))
    vert_list = []
    for shorten in shorten_list:
        vert_pickle_file = "sp_vert_forpaper/vert_" + str(shorten) + "mm.pkl"
        # grid_file = os.path.join(folder_name, "gridIKD_" + str(shorten) + "mm.pkl")
        with open(vert_pickle_file, 'rb') as f:
            vert_data = pickle.load(f)
        vert_centered = vert_data['vert_centered']
        vert_list.append(vert_centered)
    visualize_vertices(robot, vert_list)
    