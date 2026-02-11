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

robot = ESEE_CDPR(robot_description_file)
robot.update_ee(np.array([[0, -100, 0],[0, 100, 0]])*1e-3)
shorten_list = list(range(40, 120, 5))
dist_list = []
for shorten in shorten_list:
    icl = robot.initial_cable_length.copy()
    tcl = [icl[0]-shorten*1e-3, icl[1]-shorten*1e-3, icl[2]-shorten*1e-3, icl[3]-shorten*1e-3, icl[4], icl[5], icl[6], icl[7]]
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
    pinch_vertices = robot.get_ee_pos(vert_length)
    distance = abs(pinch_vertices[0,1]-pinch_vertices[1,1])
    distance = distance * 1e3  # convert to mm
    distance = round(distance, 2)
    dist_list.append(distance)
    print("Shorten (mm):", shorten, " Pinch Distance (mm):", distance)

print("Shorten List (mm):", shorten_list)
print("Distance List (mm):", dist_list)