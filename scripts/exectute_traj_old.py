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
from ESEE_CDPR_sys import ESEE_CDPR_sys


if __name__ == '__main__':
    esee_cdpr = ESEE_CDPR_sys("models/robot_exp.pickle", motorPort="/dev/ttyUSB0")
    print("ESEE CDPR system initialized.")
    time.sleep(0.1)
    execute_cl_file = "trajectories/pick_and_place_trajectory_new.pickle"
    with open(execute_cl_file, 'rb') as f:
        # Load the pick-and-place command list from the pickle file
        pick_place_commands = pickle.load(f)
    length_cmd = pick_place_commands['cable_length_list']
    n_cmd = len(length_cmd)
    t_list = [1 for _ in range(n_cmd)]
    cl_speed = [0.08 for _ in range(esee_cdpr.robot.nCable)]
    for i in range(len(length_cmd)):
        # esee_cdpr.checkpoint("cables moved to target lengths with fixed time.")
        tar_cl = length_cmd[i].tolist()
        cur_cl = esee_cdpr.cur_cable_length
        for j in range(esee_cdpr.robot.nCable):
            if tar_cl[j] != cur_cl[j]:
                cl_speed[j] = abs(tar_cl[j]-cur_cl[j]) / t_list[i]
        esee_cdpr.move_to_length(tar_cl, cl_speed)
        time.sleep(t_list[i])
        
    time.sleep(2)
    esee_cdpr.exit_all()