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


def cal_all_cl_speed(esee_cdpr: ESEE_CDPR_sys, cl_list, time_list):
    n_cmd = len(cl_list)
    nCable = len(cl_list[0])
    cl_speed_list = []
    start_cl = esee_cdpr.cur_cable_length
    time_to_first = 2.0
    first_cl_speed = [abs(cl_list[0][j]-start_cl[j])/time_to_first for j in range(nCable)]
    cl_speed_list.append(first_cl_speed)
    for i in range(n_cmd-1):
        dt = time_list[i]
        cl_speed = [abs(cl_list[i+1][j]-cl_list[i][j])/dt for j in range(nCable)]
        cl_speed_list.append(cl_speed)
    return cl_speed_list

if __name__ == '__main__':
    esee_cdpr = ESEE_CDPR_sys("models/robot_exp.pickle", motorPort="/dev/ttyUSB0")
    print("ESEE CDPR system initialized.")
    time.sleep(0.1)
    # esee_cdpr.exit_all()
    # exit(0)

    execute_cl_file = "trajectories/traj9_bear.pkl"
    with open(execute_cl_file, 'rb') as f:
        # Load the pick-and-place command list from the pickle file
        traj_data = pickle.load(f)
    
    cl_list = traj_data['cable_length_list']
    time_list = traj_data['time_stamp_list']
    starting_cl = cl_list[0]
    cl_speed_list = cal_all_cl_speed(esee_cdpr, cl_list, time_list)
    esee_cdpr.move_to_length(cl_list[0], cl_speed_list[0])
    time.sleep(2.0)
    esee_cdpr.checkpoint("Cables moved to starting lengths.")
    for i in range(len(cl_list)-1):
        tar_cl = cl_list[i].tolist()
        cl_speed = cl_speed_list[i]
        esee_cdpr.move_to_length(tar_cl, cl_speed)
        time.sleep(time_list[i]+0.01)

    time.sleep(2)
    esee_cdpr.exit_all()
    
    # esee_cdpr.move_to_cable_length(starting_cl)