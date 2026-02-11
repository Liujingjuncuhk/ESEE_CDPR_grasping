import numpy as np
import pyvista as pv
from utilities import *
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pickle
from pathlib import Path
import cv2
import os
from qpsolvers import solve_qp
import scipy.sparse as sp

class ESEE_CDPR:
    def __init__(self, robot_description_file: str):
        with open(robot_description_file, 'rb') as f:
            robot = pickle.load(f)
        self.vertices = robot['vertices']
        self.vertices_local = self.vertices.copy()
        self.tetrahedra = robot['tetrahedra']
        self.pp_idx = robot['pp_idx']
        self.pulley_location = robot['pulley_location']
        # ee_pos = np.array([[0,-125,0],[0,125,0]])*1e-3
        ee_pos = self.vertices_local[self.pp_idx]
        self.assign_ee_idx(ee_pos)
        # print minz and maxz of vertices
        # initial_translation = np.array([300-50, 600+75, 300])* 1e-3

        self.initial_translation = np.array([280, 380, 300])* 1e-3
        self.num_vertices = self.vertices.shape[0]
        self.num_tetrahedra = self.tetrahedra.shape[0]
        self.nCable = len(self.pp_idx)
        for i in range(self.num_vertices):
            x, y, z = self.vertices[i]
            self.vertices[i] = self.vertices[i] + self.initial_translation
        self.feedback_idx = []
        z_bar = 0.0015+ self.initial_translation[2]
        for i in range(self.num_vertices):
            if self.vertices[i][2] > z_bar:
                self.feedback_idx.append(i)
        self.n_feedback = len(self.feedback_idx)
        self.idxAll_2_idxFb = [-1 for _ in range(self.num_vertices)]
        for i in range(self.n_feedback):
            idx_all = self.feedback_idx[i]
            self.idxAll_2_idxFb[idx_all] = i
        self.N44 = np.eye(4) - 1/4*np.ones((4, 4))
        self.N22 = np.eye(2) - 1/2*np.ones((2, 2))
        self.N1212 = np.zeros((12, 12))
        for i in range(4):
            for j in range(3):
                for k in range(4):
                    if k==i:
                        self.N1212[3*i+j, 3*k+j] = 3.0/4.0
                    else:
                        self.N1212[3*i+j, 3*k+j] = -1.0/4.0
        self.Q0 = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            self.Q0[3*i:3*i+3, 0] = self.vertices[i]
        
        self.initial_cable_length = np.linalg.norm(self.vertices[self.pp_idx] - self.pulley_location, axis=1)
        self.vol_list = [0 for _ in range(self.num_tetrahedra)]
        for i in range(self.num_tetrahedra):
            self.vol_list[i] = cal_vol_tet(self.vertices[self.tetrahedra[i]])
        self.weight_list = self.vol_list.copy()
        self.add_material_properties()
        self.original_tet_sk = []
        for i in range(self.num_tetrahedra):
            cur_tet = np.zeros((4, 3))
            for j in range(4):
                idx = self.tetrahedra[i][j]
                cur_tet[j, :] = self.vertices[idx, :]
            cur_tet_sk = self.N44 @ cur_tet
            self.original_tet_sk.append(cur_tet_sk)
        self.original_cable_sk = []
        for i in range(self.nCable):
            cur_cable = np.zeros((2, 3))
            idx_c = self.pp_idx[i]
            cur_cable[0, :] = self.vertices[idx_c, :]
            cur_cable[1, :] = self.pulley_location[i, :]
            cur_cable_sk = self.N22 @ cur_cable
            self.original_cable_sk.append(cur_cable_sk)
        self.gravity_vec = np.zeros((3*self.num_vertices, 1))
        self.mass_mat = np.zeros((3*self.num_vertices, 3*self.num_vertices))
        self.W_mat = np.zeros((3*self.num_vertices, 3*self.num_vertices))
        for i in range(self.num_tetrahedra):
            mass_tet = self.weight_list[i] * self.density
            for j in range(4):
                idx = self.tetrahedra[i][j]
                self.gravity_vec[3*idx+2, 0] += mass_tet * -9.81 / 4.0
                for k in range(3):
                    self.mass_mat[3*idx+k, 3*idx+k] += mass_tet / 4.0
        for i in range(self.num_vertices):
            for j in range(3):
                self.W_mat[3*i+j, 3*i+j] = 1.0 / (self.mass_mat[3*i+j, 3*i+j])
        self.N66 = np.zeros((6, 6))
        for i in range(2):
            for j in range(3):
                for k in range(2):
                    if k==i:
                        self.N66[3*i+j, 3*k+j] = 1.0/2.0
                    else:
                        self.N66[3*i+j, 3*k+j] = -1.0/2.0
        self.weight_cable = max(self.weight_list) * 5
        self.weight_fb = max(self.weight_list)
        self.assemble_cg_matrices()
        self.srs_width = np.max(self.vertices[:,0]) - np.min(self.vertices[:,0])

# CG part
    def assemble_cg_matrices(self):
        self.matAcg = np.zeros((12*self.num_tetrahedra + 3*self.nCable, 3*self.num_vertices))
        self.matAcg_v = np.zeros((12*self.num_tetrahedra, 3*self.num_vertices))
        self.matAcg_fb = np.zeros((12*self.num_tetrahedra + 3*self.nCable + 3*self.n_feedback, 3*self.num_vertices))
        
        self.vecbcg = np.zeros((12*self.num_tetrahedra + 3*self.nCable, 1))
        self.vecb_fb = np.zeros((12*self.num_tetrahedra + 3*self.nCable + 3*self.n_feedback, 1))
        self.vecb_v = np.zeros((12*self.num_tetrahedra, 1))
        self.vecbcg_2add = np.zeros((12*self.num_tetrahedra + 3*self.nCable, 1))
        self.vecb2add_fb = np.zeros((12*self.num_tetrahedra + 3*self.nCable + 3*self.n_feedback, 1))
        self.unit_cable_vec = np.zeros((self.nCable, 3))
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            self.unit_cable_vec[i, :] = (self.vertices[idx_pp] - self.pulley_location[i] ) / np.linalg.norm(self.pulley_location[i] - self.vertices[idx_pp])
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            for j in range(4):
                idxj = tet[j]
                for k in range(4):
                    idxk = tet[k]
                    self.matAcg[12*i + 3*j:12*i + 3*j + 3, 3*idxk:3*idxk + 3] += self.N1212[3*j:3*j+3, 3*k:3*k+3]*self.weight_list[i]
                    self.matAcg_fb[12*i + 3*j:12*i + 3*j + 3, 3*idxk:3*idxk + 3] += self.N1212[3*j:3*j+3, 3*k:3*k+3]*self.weight_list[i]
                    self.matAcg_v[12*i + 3*j:12*i + 3*j + 3, 3*idxk:3*idxk + 3] += self.N1212[3*j:3*j+3, 3*k:3*k+3]*self.weight_list[i]
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            for k in range(3):
                self.matAcg[12*self.num_tetrahedra + 3*i + k, 3*idx_pp + k] = 1.0/2.0 * self.weight_cable
                self.matAcg_fb[12*self.num_tetrahedra + 3*i + k, 3*idx_pp + k] = 1.0/2.0 * self.weight_cable
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            self.vecbcg_2add[12*self.num_tetrahedra + 3*i:12*self.num_tetrahedra + 3*i + 3, 0] = 0.5 * self.pulley_location[i] * self.weight_cable
            self.vecb2add_fb[12*self.num_tetrahedra + 3*i:12*self.num_tetrahedra + 3*i + 3, 0] = 0.5 * self.pulley_location[i] * self.weight_cable

        for i in range(self.n_feedback):
            idx_all = self.feedback_idx[i]
            self.matAcg_fb[12*self.num_tetrahedra + 3*self.nCable + 3*i:12*self.num_tetrahedra + 3*self.nCable + 3*i + 3, 3*idx_all:3*idx_all + 3] = np.eye(3)*self.weight_fb

        self.matATAcg = self.matAcg.T @ self.matAcg
        self.matATA_fb = self.matAcg_fb.T @ self.matAcg_fb
        
        self.matATAcg_inv = np.linalg.pinv(self.matATAcg)
        self.matATA_fb_inv = np.linalg.pinv(self.matATA_fb)
        self.matATAv_inv = np.linalg.pinv(self.matAcg_v.T @ self.matAcg_v)
        self.matATA_cg_inv_AT = self.matATAcg_inv @ self.matAcg.T
        self.matATA_fb_inv_AT = self.matATA_fb_inv @ self.matAcg_fb.T
        self.matATAv_inv_AT = self.matATAv_inv @ self.matAcg_v.T
        # set as sparse arrays
        self.matATA_cg_inv_AT = sp.csr_matrix(self.matATA_cg_inv_AT)
        self.matATA_fb_inv_AT = sp.csr_matrix(self.matATA_fb_inv_AT)
        self.matATAv_inv_AT = sp.csr_matrix(self.matATAv_inv_AT)

    def assemble_bveccg(self, R_list_tet, R_list_cable, target_cable_length):
        """
        Assemble the b vector for the CG method.
        """
        self.vecbcg.fill(0)
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            q0 = np.zeros((12, 1))
            for j in range(4):
                idx = tet[j]
                q0[3*j:3*j+3, 0] = self.vertices[idx, :]
            tar_sk = R_list_tet[i] @self.N1212 @  q0 *self.weight_list[i]
            for j in range(4):
                idx = tet[j]
                self.vecbcg[12*i + 3*j:12*i + 3*j + 3, 0] += tar_sk[3*j:3*j+3, 0]
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            unit_vec = (self.vertices[idx_pp] - self.pulley_location[i]) / np.linalg.norm(self.pulley_location[i] - self.vertices[idx_pp])
            q0 = np.zeros((6, 1))  
            
            q0[0:3, 0] = self.pulley_location[i] + target_cable_length[i] * unit_vec
            q0[3:6, 0] = self.pulley_location[i]
            tar_sk = R_list_cable[i] @ self.N66 @ q0 * self.weight_cable
            for k in range(3):
                self.vecbcg[12*self.num_tetrahedra + 3*i + k, 0] += tar_sk[k, 0]
        self.vecbcg += self.vecbcg_2add

    def assemble_bveccg_fb(self, R_list_tet, R_list_cable, target_cable_length, fb_poses):
        self.vecb_fb.fill(0)
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            q0 = np.zeros((12, 1))
            for j in range(4):
                idx = tet[j]
                q0[3*j:3*j+3, 0] = self.vertices[idx, :]
            tar_sk = R_list_tet[i] @self.N1212 @  q0 *self.weight_list[i]
            for j in range(4):
                idx = tet[j]
                self.vecb_fb[12*i + 3*j:12*i + 3*j + 3, 0] += tar_sk[3*j:3*j+3, 0]
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            unit_vec = (self.vertices[idx_pp] - self.pulley_location[i]) / np.linalg.norm(self.pulley_location[i] - self.vertices[idx_pp])
            q0 = np.zeros((6, 1))  
            
            q0[0:3, 0] = self.pulley_location[i] + target_cable_length[i] * unit_vec
            q0[3:6, 0] = self.pulley_location[i]
            tar_sk = R_list_cable[i] @ self.N66 @ q0 * self.weight_cable
            for k in range(3):
                self.vecb_fb[12*self.num_tetrahedra + 3*i + k, 0] += tar_sk[k, 0]
        for i in range(self.n_feedback):
            self.vecb_fb[12*self.num_tetrahedra + 3*self.nCable + 3*i:12*self.num_tetrahedra + 3*self.nCable + 3*i + 3, 0] = fb_poses[i] * self.weight_fb
        self.vecb_fb += self.vecb2add_fb

    def assemble_bveccg_v(self, R_list_tet, fixed_vertices_idx, fixed_vertices_pos):
        self.vecb_v.fill(0)
        nfixed = len(fixed_vertices_idx)
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            q0 = np.zeros((12, 1))
            for j in range(4):
                idx = tet[j]
                idxinfixed = 0
                for k in range(nfixed):
                    if idx == fixed_vertices_idx[k]:
                        q0[3*j:3*j+3, 0] = fixed_vertices_pos[k]
                        idxinfixed = 1
                if idxinfixed ==0:
                    q0[3*j:3*j+3, 0] = self.vertices[idx, :]
            tar_sk = R_list_tet[i] @self.N1212 @  q0 *self.weight_list[i]
            for j in range(4):
                idx = tet[j]
                self.vecb_v[12*i + 3*j:12*i + 3*j + 3, 0] += tar_sk[3*j:3*j+3, 0]
        # for i, idx in enumerate(fixed_vertices_idx):
        #     self.vecb_v[12*self.num_tetrahedra + 3*i:12*self.num_tetrahedra + 3*i + 3, 0] = fixed_vertices_pos[i]
        

    def deform_cg(self, target_cable_length, starting_Q):
        """
        Deform the robot based on the target cable length.
        This function is a placeholder and should be implemented based on the specific requirements.
        """
        # Implement the deformation logic here
        
        Q = starting_Q.copy()
        Q_last = starting_Q.copy()
        tol = 1e-5
        max_iter = 1000
        for i in range(max_iter):
            R_list_tet = self.cal_rotation_fkLength(Q)
            R_list_cable = self.cal_rotation_cable(Q)  # Assuming similar rotation for cables
            self.assemble_bveccg(R_list_tet, R_list_cable, target_cable_length)
            Atb = self.matAcg.T @ self.vecbcg
            Q = self.matATAcg_inv @ Atb
            diff = np.linalg.norm(Q - Q_last)
            print(f"Iteration {i}, diff: {diff}")
            if diff < tol:
                print(f"Converged in {i} iterations.")
                break
            Q_last = Q.copy()
        verts = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            verts[i, :] = Q[3*i:3*i+3, 0]
        print("target cable length: ", target_cable_length)
        print("final cable length: ", self.get_cable_length(verts))
        return verts, Q

    def fixed_point_deform_cg(self, fixed_vertices_idx, fixed_vertices_pos, starting_verts):
        tar_EE_pos_ave = np.mean(fixed_vertices_pos, axis=0)
        tar_EE_pos_ave = tar_EE_pos_ave / len(self.ee_idx)
        ave_verts = np.mean(starting_verts, axis=0)
        start_vert_centered = starting_verts - ave_verts
        starting_verts = start_vert_centered + tar_EE_pos_ave
        Q = self.vertices_to_Q(starting_verts)
        Q_last = Q.copy()
        tol = 1e-5
        max_iter = 1000
        for i in range(max_iter):
            R_list_tet = self.cal_rotation_fkLength(Q)
            self.assemble_bveccg_v(R_list_tet, fixed_vertices_idx, fixed_vertices_pos)
            Q = self.matATAv_inv_AT @ self.vecb_v
            diff = np.linalg.norm(Q - Q_last)
            print(f"Iteration {i}, diff: {diff}")
            if diff < tol:
                print(f"Converged in {i} iterations.")
                break
            Q_last = Q.copy()
        verts = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            verts[i, :] = Q[3*i:3*i+3, 0]
        return verts, Q

    def feedback_cg(self, target_cable_length, starting_Q, fb_pointcloud):
        Q = starting_Q.copy()
        Q_last = starting_Q.copy()
        tol = 1e-5
        max_iter = 1000
        fb_poses = np.zeros((self.n_feedback, 3))
        for i in range(max_iter):
            cur_vert = self.Q_to_vertices(Q)
            feedback_verts = self.get_feedback_vertices(cur_vert)
            distances, indices = find_closest_points_sklearn(feedback_verts, fb_pointcloud)
            fb_poses = fb_pointcloud[indices]
            R_list_tet = self.cal_rotation_fkLength(Q)
            R_list_cable = self.cal_rotation_cable(Q)  # Assuming similar rotation for cables
            cur_cl = self.get_cable_length( self.Q_to_vertices(Q))
            self.assemble_bveccg_fb(R_list_tet, R_list_cable, cur_cl, fb_poses)
            Atb = self.matAcg_fb.T @ self.vecb_fb
            Q = self.matATA_fb_inv @ Atb
            diff = np.linalg.norm(Q - Q_last)
            print(f"Iteration {i}, diff: {diff}")
            if diff < tol:
                print(f"Converged in {i} iterations.")
                break
            Q_last = Q.copy()
        verts = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            verts[i, :] = Q[3*i:3*i+3, 0]
        print("target cable length: ", target_cable_length)
        print("final cable length: ", self.get_cable_length(verts))
        return Q

# Jacobian part
    def cal_jacobian_cg(self, Q):
        R_list_cable = self.cal_rotation_cable(Q)
        vecbv = np.zeros((12*self.num_tetrahedra + 3*self.nCable, 1))
        H_c = np.zeros((12*self.num_tetrahedra + 3*self.nCable, self.nCable))
        unit_cable_vec = np.zeros((self.nCable, 3)) 
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            unit_cable_vec[i, :] = (self.vertices[idx_pp] - self.pulley_location[i]) / np.linalg.norm(self.pulley_location[i] - self.vertices[idx_pp])
        for i in range(self.nCable):
            R = R_list_cable[i]
            unit_vec = unit_cable_vec[i, :]
            for j in range(3):
                H_c[12*self.num_tetrahedra + 3*i + j, i] = 0.5 * R[0:3, 0:3].dot(unit_vec)[j] * self.weight_cable
        Jac = self.matATA_cg_inv_AT @ H_c
        # print("Jac cg shape: ", Jac.shape)
        return Jac.T
         
    def cal_jacobian_fklength(self, Q):
        """
        Calculate the Jacobian for the FK length.
        This function is a placeholder and should be implemented based on the specific requirements.
        """
        
        dl = 1e-3 # small perturbation for numerical differentiation
        cur_length = self.get_cable_length_Q(Q)
        Jac = np.zeros((self.nCable, 3*self.num_vertices))
        starting_vertices = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            starting_vertices[i, :] = Q[3*i:3*i+3].reshape((3,))
        for i in range(self.nCable):
            tar_length_minus = cur_length.copy()
            tar_length_plus = cur_length.copy()
            tar_length_minus[i] = tar_length_minus[i] - dl
            tar_length_plus[i] = tar_length_plus[i] + dl
            Q_list, vert_length = self.FKD_time(tar_length_minus, 0.2, starting_vertices)
            Q_minus = Q_list[-1]
            Q_list, vert_length = self.FKD_time(tar_length_plus, 0.2, starting_vertices)
            Q_plus = Q_list[-1]
            dq = (Q_plus - Q_minus) / (2 * dl)
            Jac[i, :] = dq.flatten()
        return Jac

    def test_jacobian(self, target_ee_pos, Q):
        """
        Test the Jacobian calculation by comparing the numerical and analytical Jacobians.
        """
        def get_diff(Q):
            diff = 0
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                diff += np.linalg.norm(Q[3*idx:3*idx+3] - target_ee_pos[i])**2
            return diff
        cur_length = self.get_cable_length_Q(Q)
        Jac_cg = self.cal_jacobian_cg(Q)
        Jac_cg_this = np.zeros((self.nCable, 1))
        for i in range(len(self.ee_idx)):
            idx = self.ee_idx[i]
            for j in range(self.nCable):
                for k in range(3):
                    Jac_cg_this[j, 0] += Jac_cg[j, 3*idx + k] * (Q[3*idx + k] - target_ee_pos[i][k])
        cur_diff = get_diff(Q)
        dl = 1e-3
        Jac_fkd = np.zeros((self.nCable, 1))
        starting_vertices = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            starting_vertices[i, :] = Q[3*i:3*i+3].reshape((3,))
        for i in range(self.nCable):
            tar_length_minus = cur_length.copy()
            tar_length_plus = cur_length.copy()
            tar_length_minus[i] = tar_length_minus[i] - dl
            tar_length_plus[i] = tar_length_plus[i] + dl
            Q_list, vert_length = self.FKD_time(tar_length_minus, 0.2, starting_vertices)
            Q_minus = Q_list[-1]
            Q_list, vert_length = self.FKD_time(tar_length_plus, 0.2, starting_vertices)
            Q_plus = Q_list[-1]
            diff_minus = get_diff(Q_minus)
            diff_plus = get_diff(Q_plus)
            Jac_fkd[i, 0] = (diff_plus - diff_minus) / (2 * dl)
            print("cur_diff: ", cur_diff, "diff_minus: ", diff_minus, "diff_plus: ", diff_plus)
        return Jac_cg_this, Jac_fkd
        
    def add_material_properties(self):
        self.Youngs_modulus = 4.2e6
        self.Poisson_ratio = 0.4
        self.density = 800
        self.Bmat_list = []
        self.stiffness_matrix_list = []
        E = self.Youngs_modulus
        nu = self.Poisson_ratio
        # Dmat is the material stiffness matrix, 12x12
        l = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        self.Dmat = np.array([[l + 2 * mu, l, l, 0., 0., 0.],[l , l+ 2 * mu, l, 0., 0., 0.],[l , l, l+ 2 * mu, 0., 0., 0.],[0, 0, 0, mu, 0, 0],[0, 0, 0, 0, mu, 0],[0, 0, 0, 0, 0, mu]])
        for i in range(self.num_tetrahedra):
            Bmat = np.zeros((6, 12))
            one_over_6_vol = 1.0 / (6.0 * self.weight_list[i])
            tet = self.tetrahedra[i]
            x1 = self.vertices[tet[0], 0]
            x2 = self.vertices[tet[1], 0]
            x3 = self.vertices[tet[2], 0]
            x4 = self.vertices[tet[3], 0]
            y1 = self.vertices[tet[0], 1]
            y2 = self.vertices[tet[1], 1]
            y3 = self.vertices[tet[2], 1]
            y4 = self.vertices[tet[3], 1]
            z1 = self.vertices[tet[0], 2]
            z2 = self.vertices[tet[1], 2]
            z3 = self.vertices[tet[2], 2]
            z4 = self.vertices[tet[3], 2]
            b1 = (y2 * (z3 - z4) + y3 * (z4 - z2) + y4 * (z2 - z3)) * one_over_6_vol
            b2 = (y1 * (z4 - z3) + y3 * (z1 - z4) + y4 * (z3 - z1)) * one_over_6_vol
            b3 = (y1 * (z2 - z4) + y2 * (z4 - z1) + y4 * (z1 - z2)) * one_over_6_vol
            b4 = (y1 * (z3 - z2) + y2 * (z1 - z3) + y3 * (z2 - z1)) * one_over_6_vol
            c1 = (z2 * (x3 - x4) + z3 * (x4 - x2) + z4 * (x2 - x3)) * one_over_6_vol
            c2 = (z1 * (x4 - x3) + z3 * (x1 - x4) + z4 * (x3 - x1)) * one_over_6_vol
            c3 = (z1 * (x2 - x4) + z2 * (x4 - x1) + z4 * (x1 - x2)) * one_over_6_vol
            c4 = (z1 * (x3 - x2) + z2 * (x1 - x3) + z3 * (x2 - x1)) * one_over_6_vol
            d1 = (x2 * (y3 - y4) + x3 * (y4 - y2) + x4 * (y2 - y3)) * one_over_6_vol
            d2 = (x1 * (y4 - y3) + x3 * (y1 - y4) + x4 * (y3 - y1)) * one_over_6_vol
            d3 = (x1 * (y2 - y4) + x2 * (y4 - y1) + x4 * (y1 - y2)) * one_over_6_vol
            d4 = (x1 * (y3 - y2) + x2 * (y1 - y3) + x3 * (y2 - y1)) * one_over_6_vol
            Bmat = np.array([[b1, 0, 0, b2, 0, 0, b3, 0, 0, b4, 0, 0],
                             [0, c1, 0, 0, c2, 0, 0, c3, 0, 0, c4, 0], 
                             [0, 0, d1, 0, 0, d2, 0, 0, d3, 0, 0, d4],
                             [c1, b1, 0, c2, b2, 0, c3, b3, 0, c4, b4, 0],
                             [0, d1, c1, 0, d2, c2, 0, d3, c3, 0, d4, c4],
                             [d1, 0, b1, d2, 0, b2, d3, 0, b3, d4, 0, b4]])
            self.Bmat_list.append(Bmat)
            self.stiffness_matrix_list.append(np.dot(np.dot(Bmat.T, self.Dmat), Bmat) * self.vol_list[i])

    def assemble_K(self, Ke_list):
        K = np.zeros((3*self.num_vertices, 3*self.num_vertices))
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            for j in range(4):
                idxj = tet[j]
                for k in range(4):
                    idxk = tet[k]
                    K[3*idxj:3*idxj+3, 3*idxk:3*idxk+3] += Ke_list[i][3*j:3*j+3, 3*k:3*k+3]
        return K

    def assemble_f0(self, Ke0_list):
        f0 = np.zeros((3*self.num_vertices, 1))
        q0e = np.zeros((12, 1))
        for i in range(self.num_tetrahedra):
            q0e = np.zeros((12, 1))
            for j in range(4):
                idx = self.tetrahedra[i][j]
                q0e[3*j:3*j+3, 0] = self.vertices[idx,:]
            f0e = Ke0_list[i] @ q0e
            for j in range(4):
                idx = self.tetrahedra[i][j]
                f0[3*idx:3*idx+3, 0] += f0e[3*j:3*j+3, 0]
        return f0

    def cal_rotation_fkLength(self, Q):
        R_list = [np.zeros((12, 12)) for _ in range(self.num_tetrahedra + self.nCable)]
        for i in range(self.num_tetrahedra):
            cur_tet = np.zeros((4, 3))
            for j in range(4):
                idx = self.tetrahedra[i][j]
                cur_tet[j, :] = Q[3*idx:3*idx+3].reshape((3,))
            cur_tet_sk = self.N44 @ cur_tet
            u, s, vh = np.linalg.svd(cur_tet_sk.T @ self.original_tet_sk[i])
            R_this = u @ vh
            for j in range(4):
                R_list[i][3*j:3*j+3, 3*j:3*j+3] = R_this
        return R_list

    def cal_rotation_cable(self, Q):
        R_list = [np.zeros((6, 6)) for _ in range(self.nCable)]
        for i in range(self.nCable):
            cur_cable = np.zeros((2, 3))
            
            idx = self.pp_idx[i]
            cur_cable[0, :] = Q[3*idx:3*idx+3].reshape((3,))
            cur_cable[1, :] = self.pulley_location[i, :]
            cur_cable_sk = self.N22 @ cur_cable
            u, s, vh = np.linalg.svd(cur_cable_sk.T @ self.original_cable_sk[i])
            R_this = u @ vh
            for j in range(2):
                R_list[i][3*j:3*j+3, 3*j:3*j+3] = R_this
        return R_list

    def cal_Ke_lists(self, R_list_1212):
        Ke_list = [np.zeros((12, 12)) for _ in range(self.num_tetrahedra)]
        Ke0_list = [np.zeros((12, 12)) for _ in range(self.num_tetrahedra)]
        for i in range(self.num_tetrahedra):
            Ke_list[i] = R_list_1212[i] @ self.stiffness_matrix_list[i] @ R_list_1212[i].T @ self.N1212
            Ke0_list[i] = R_list_1212[i] @ self.stiffness_matrix_list[i] @ self.N1212
        return Ke_list, Ke0_list

    def FKD_static(self, target_cable_length, starting_vertices):
        Q_a = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q_a[3*i:3*i+3, 0] = starting_vertices[i]
        Q_ad = np.zeros((3*self.num_vertices, 1))
        Q_a_last = Q_a.copy()
        total_time = 1.0
        h = 0.01
        t_a = 0.0
        phi_Qfree = np.zeros((self.nCable, 1))
        H_free = np.zeros((self.nCable, 3*self.num_vertices))
        Q_list = [Q_a.copy()]
        while t_a < total_time:
            Q_a_last = Q_a.copy()
            R_list_1212 = self.cal_rotation_fkLength(Q_a)
            Ke_list, Ke0_list = self.cal_Ke_lists(R_list_1212)
            K_mat = self.assemble_K(Ke_list)
            f0 = self.assemble_f0(Ke0_list)
            A_mat = (1.0/h)*self.mass_mat + h * K_mat 
            A_inv = np.linalg.inv(A_mat)
            b_vec = -K_mat @ (Q_a + h * Q_ad) + f0 + self.gravity_vec
            dv_free = A_inv @ b_vec
            dv_free.reshape((3*self.num_vertices, 1))
            Q_free = Q_a + h * Q_ad + h * dv_free
            for i in range(self.nCable):
                idx_pp = self.pp_idx[i]
                unit_vec = (self.pulley_location[i,:] - Q_free[3*idx_pp:(3*idx_pp+3)].reshape((3,)))
                unit_vec = unit_vec / np.linalg.norm(unit_vec)
                # print("unit_vec: ", unit_vec)
                phi_Qfree[i] = target_cable_length[i] - np.linalg.norm(self.pulley_location[i]-Q_free[3*idx_pp:3*idx_pp+3].reshape((3,)))
                H_free[i, 3*idx_pp:3*idx_pp+3] = unit_vec
            lcp_Mmat = h * H_free @ A_inv @ H_free.T
            # check if lcp_Mmat is PD
            M_is_PD = np.all(np.linalg.eigvals(lcp_Mmat) > 0)
            lcp_q = phi_Qfree.reshape((self.nCable,))
            # lcp_sol = qe.optimize.lcp_lemke(lcp_Mmat, lcp_q)
            # if not lcp_sol.success:
            #     print("lcp failed: ")
            #     break
            # cable_tension = lcp_sol.z
            cable_tension = projected_gauss_seidel_lcp(lcp_Mmat, phi_Qfree)
            # cable_tension = solve_qp(lcp_Mmat, phi_Qfree, -lcp_Mmat, phi_Qfree, lb = np.zeros((self.nCable,)), solver = 'cvxopt')
            # print("cur time: ", t_a, "cable_tension: ", cable_tension, "lcp_q: ", lcp_q.flatten(), "M_is_PD: ", M_is_PD)
            cable_tension.reshape((self.nCable, 1))
            # print("cur time: ", t_a, "cable_tension: ", cable_tension.flatten())
            dv_cor = A_inv @ (H_free.T @ cable_tension).reshape((3*self.num_vertices, 1))
            dv = dv_free + dv_cor
            Q_ad = Q_ad + dv
            Q_a = Q_a + h * Q_ad
            t_a += h
            Q_list.append(Q_a.copy())
            if np.linalg.norm(Q_a - Q_a_last)/self.num_vertices < 1e-4:
                break
        vert_length = self.vertices.copy()
        for i in range(self.num_vertices):
            vert_length[i] = Q_a[3*i:3*i+3].reshape((3,))
        return Q_list, vert_length, cable_tension.flatten(), R_list_1212

    def FKD_static_fixedEE(self, target_EE_pos, starting_vertices):
        tar_EE_pos_ave = np.mean(target_EE_pos, axis=0)
        tar_EE_pos_ave = tar_EE_pos_ave / len(self.ee_idx)
        ave_verts = np.mean(starting_vertices, axis=0)
        start_vert_centered = starting_vertices - ave_verts
        starting_vertices = start_vert_centered + tar_EE_pos_ave
        target_cable_length = self.get_cable_length(starting_vertices)
        Q_a = self.vertices_to_Q(starting_vertices)
        for i in range(len(self.ee_idx)):
            idx = self.ee_idx[i]
            Q_a[3*idx:3*idx+3, 0] = target_EE_pos[i]
        Q_ad = np.zeros((3*self.num_vertices, 1))
        Q_a_last = Q_a.copy()
        total_time = 5.0
        h = 0.01
        t_a = 0.0
        phi_Qfree = np.zeros((self.nCable, 1))
        H_free = np.zeros((self.nCable, 3*self.num_vertices))
        Q_list = [Q_a.copy()]
        W_mat_this = self.W_mat.copy()
        for i in range(len(self.ee_idx)):
            idx = self.ee_idx[i]
            W_mat_this[3*idx:3*idx+3, 3*idx:3*idx+3] = np.zeros((3,3))
        while t_a < total_time:
            Q_a_last = Q_a.copy()
            R_list_1212 = self.cal_rotation_fkLength(Q_a)
            Ke_list, Ke0_list = self.cal_Ke_lists(R_list_1212)
            K_mat = self.assemble_K(Ke_list)
            f0 = self.assemble_f0(Ke0_list)
            A_mat = (1.0/h)*np.eye(3*self.num_vertices) + h *W_mat_this @ K_mat
            A_inv = np.linalg.inv(A_mat)
            b_vec = W_mat_this @ (-K_mat @ (Q_a + h * Q_ad) + f0 + self.gravity_vec)
            dv = A_inv @ b_vec
            Q_ad = Q_ad + dv
            Q_a = Q_a + h * Q_ad
            t_a += h
            Q_list.append(Q_a.copy())
            if np.linalg.norm(Q_a - Q_a_last)/self.num_vertices < 1e-4:
                break
        vert_length = self.vertices.copy()
        for i in range(self.num_vertices):
            vert_length[i] = Q_a[3*i:3*i+3].reshape((3,))
        return Q_list, vert_length

    def FKD_static_force(self, cable_force, starting_vertices):
        Q_a = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q_a[3*i:3*i+3, 0] = starting_vertices[i]
        Q_ad = np.zeros((3*self.num_vertices, 1))
        Q_a_last = Q_a.copy()
        total_time = 5.0
        h = 0.0001
        t_a = 0.0
        phi_Qfree = np.zeros((self.nCable, 1))
        H_a = np.zeros((self.nCable, 3*self.num_vertices))
        Q_list = [Q_a.copy()]
        num_under_thres = 0
        while t_a < total_time:
            Q_a_last = Q_a.copy()
            R_list_1212 = self.cal_rotation_fkLength(Q_a)
            Ke_list, Ke0_list = self.cal_Ke_lists(R_list_1212)
            K_mat = self.assemble_K(Ke_list)
            f0 = self.assemble_f0(Ke0_list)
            A_mat = (1.0/h)*self.mass_mat + h * K_mat 
            A_inv = np.linalg.inv(A_mat)
            for i in range(self.nCable):
                idx_pp = self.pp_idx[i]
                unit_vec = (self.pulley_location[i,:] - Q_a[3*idx_pp:(3*idx_pp+3)].reshape((3,)))
                unit_vec = unit_vec / np.linalg.norm(unit_vec)
                # print("unit_vec: ", unit_vec)
                H_a[i, 3*idx_pp:3*idx_pp+3] = unit_vec
            b_vec = -K_mat @ (Q_a + h * Q_ad) + f0 + self.gravity_vec + H_a.T @ cable_force.reshape((self.nCable,1))
            dv = A_inv @ b_vec
            Q_ad = Q_ad + dv
            Q_a = Q_a + h * Q_ad
            t_a += h
            Q_list.append(Q_a.copy())
            diff = np.linalg.norm(Q_a - Q_a_last)/self.num_vertices
            print("time: ", t_a, " diff: ", diff)
            if diff < 1e-5:
                num_under_thres += 1
            if num_under_thres >= 5:
                break
        vert_length = self.Q_to_vertices(Q_a)
        return Q_list, vert_length

    def FKD_time(self, target_cable_length, total_time, starting_vertices):
        Q_a = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q_a[3*i:3*i+3, 0] = starting_vertices[i]
        Q_ad = np.zeros((3*self.num_vertices, 1))
        Q_a_last = Q_a.copy()
        t_a = 0.0
        h = 0.02
        phi_Qfree = np.zeros((self.nCable, 1))
        H_free = np.zeros((self.nCable, 3*self.num_vertices))
        Q_list = [Q_a.copy()]
        starting_cable_length = self.get_cable_length(starting_vertices)
        while t_a < total_time:
            tar_cable_length_this = starting_cable_length.copy()
            for i in range(self.nCable):
                tar_cable_length_this[i] = target_cable_length[i] * (t_a / total_time) + starting_cable_length[i] * (1 - t_a / total_time)
            Q_a_last = Q_a.copy()
            R_list_1212 = self.cal_rotation_fkLength(Q_a)
            Ke_list, Ke0_list = self.cal_Ke_lists(R_list_1212)
            K_mat = self.assemble_K(Ke_list)
            f0 = self.assemble_f0(Ke0_list)
            A_mat = (1.0/h)*self.mass_mat + h * K_mat 
            A_inv = np.linalg.inv(A_mat)
            b_vec = -K_mat @ (Q_a + h * Q_ad) + f0 + self.gravity_vec
            dv_free = A_inv @ b_vec
            dv_free.reshape((3*self.num_vertices, 1))
            Q_free = Q_a + h * Q_ad + h * dv_free
            for i in range(self.nCable):
                idx_pp = self.pp_idx[i]
                unit_vec = (self.pulley_location[i,:] - Q_free[3*idx_pp:(3*idx_pp+3)].reshape((3,)))
                unit_vec = unit_vec / np.linalg.norm(unit_vec)
                # print("unit_vec: ", unit_vec)
                phi_Qfree[i] = tar_cable_length_this[i] - np.linalg.norm(self.pulley_location[i]-Q_free[3*idx_pp:3*idx_pp+3].reshape((3,)))
                H_free[i, 3*idx_pp:3*idx_pp+3] = unit_vec
            lcp_Mmat = h * H_free @ A_inv @ H_free.T
            # check if lcp_Mmat is PD
            M_is_PD = np.all(np.linalg.eigvals(lcp_Mmat) > 0)
            lcp_q = phi_Qfree.reshape((self.nCable,))
            lcp_sol = qe.optimize.lcp_lemke(lcp_Mmat, lcp_q)
            if not lcp_sol.success:
                print("lcp failed: ")
                break
            cable_tension = lcp_sol.z
            # print("cur time: ", t_a, "cable_tension: ", cable_tension, "lcp_q: ", lcp_q.flatten(), "M_is_PD: ", M_is_PD)
            cable_tension.reshape((self.nCable, 1))
            dv_cor = A_inv @ (H_free.T @ cable_tension).reshape((3*self.num_vertices, 1))
            dv = dv_free + dv_cor
            Q_ad = Q_ad + dv
            Q_a = Q_a + h * Q_ad
            t_a += h
            Q_list.append(Q_a.copy())
        vert_length = self.vertices.copy()
        for i in range(self.num_vertices):
            vert_length[i] = Q_a[3*i:3*i+3].reshape((3,))
        return Q_list, vert_length

    def FKD_sequence(self, target_cable_length_list, time_list, starting_vertices):
        time_diff_list = [time_list[0]]
        Q_list_all = []
        for i in range(1, len(time_list)):
            time_diff_list.append(time_list[i] - time_list[i-1])
        for tar_cable_length, time in zip(target_cable_length_list, time_diff_list):
            Q_list, verts = self.FKD_time(tar_cable_length, time, starting_vertices)
            starting_vertices = verts.copy()
            Q_list_all.extend(Q_list)
        return Q_list_all, verts

    def FKD_sequence_static(self, target_cable_length_list, starting_vertices):
        verts_all = []
        for tar_cable_length in target_cable_length_list:
            print("Target cable length: ", tar_cable_length)
            Q_list, verts, cable_tension, R_list_1212 = self.FKD_static(tar_cable_length, starting_vertices)
            starting_vertices = verts.copy()
            verts_all.append(verts)
        return verts_all

    def get_starting_vertices(self, target_pos_ee):
        pass

# workspace part
    def check_one_ws(self, mid_point, target_pos_ee, starting_vertices, tol = 1e-4):
        # target_pos_ee = mid_point + ee_shape
        vert, diff = self.shape_servoing_forws(target_pos_ee, starting_vertices)
        final_cable_length = self.get_cable_length(vert)
        if diff < tol:
            return True, final_cable_length, vert
        else:
            return False, final_cable_length, vert

    def generate_grid_IKD(self, xyzrange, step, ee_pickle_file):
        xs = np.arange(xyzrange[0][0], xyzrange[0][1], step[0])
        ys = np.arange(xyzrange[1][0], xyzrange[1][1], step[1])
        zs = np.arange(xyzrange[2][0], xyzrange[2][1], step[2])
        total_points = len(xs) * len(ys) * len(zs)
        with open(ee_pickle_file, 'rb') as f:
            ee_data = pickle.load(f)
        mid_pos_init = ee_data['mid_pos']
        # distance = ee_data['distance']
        ee_centered = ee_data['ee_centered']
        ee_shape_initial = ee_centered + mid_pos_init
        Q_list, vert_init = self.shape_servoing(ee_shape_initial, self.vertices.copy())
        vert_centered = vert_init - mid_pos_init
        starting_vertices = vert_init.copy()
        cable_length_list = []
        mid_point_list = []
        diff_list = []
        num_point = 1
        for x in xs:
            for y in ys:
                for z in zs:
                    mid_point = np.array([x, y, z])
                    mid_point_list.append(mid_point)
                    # starting_vertices = vert_centered + mid_point
                    ee_target = ee_centered + mid_point
                    # reachable, cable_length, vert = self.check_one_ws(mid_point, ee_target, starting_vertices, tol)
                    vert, diff = self.shape_servoing_forws(ee_target, starting_vertices)
                    cable_length = self.get_cable_length(vert)
                    diff_list.append(diff)
                    cable_length_list.append(cable_length)
                    
                    print(f"{num_point}/{total_points} Checked point: {mid_point}")
                    num_point += 1
        return mid_point_list, cable_length_list, diff_list

    # shape servoing part

    def update_pinch_ee(self, pinch_ee):
        # pinch_ee: 2 by 3 positions
        self.ee_idx = []
        for i in range(2):
            closest_idx = self.find_closest_vertex(pinch_ee[i])
            self.ee_idx.append(closest_idx)
        self.n_ee = 2

    def update_ee(self, ee_pos):
        # ee_pos: n_ee by 3 positions
        self.ee_idx = []
        for i in range(len(ee_pos)):
            closest_idx = self.find_closest_vertex(ee_pos[i])
            self.ee_idx.append(closest_idx)
        self.n_ee = len(ee_pos)
    
    def update_pinch_ee_w_pp(self, pinch_ee):
        # pinch_ee: 2 by 3 positions
        self.ee_idx = []
        for i in range(2):
            closest_idx = self.find_closest_vertex(pinch_ee[i])
            self.ee_idx.append(closest_idx)
        for i in range(self.nCable):
            self.ee_idx.append(self.pp_idx[i])
        self.n_ee = 2 + self.nCable

    def shape_servoing(self, target_pos_ee, starting_vertices):
        def get_diff(Q):
            diff = 0
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                diff_vec = Q[3*idx:3*idx+3].reshape((3,)) - target_pos_ee[i,:].reshape((3,))
                # print("diff_vec: ", diff_vec)
                diff += np.linalg.norm(diff_vec)**2
            return diff/2
        def get_jacobian(Q):
            Jac_all = self.cal_jacobian_cg(Q)
            # Jac_all_T = Jac_all.T
            Jac_this = np.zeros((self.nCable, 1))
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                for j in range(self.nCable):
                    for k in range(3):
                        Jac_this[j, 0] += Jac_all[j, 3*idx + k] * (Q[3*idx + k] - target_pos_ee[i][k])
            return Jac_this
        Q = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q[3*i:3*i+3, 0] = starting_vertices[i]
        Q_last = Q.copy()
        tol = 1e-4
        max_iter = 100
        dl = 1  # small perturbation for numerical differentiation
        Q_list_all = [Q]
        diff_last = 0.0
        num_under_tol = 0
        for i in range(max_iter):
            diff = get_diff(Q)
            jac = get_jacobian(Q)
            cur_length = self.get_cable_length_Q(Q)
            cmd_diff = [0 for _ in range(self.nCable)]
            cmd_length = cur_length.copy()
            max_jac = np.max(np.abs(jac))
            # dl = diff/max_jac*2
            for j in range(self.nCable):
                cmd_diff[j] = -dl * jac[j, 0]
            for j in range(self.nCable):
                cmd_length[j] += cmd_diff[j]
            # print(f"Iteration {i}, euler diff: {np.sqrt(diff)/2}, cmd_diff: {cmd_diff}, dl: {dl}")
            # Q_list, starting_vertices = self.FKD_time(cmd_length, 0.2, starting_vertices)
            Q_list, starting_vertices, cable_tension, R_list_1212 = self.FKD_static(cmd_length, starting_vertices)
            Q_list_all.extend(Q_list)
            Q = Q_list[-1]
            if diff < tol or np.linalg.norm(Q - Q_last)/self.num_vertices < 1e-6:
                # print(f"Converged in {i} iterations.")
                num_under_tol += 1
                if num_under_tol >= 5:
                    break
            Q_last = Q.copy()
            diff_last = diff
        print(f"Converged in {i} iterations. diff: {diff}, euler_diff: {np.sqrt(diff)/2}")
        return Q_list_all, starting_vertices

    def shape_servoing_forws(self, target_pos_ee, starting_vertices):
        def get_diff(Q):
            diff = 0
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                diff_vec = Q[3*idx:3*idx+3].reshape((3,)) - target_pos_ee[i,:].reshape((3,))
                # print("diff_vec: ", diff_vec)
                diff += np.linalg.norm(diff_vec)**2
            return diff/2
        def get_jacobian(Q):
            Jac_all = self.cal_jacobian_cg(Q)
            # Jac_all_T = Jac_all.T
            Jac_this = np.zeros((self.nCable, 1))
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                for j in range(self.nCable):
                    for k in range(3):
                        Jac_this[j, 0] += Jac_all[j, 3*idx + k] * (Q[3*idx + k] - target_pos_ee[i][k])
            return Jac_this
        Q = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q[3*i:3*i+3, 0] = starting_vertices[i]
        Q_last = Q.copy()
        tol = 1e-4
        max_iter = 20
        dl = 1  # small perturbation for numerical differentiation
        Q_list_all = [Q]
        diff_last = 0.0
        diff = get_diff(Q)
        undertol_count = 0
        for i in range(max_iter):
            diff_last = diff
            jac = get_jacobian(Q)
            cur_length = self.get_cable_length_Q(Q)
            cmd_diff = [0 for _ in range(self.nCable)]
            cmd_length = cur_length.copy()
            max_jac = np.max(np.abs(jac))
            # dl = diff/max_jac*2
            for j in range(self.nCable):
                cmd_diff[j] = -dl * jac[j, 0]
            for j in range(self.nCable):
                cmd_length[j] += cmd_diff[j]
            # print(f"Iteration {i}, euler diff: {np.sqrt(diff)/2}, cmd_diff: {cmd_diff}, dl: {dl}")
            # Q_list, starting_vertices = self.FKD_time(cmd_length, 0.2, starting_vertices)
            Q_list, starting_vertices, cable_tension, R_list_1212 = self.FKD_static(cmd_length, starting_vertices)
            Q_list_all.extend(Q_list)
            Q = Q_list[-1]
            diff = get_diff(Q)
            if diff < tol:
                undertol_count += 1
                if undertol_count >= 5:
                    break
            Q_last = Q.copy()
            
        print(f"Converged in {i} iterations. diff: {diff}, euler_diff: {np.sqrt(diff*2)/self.n_ee}")
        return starting_vertices, diff

    def ikd_pinch(self, middle_pos, distance, starting_vertices):
        target_pos_ee = np.zeros((2, 3))
        target_pos_ee[0, :] = middle_pos + np.array([0, -distance/2, 0])
        target_pos_ee[1, :] = middle_pos + np.array([0, distance/2, 0])
        Q_list_all, vert = self.shape_servoing(target_pos_ee, starting_vertices)
        return Q_list_all, vert, target_pos_ee
  
    def shape_servoing_sequence(self, target_pos_ee_list, starting_vertices):
        """
        Perform shape servoing for a sequence of target end-effector positions.
        """
        Q_list_all = []
        diff_idx = []
        cable_length_list = []
        n_waypoint = len(target_pos_ee_list)
        for idx_waypoint in range(n_waypoint):
            target_pos_ee = target_pos_ee_list[idx_waypoint]
            # Q_list, vert_length= self.FKD_static_fixedEE(target_pos_ee, starting_vertices)
            Q_list, starting_vertices = self.shape_servoing(target_pos_ee, starting_vertices)
            Q_list_all.extend(Q_list)
            cable_length_list.append(self.get_cable_length(starting_vertices))
            diff_idx.append(len(Q_list_all) - 1)
            diff = 0
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                diff_vec = starting_vertices[idx,:].reshape((3,)) - target_pos_ee[i,:].reshape((3,))
                # print("diff_vec: ", diff_vec)
                diff += 0.5 * np.linalg.norm(diff_vec)
            print("diff at waypoint ", idx_waypoint, "/ ", n_waypoint, ": ", diff)
        return Q_list_all, starting_vertices, diff_idx, cable_length_list

    def pinch_grasping_planning(self, start_pos, end_pos, pinch_distance, elevation_height, starting_vertices, n_waypoint = 5):
        waypoints = []
        start_pinch_pos_elevated = start_pos + np.array([0,0,elevation_height])
        end_pinch_pos_elevated = end_pos + np.array([0,0,elevation_height])
        waypoints.append(start_pos)
        waypoints.append(start_pinch_pos_elevated)
        for i in range(1, n_waypoint-1):
            alpha = i / (n_waypoint - 1)
            interm_pos = (1 - alpha) * start_pinch_pos_elevated + alpha * end_pinch_pos_elevated
            waypoints.append(interm_pos)
        waypoints.append(end_pinch_pos_elevated)
        waypoints.append(end_pos)
        pinch_ee_list = []
        cable_length_list = []
        vert_list = []
        # print("Planning waypoints: ", waypoints)
        for wp in waypoints:
            pinch_ee = self.get_pinch_pos(wp, pinch_distance)
            pinch_ee_list.append(pinch_ee)
            Q_list_all, vert, target_pos_ee = self.ikd_pinch(wp, pinch_distance, starting_vertices)
            starting_vertices = vert.copy()
            cable_length_list.append(self.get_cable_length(vert))
            vert_list.append(vert.copy())
            diff = 0
            for i in range(len(self.ee_idx)):
                idx = self.ee_idx[i]
                diff_vec = starting_vertices[idx,:].reshape((3,)) - target_pos_ee[i,:].reshape((3,))
                # print("diff_vec: ", diff_vec)
                diff += 0.5 * np.linalg.norm(diff_vec)
            print("diff at waypoint ", wp, ": ", diff)
        return vert_list, cable_length_list, pinch_ee_list

    def get_pinch_pos(self, mid_pos, pinch_distance):
        pinch_ee = np.array([
            mid_pos + np.array([0, -pinch_distance/2, 0]),
            mid_pos + np.array([0, pinch_distance/2, 0])
        ])
        return pinch_ee

    def shape_servoing_waypoints(self, waypoints, starting_vertices):
        pass

    def assign_ee_idx(self, ee_pos):
        ee_idx = [-1 for _ in range(len(ee_pos))]
        for i, ee in enumerate(ee_pos):
            minz = ee[2]-1e-3
            maxz = ee[2]+1e-3
            # find the closest vertex index that is not on edges and within the bounding box
            distances = np.linalg.norm(self.vertices_local - ee, axis=1)
            mask = (self.vertices_local[:,2] > minz) & (self.vertices_local[:,2] < maxz)
            distances[~mask] = np.inf
            ee_idx[i] = np.argmin(distances)
        self.ee_idx = ee_idx
        self.n_ee = len(ee_idx)

    def get_cable_length(self, vertices):
        """
        Calculate the cable length based on the current vertices.
        """
        cable_length = self.initial_cable_length.copy()
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            cable_length[i] = np.linalg.norm(self.pulley_location[i] - vertices[idx_pp])
        return cable_length

    def get_cable_length_Q(self, Q):
        """
        Calculate the cable length based on the current Q.
        """
        cable_length = self.initial_cable_length.copy()
        for i in range(self.nCable):
            idx_pp = self.pp_idx[i]
            cable_length[i] = np.linalg.norm(self.pulley_location[i] - Q[3*idx_pp:3*idx_pp+3].reshape((3,)))
        return cable_length

    def get_feedback_box(self, verts, margin=0.05):
        minx = np.min(verts[:,0])
        maxx = np.max(verts[:,0])
        miny = np.min(verts[:,1])
        maxy = np.max(verts[:,1])
        minz = np.min(verts[:,2])
        maxz = np.max(verts[:,2])
        minBox = np.array([minx - margin, miny - margin, minz - margin])
        maxBox = np.array([maxx + margin, maxy + margin, maxz + margin])
        return minBox, maxBox 

    def get_feedback_vertices(self, verts):
        # Implement the method to get feedback vertices based on verts
        feedback_verts = np.zeros((self.n_feedback, 3))
        for i in range(self.n_feedback):
            idx = self.feedback_idx[i]
            feedback_verts[i, :] = verts[idx, :]
        return feedback_verts

    def Q_to_vertices(self, Q):
        vertices = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            vertices[i, :] = Q[3*i:3*i+3].reshape((3,))
        return vertices
    
    def vertices_to_Q(self, vertices):
        Q = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q[3*i:3*i+3, 0] = vertices[i]
        return Q

    def find_closest_vertex(self, point):
        distances = np.linalg.norm(self.vertices_local - point, axis=1)
        closest_idx = np.argmin(distances)
        return closest_idx

    def get_ee_pos(self, vert):
        ee_pos = np.zeros((len(self.ee_idx), 3))
        for i in range(len(self.ee_idx)):
            idx = self.ee_idx[i]
            ee_pos[i, :] = vert[idx, :]
        return ee_pos

    def animate_sequence(self, Q_list, fps=24, outfilename="testSimulation.mp4"):
        plotter = pv.Plotter(off_screen=True)
        plotter.open_movie(outfilename, framerate=fps)
        nFigs = len(Q_list)
        for i in range(nFigs):
            verts = self.Q_to_vertices(Q_list[i])
            mesh = pv.PolyData(verts)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='lightblue', show_edges=True)
            # Add pullpoints
            pullpoints = verts[self.pp_idx]
            plotter.add_points(pullpoints, color='green', point_size=5, render_points_as_spheres=True)
            
            # Add pulley locations
            plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)

            # Add lines
            for j in range(self.nCable):
                plotter.add_lines(np.array([self.pulley_location[j], verts[self.pp_idx[j]]]), color='green')
            # Add end-effector points
            for j in range(len(self.ee_idx)):
                idx = self.ee_idx[j]
                plotter.add_points(verts[idx], color='red', point_size=10, render_points_as_spheres=True)
            
            plotter.show_grid()
            plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            plotter.write_frame()
            plotter.clear()

    def animate_IKD_singlepos(self, target_ee_pos, Q_list, fps=30, outfilename = "shape_servoing.mp4"):
        plotter = pv.Plotter(off_screen=True)
        plotter.open_movie(outfilename, framerate=fps)
        nFigs = len(Q_list)
        for i in range(nFigs):
            verts = self.Q_to_vertices(Q_list[i])
            mesh = pv.PolyData(verts)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='lightblue', show_edges=True)
            # Add pullpoints
            pullpoints = verts[self.pp_idx]
            plotter.add_points(pullpoints, color='green', point_size=5, render_points_as_spheres=True)
            
            # Add pulley locations
            plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)

            # Add lines
            for j in range(self.nCable):
                plotter.add_lines(np.array([self.pulley_location[j], verts[self.pp_idx[j]]]), color='green')
            # Add end-effector points
            for j in range(len(self.ee_idx)):
                idx = self.ee_idx[j]
                plotter.add_points(verts[idx], color='red', point_size=10, render_points_as_spheres=True)
                plotter.add_points(target_ee_pos[j], color='yellow', point_size=10, render_points_as_spheres=True)
            
            plotter.show_grid()
            plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            plotter.write_frame()
            plotter.clear()

    def animate_shape_servoing_sequence(self, target_ee_pos_list, Q_list, diff_idx, fps=30, outfilename = "shape_servoing_sequence.mp4"):

        n_frames = len(Q_list)
        plotter = pv.Plotter(off_screen=True)
        plotter.open_movie(outfilename, framerate=fps)
        frames = []
        ee_pos_idx = 0
        # plotter.open_movie("animation.mp4")
        for i in range(n_frames):
            # find the target end-effector positions for the current frame
            for j in range(len(diff_idx)-1):
                if i > diff_idx[j] and i < diff_idx[j+1]:
                    ee_pos_idx = j+1
                    break
            
            if ee_pos_idx >= len(target_ee_pos_list):
                target_ee_pos = target_ee_pos_list[-1]
            else:
                target_ee_pos = target_ee_pos_list[ee_pos_idx]
            plotter.clear()
            vert = self.vertices.copy()
            for j in range(self.num_vertices):
                vert[j] = Q_list[i][3*j:3*j+3].reshape((3,))
            mesh = pv.PolyData(vert)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='lightblue', show_edges=True)
            for j in range(self.nCable):
                plotter.add_lines(np.array([self.pulley_location[j], vert[self.pp_idx[j]]]), color='green')
            for j in range(len(self.ee_idx)):
                idx = self.ee_idx[j]
                plotter.add_points(vert[idx], color='red', point_size=10, render_points_as_spheres=True)
                plotter.add_points(target_ee_pos[j], color='yellow', point_size=10, render_points_as_spheres=True)
            plotter.show_grid()
            plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            frame = plotter.screenshot(return_img=True)
            frame_path = output_dir / f"frame_{i:03d}.png"
            # Convert RGB (PyVista output) to BGR (OpenCV format) and save
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(frame_path), frame_bgr)
            frames.append(frame_path)
        frame = cv2.imread(str(frames[0]))
        height, width, _ = frame.shape

        # Initialize OpenCV video writer
        output_video = filename
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec for MP4
        video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # Write frames to video
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            video_writer.write(frame)

        # Release the video writer
        video_writer.release()

        # Clean up temporary frame files
        for frame_path in frames:
            os.remove(frame_path)
        output_dir.rmdir()

        plotter.close()

    def save_shape_servoing_pics(self, target_ee_pos_list, Q_list,diff_idx, out_dir="./shape_servoing_pics"):
        nPic  = len(target_ee_pos_list)
        for i in range(nPic):
            if not os.path.exists(out_dir):
                os.makedirs(out_dir)
            
            print("Saving picture for waypoint ", i, " with target ee pos: ", waypoint)
            plotter = pv.Plotter(off_screen=True)
            vert = self.vertices.copy()
            for j in range(self.num_vertices):
                vert[j] = Q_list[diff_idx[i]][3*j:3*j+3].reshape((3,))
            mesh = pv.PolyData(vert)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='lightblue', show_edges=True)
            for j in range(self.nCable):
                plotter.add_lines(np.array([self.pulley_location[j], vert[self.pp_idx[j]]]), color='green')
            for j in range(len(self.ee_idx)):
                idx = self.ee_idx[j]
                plotter.add_points(vert[idx], color='red', point_size=10, render_points_as_spheres=True)
                plotter.add_points(waypoint[j], color='yellow', point_size=10, render_points_as_spheres=True)
            plotter.show_grid()
            plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            frame = plotter.screenshot(return_img=True)
            frame_path = os.path.join(out_dir, f"shape_servoing_{i:03d}.png")
            # Convert RGB (PyVista output) to BGR (OpenCV format) and save
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_path, frame_bgr)
            plotter.close()

    def save_pinch_grasping_sim_pics(self, target_ee_pos_list, vert_list, out_dir="./pinch_grasping_pics"):
        nPic  = len(target_ee_pos_list)
        assert nPic == len(vert_list)
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        for i in range(nPic):
            waypoint = target_ee_pos_list[i]
            print("Saving picture for waypoint ", i, " with target ee pos: ", waypoint)
            plotter = pv.Plotter(off_screen=True)
            vert = vert_list[i].copy()
            mesh = pv.PolyData(vert)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='lightblue', show_edges=True)
            for j in range(self.nCable):
                plotter.add_lines(np.array([self.pulley_location[j], vert[self.pp_idx[j]]]), color='green')
            for j in range(len(self.ee_idx)):
                idx = self.ee_idx[j]
                plotter.add_points(vert[idx], color='red', point_size=10, render_points_as_spheres=True)
                plotter.add_points(waypoint[j], color='yellow', point_size=10, render_points_as_spheres=True)
            plotter.show_grid()
            plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            frame = plotter.screenshot(return_img=True)
            frame_path = os.path.join(out_dir, f"pinch_grasping_{i:03d}.png")
            # Convert RGB (PyVista output) to BGR (OpenCV format) and save
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_path, frame_bgr)
            plotter.close()

    def visulize_mesh_w_tar_ee_pos(self, verts, tar_ee_pos):
        """
        Visualizes the robot using PyVista.
        """
        mesh = pv.PolyData(verts)
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='lightblue', show_edges=True, opacity=0.5)
        for j in range(self.nCable):
            plotter.add_lines(np.array([self.pulley_location[j], verts[self.pp_idx[j]]]), color='green', width=0.5)
        for j in range(len(self.ee_idx)):
            idx = self.ee_idx[j]
            plotter.add_points(verts[idx], color='red', point_size=10, render_points_as_spheres=True)
            plotter.add_points(tar_ee_pos[j], color='yellow', point_size=10, render_points_as_spheres=True)
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def save_shape_servoing_pics_paper(self, tar_ee_pos, Q_list, out_dir="./shape_servoing_pics_paper"):
        nPic  = len(Q_list)
        for i in range(nPic):
            if not os.path.exists(out_dir):
                os.makedirs(out_dir)
            plotter = pv.Plotter(off_screen=True)
            Q_this = Q_list[i]
            vert = self.Q_to_vertices(Q_this)
            mesh = pv.PolyData(vert)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='lightblue', show_edges=True, opacity=0.2)
            for j in range(self.nCable):
                plotter.add_lines(np.array([self.pulley_location[j], vert[self.pp_idx[j]]]), color='green',width=0.5)
            for j in range(len(self.ee_idx)):
                idx = self.ee_idx[j]
                plotter.add_points(vert[idx], color='red', point_size=10, render_points_as_spheres=True)
                plotter.add_points(tar_ee_pos[j], color='yellow', point_size=10, render_points_as_spheres=True)
            # plotter.show_grid()
            # plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            frame = plotter.screenshot(return_img=True)
            frame_path = os.path.join(out_dir, f"shape_servoing_{i:03d}.png")
            # Convert RGB (PyVista output) to BGR (OpenCV format) and save
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_path, frame_bgr)
            plotter.close()

    def visualize_mesh_w_initial(self, verts):
        """
        Visualizes the robot using PyVista.
        """
        mesh = pv.PolyData(verts)
        mesh_initial = pv.PolyData(self.vertices)
        mesh_initial.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='blue', show_edges=True, opacity=0.5)
        plotter.add_mesh(mesh_initial, color='lightgray', show_edges=True, opacity=0.5)
        
        # Add pullpoints
        pullpoints = verts[self.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # Add pulley locations
        plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)

        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([self.pulley_location[i], verts[self.pp_idx[i]]]), color='green')
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def visulize_3_meshes(self, verts_cg, verts_fkd):
        """
        Visualizes the robot using PyVista.
        """
        mesh_cg = pv.PolyData(verts_cg)
        mesh_fkd = pv.PolyData(verts_fkd)
        mesh_initial = pv.PolyData(self.vertices)
        mesh_initial.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        mesh_cg.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        mesh_fkd.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh_cg, color='blue', show_edges=True, opacity=0.5)
        plotter.add_mesh(mesh_initial, color='lightgray', show_edges=True, opacity=0.5)
        plotter.add_mesh(mesh_fkd, color='orange', show_edges=True, opacity=0.5)
        print("blue is CG, orange is FKD, gray is initial mesh")
        # Add pullpoints
        pullpoints = verts_fkd[self.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # Add pulley locations
        plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)

        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([self.pulley_location[i], verts_fkd[self.pp_idx[i]]]), color='green')
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def visulize_robot(self):
        """
        Visualizes the robot using PyVista.
        """
        mesh = pv.PolyData(self.vertices)
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='lightblue', show_edges=True)
        
        # Add pullpoints
        pullpoints = self.vertices[self.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # add feedback points
        for idx in self.feedback_idx:
            plotter.add_points(self.vertices[idx], color='yellow', point_size=10, render_points_as_spheres=True)

        # Add pulley locations
        plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)

        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([self.pulley_location[i], self.vertices[self.pp_idx[i]]]), color='green')
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def visualize_feedback_ball(self, verts, pts, tcl):
        """
        Visualizes the robot using PyVista.
        """
        mesh = pv.PolyData(verts)
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='blue', show_edges=True, opacity=0.5)
        
        # Add pullpoints
        pullpoints = verts[self.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # Add pulley locations
        plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)

        plotter.add_points(pts, color='yellow', point_size=8, render_points_as_spheres=True)
        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([self.pulley_location[i], verts[self.pp_idx[i]]]), color='green')

        # add a ball with radius equal to the cable length at each pulley
        # i = 0
        # sphere = pv.Sphere(radius=tcl[i], center=self.pulley_location[i])
        # plotter.add_mesh(sphere, color='orange', opacity=1)
        # plotter.add_lines(np.array([self.pulley_location[i], verts[self.pp_idx[i]]]), color='red')

        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def visulize_mesh_w_feedback(self, verts, feedback_pts):
        # verts = self.robot.Q_to_vertices(Q)
        mesh = pv.PolyData(verts)
        
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='blue', show_edges=True, opacity=0.5)
        
        # Add pullpoints
        pullpoints = verts[self.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # Add pulley locations
        plotter.add_points(self.pulley_location, color='green', point_size=10, render_points_as_spheres=True)
        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([self.pulley_location[i], verts[self.pp_idx[i]]]), color='green')
        
        # Add feedback points
        plotter.add_points(feedback_pts, color='yellow', point_size=8, render_points_as_spheres=True)
        
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def visulize_meshOnly(self,verts):
        mesh = pv.PolyData(verts)
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='lightblue', show_edges=True)
        pullpoints = verts[self.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def visulize_mesh(self,verts):
        verts = verts*1e3
        mesh = pv.PolyData(verts)

        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='lightblue', show_edges=True)
        pullpoints = verts[self.pp_idx]
        plotter.add_points(pullpoints, color='green', point_size=10, render_points_as_spheres=True)
        # Add pulley locations
        pulley_location = self.pulley_location*1e3
        plotter.add_points(pulley_location, color='green', point_size=10, render_points_as_spheres=True)
        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([pulley_location[i], verts[self.pp_idx[i]]]), color='green')
        # Add end-effector points
        plotter.add_points(verts[self.ee_idx], color='red', point_size=10, render_points_as_spheres=True)
        plotter.show_grid()
        # plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

if __name__ == "__main__":
    robot_description_file = 'models/robot_grasping.pickle'
    robot = ESEE_CDPR(robot_description_file)
    
    robot.pinch_grasping_planning(np.array([0.35, 0.38, 0.1]))
    # robot.visulize_mesh(robot.vertices)
    icl = robot.get_cable_length(robot.vertices)
    tcl = [icl[0]-0.06, icl[1]-0.06, icl[2]-0.06, icl[3]-0.06, icl[4], icl[5], icl[6], icl[7]]
    Q_list, vert_length, cable_tension, R_list_1212 = robot.FKD_static(tcl, robot.vertices)
    robot.visulize_mesh(vert_length)
    exit(0)
    # print middle point and distance between two ee
    # middle_pos = np.mean(vert_length[robot.ee_idx], axis=0)
    # distance = np.linalg.norm(vert_length[robot.ee_idx[0]] - vert_length[robot.ee_idx[1]])
    # print("Middle position of end-effectors: ", middle_pos)
    # print("Distance between two end-effectors: ", distance)
    # robot.visulize_mesh(vert_length)
    middle_pos = np.array([0.27, 0.38, 0.03])
    Q_list_all, vert, target_pos_ee = robot.ikd_pinch(middle_pos, 0.00, vert_length)
    robot.visulize_mesh_w_tar_ee_pos(vert, target_pos_ee)
    robot.animate_sequence(Q_list_all, fps=30, outfilename="ikd_pinch_grasping.mp4")