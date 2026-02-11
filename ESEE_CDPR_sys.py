from ESEE_CDPR import *
from SM45BL_driver import SM45BL_driver
from dual_realsense_driver import dualRealSenseDriver
import pickle
import cv2

class ESEE_CDPR_sys():
    def __init__(self, robot_description_file, motorPort:str):
        self.robot = ESEE_CDPR(robot_description_file)
        self.motor_ids = [1,2,3,4,5,6,7,8]
        self.motor_driver = SM45BL_driver(motorPort, self.motor_ids, baudrate=1000000)
        # self.motor_driver.set_midpoint()
        self.initial_motor_pos = self.motor_driver.readPos(self.motor_ids)
        print("Initial motor positions:", self.initial_motor_pos)
        self.motor_driver.switch_to_mode(3)
        self.camera_driver = dualRealSenseDriver()
        time.sleep(0.1)
        self.stepPerm = 4096/(0.08*np.pi)
        self.mPerStep = 1/self.stepPerm
        # self.initial_cable_length = [0.48434422, 0.5146239,  0.5002852,  0.51800982, 0.42158301, 0.44330233,0.43884465, 0.44389291]
        self.initial_cable_length =  [533, 477, 530, 486, 460, 405, 450, 409]
        # self.initial_cable_length =  [530, 465, 531, 500, 458, 415, 435, 422]
        self.initial_cable_length = [icl * 1e-3 for icl in self.initial_cable_length]  # Convert to m
        self.cur_cable_length = self.initial_cable_length.copy()
        Q_list_all, self.starting_vertices,cable_tension,R_list_1212 = self.robot.FKD_static(self.initial_cable_length, self.robot.vertices)
        print("min z of starting vertices (m):", np.min(self.starting_vertices[:,2]))
        print("max z of starting vertices (m):", np.max(self.starting_vertices[:,2]))
        final_cable_length = self.robot.get_cable_length(self.starting_vertices)
        print("Initial cable lengths (m):", np.round(np.array(final_cable_length),4))
        print("diff in cable lengths (m):", np.round(np.array(final_cable_length) - np.array(self.initial_cable_length),6))
        self.robot.visualize_mesh_w_initial(self.starting_vertices)

    def move_to_length(self, target_lengths, target_speed):
        # Implement the logic to move the cables to the target lengths
        d_step = [0 for _ in range(self.robot.nCable)]
        for i in range(self.robot.nCable):
            # print("length diff for cable", i+1, ":", target_lengths[i] - self.cur_cable_length[i])
            d_step[i] = int((target_lengths[i] - self.cur_cable_length[i]) * self.stepPerm + 0.5)
        # print(f"Moving to target lengths: {target_lengths}, d_step: {d_step}")
        v_step = [4500 for _ in range(self.robot.nCable)]
        if target_speed is None:
            v_step = [4500 for _ in range(self.robot.nCable)]
        else:
            for i in range(self.robot.nCable):
                v_step[i] = int(target_speed[i] * self.stepPerm + 0.5)
        # self.checkpoint("Moving to target lengths. Press enter to continue or q to quit.")
        # input("Press enter to continue.")
        self.motor_driver.moveStepper(self.motor_ids, d_step, target_speed = v_step)
        self.cur_cable_length = target_lengths.copy()
        # load current cable lengths to a file
        with open('last_cable_length.pickle', 'wb') as f:
            pickle.dump(self.cur_cable_length, f)

    def retrive_last_executed_length(self, length_file: str = 'last_cable_length.pickle'):
        with open(length_file, 'rb') as f:
            last_lengths = pickle.load(f)
        time.sleep(0.1)
        self.cur_cable_length = last_lengths.copy()
        self.move_to_length(self.initial_cable_length, [0.08 for _ in range(self.robot.nCable)])
        return last_lengths

    def execute_traj(self, traj_file: str):
        with open(traj_file, 'rb') as f:
            traj_data = pickle.load(f)
        Q_list_all = traj_data["Q_list_all"]
        diff_idx = traj_data["diff_idx"]
        cable_length_list = traj_data["cable_length_list"]

    def visualize_mesh_w_feedback(self, verts, feedback_pts):
        # verts = self.robot.Q_to_vertices(Q)
        mesh = pv.PolyData(verts)
        
        mesh.faces = np.hstack([[4, *tet] for tet in self.robot.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='blue', show_edges=True, opacity=0.5)
        
        # Add pullpoints
        pullpoints = verts[self.robot.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # Add pulley locations
        plotter.add_points(self.robot.pulley_location, color='green', point_size=10, render_points_as_spheres=True)
        # Add lines
        for i in range(self.robot.nCable):
            plotter.add_lines(np.array([self.robot.pulley_location[i], verts[self.robot.pp_idx[i]]]), color='green')
        
        # Add feedback points
        plotter.add_points(feedback_pts, color='yellow', point_size=8, render_points_as_spheres=True)
        
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()
    
    def visualize_mesh_w_feedback_2(self, verts, feedback_pts1, feedback_pts2):
        # verts = self.robot.Q_to_vertices(Q)
        mesh = pv.PolyData(verts)
        
        mesh.faces = np.hstack([[4, *tet] for tet in self.robot.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='blue', show_edges=True, opacity=0.5)
        
        # Add pullpoints
        pullpoints = verts[self.robot.pp_idx]
        plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
        
        # Add pulley locations
        plotter.add_points(self.robot.pulley_location, color='green', point_size=10, render_points_as_spheres=True)
        # Add lines
        for i in range(self.robot.nCable):
            plotter.add_lines(np.array([self.robot.pulley_location[i], verts[self.robot.pp_idx[i]]]), color='green')
        
        # Add feedback points from camera 1
        plotter.add_points(feedback_pts1, color='yellow', point_size=8, render_points_as_spheres=True)
        # Add feedback points from camera 2
        plotter.add_points(feedback_pts2, color='cyan', point_size=8, render_points_as_spheres=True)
        
        plotter.show_grid()
        plotter.show_axes()
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()
        
        # return plotter for saving screenshot later
        return plotter

    def visualize_tar_pts_and_fb_pts(self, tar_pts, fb_pts):
        plotter = pv.Plotter()
        # Add target feedback points
        plotter.add_points(tar_pts, color='red', point_size=10, render_points_as_spheres=True, label='Target FB Points')
        # Add current feedback points
        plotter.add_points(fb_pts, color='blue', point_size=10, render_points_as_spheres=True, label='Current FB Points')
        plotter.add_points(self.robot.pulley_location, color='green', point_size=10, render_points_as_spheres=True)
        plotter.add_legend()
        plotter.show_grid()
        plotter.show_axes()
        plotter.set_scale(1, 1, 1)
        plotter.show()
        return plotter

    def visualize_3d_pts_in_rgb(self, pts_tar, pts_cur, cam_id):
        depth_images, color_images = self.camera_driver.get_pics()
        if cam_id == 1:
            color_image = color_images[0]
            R_global2cam = self.camera_driver.R_global2rgb_cam1
            T_global2cam = self.camera_driver.T_global2rgb_cam1
            color_K = self.camera_driver.color_K_1
            color_dist = self.camera_driver.color_distortion_1
        else:
            color_image = color_images[1]
            R_global2cam = self.camera_driver.R_global2rgb_cam2
            T_global2cam = self.camera_driver.T_global2rgb_cam2
            color_K = self.camera_driver.color_K_2
            color_dist = self.camera_driver.color_distortion_2
        
        for point in pts_tar:
            dist = color_dist
            rvec = cv2.Rodrigues(R_global2cam)[0]
            tvec = T_global2cam.reshape((3, 1))
            imgpts, _ = cv2.projectPoints(np.array([point]), rvec, tvec, color_K, dist)
            u, v = imgpts[0, 0]
            # print(f"Point {point} projects to pixel: ({u}, {v})")
            cv2.circle(color_image, (int(u), int(v)), 5, (255, 0, 0), -1)

        # for point in pts_cur:
        #     dist = color_dist
        #     rvec = cv2.Rodrigues(R_global2cam)[0]
        #     tvec = T_global2cam.reshape((3, 1))
        #     imgpts, _ = cv2.projectPoints(np.array([point]), rvec, tvec, color_K, dist)
        #     u, v = imgpts[0, 0]
        #     # print(f"Point {point} projects to pixel: ({u}, {v})")
        #     cv2.circle(color_image, (int(u), int(v)), 5, (0, 0, 255), -1)
        return color_image

    def icp_feedback_point_matching(self, starting_vert, cur_cable_length, pts_all, max_iter=100, tol=1e-4):
        fb_verts = starting_vert[self.robot.feedback_idx, :]
        fb_verts_new = fb_verts.copy()
        # vert_last = starting_vert.copy()
        starting_Q = self.robot.vertices_to_Q(starting_vert)
        Q_last = starting_Q.copy()
        for iter_count in range(max_iter):
            indices, R, t = icp(fb_verts, pts_all)
            for i in range(self.robot.n_feedback):
                fb_verts_new[i, :] = pts_all[indices[i], :]
            Q_new = self.robot.feedback_cg_weightedmatch(cur_cable_length, starting_Q, fb_verts_new)
            Q_last = starting_Q.copy()
            starting_Q = Q_new.copy()
            diff = np.linalg.norm(Q_new - Q_last)
            print(f"ICP Iteration {iter_count}, diff in Q: {diff}")
            vertices_cor = self.robot.Q_to_vertices(starting_Q)
            fb_verts = vertices_cor[self.robot.feedback_idx, :]
            # robot.visualize_mesh_cor_fbts(starting_vert, vertices_cor, fb_verts)
            if diff < tol:
                print(f"Converged at iteration {iter_count}, diff: {diff}")
                break
        return vertices_cor

    def feedback_control(self, tar_vert_fb, starting_vert, max_iter=30, tol=1e-6, out_dir = "figures/feedback_control/"):
        def cal_diff(tar_fb, cur_fb): # both of shape (n_feedback, 3)
            # return sum of squared differences between vertices
            return np.sum((tar_fb - cur_fb)**2) * 0.5 / self.robot.n_feedback
        
        def cal_jacobian(cur_Q, tar_fb, cur_fb):
            Jac_all = self.robot.cal_jacobian_cg(cur_Q).T  # shape (nVert*3, nCable)
            Jac_this = np.zeros((self.robot.nCable, ))
            for i in range(self.robot.n_feedback):
                idx_fb = self.robot.feedback_idx[i]
                diff_vec = cur_fb[i, :] - tar_fb[i, :]
                for j in range(self.robot.nCable):
                    for k in range(3):
                        Jac_this[j] += diff_vec[k] * Jac_all[idx_fb*3 + k, j]
            return Jac_this
        step_size = 0.03
        diff = 1e3
        cur_cl = self.cur_cable_length.copy()
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        diff_list = []
        Q_list, vert_length, cable_tension, R_list_1212 = self.robot.FKD_static(cur_cl, starting_vert)
        for iter_count in range(max_iter):
            # take feedback verts
            Q_list, vert_length, cable_tension, R_list_1212 = self.robot.FKD_static(cur_cl, vert_length)
            minBox, maxBox = self.robot.get_feedback_box(vert_length)
            self.checkpoint("start capturing feedback points.")
            pts1, pts2 = self.camera_driver.get_pts_global()
            points_global_1 = self.camera_driver.filter_pts(pts1, minBox, maxBox)
            points_global_2 = self.camera_driver.filter_pts(pts2, minBox, maxBox)
            pts_all = np.vstack((points_global_1, points_global_2))
            vertices_cor = self.icp_feedback_point_matching(vert_length.copy(), cur_cl, pts_all, max_iter = 30)
            Q_cur = self.robot.vertices_to_Q(vertices_cor)
            cur_fb_verts = vertices_cor[self.robot.feedback_idx, :]
            plotter = self.visualize_tar_pts_and_fb_pts(tar_vert_fb, cur_fb_verts)
            screenshot_path = os.path.join(out_dir, f"fb_control_iter_{iter_count+1:03d}.png")
            plotter.screenshot(screenshot_path)
            color_image = self.visualize_3d_pts_in_rgb(tar_vert_fb, pts_all, cam_id=1)
            rgb_screenshot_path = os.path.join(out_dir, f"fb_control_rgb_iter_{iter_count+1:03d}.png")
            cv2.imwrite(rgb_screenshot_path, color_image)
            diff = cal_diff(tar_vert_fb, cur_fb_verts)
            diff_list.append(diff)
            if diff < tol:
                print(f"Feedback control converged at iteration {iter_count}, diff: {diff}")
                break
            Jac = cal_jacobian(Q_cur, tar_vert_fb, cur_fb_verts)
            # update cable lengths
            
            dl = step_size * Jac.flatten()
            print(f"Iteration {iter_count}, diff: {diff}, dl: {-dl}")
            check_i = input("Press 'q' to quit, any other key to continue: ")
            if check_i.lower() == 'q':
                print("Exiting feedback control.")
                break
            for i in range(self.robot.nCable):
                cur_cl[i] -= dl[i]
            self.move_to_length(cur_cl, [0.08 for _ in range(self.robot.nCable)])
        with open(os.path.join(out_dir, "diff_list.pickle"), 'wb') as f:
            pickle.dump(diff_list, f)
        
    def feedback_control_occulusion(self, tar_vert_fb, starting_vert, max_iter=30, tol=1e-6, out_dir = "figures/feedback_control_occulusion/"):
        def cal_diff(tar_fb, cur_fb): # both of shape (n_feedback, 3)
            # return sum of squared differences between vertices
            return np.sum((tar_fb - cur_fb)**2) * 0.5 / self.robot.n_feedback
        
        def cal_jacobian(cur_Q, tar_fb, cur_fb):
            Jac_all = self.robot.cal_jacobian_cg(cur_Q).T  # shape (nVert*3, nCable)
            Jac_this = np.zeros((self.robot.nCable, ))
            for i in range(self.robot.n_feedback):
                idx_fb = self.robot.feedback_idx[i]
                diff_vec = cur_fb[i, :] - tar_fb[i, :]
                for j in range(self.robot.nCable):
                    for k in range(3):
                        Jac_this[j] += diff_vec[k] * Jac_all[idx_fb*3 + k, j]
            return Jac_this
        step_size = 0.03
        diff = 1e3
        cur_cl = self.cur_cable_length.copy()
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        diff_list = []
        Q_list, vert_length, cable_tension, R_list_1212 = self.robot.FKD_static(cur_cl, starting_vert)
        for iter_count in range(max_iter):
            # take feedback verts
            Q_list, vert_length, cable_tension, R_list_1212 = self.robot.FKD_static(cur_cl, vert_length)
            minBox, maxBox = self.robot.get_feedback_box(vert_length)
            self.checkpoint("start capturing feedback points.")
            pts1, pts2 = self.camera_driver.get_pts_global()
            points_global_1 = self.camera_driver.filter_pts(pts1, minBox, maxBox)
            points_global_2 = self.camera_driver.filter_pts(pts2, minBox, maxBox)
            pts_all = np.vstack((points_global_1, points_global_2))
            vertices_cor = self.icp_feedback_point_matching(vert_length.copy(), cur_cl, pts_all, max_iter = 30)
            Q_cur = self.robot.vertices_to_Q(vertices_cor)
            cur_fb_verts = vertices_cor[self.robot.feedback_idx, :]
            plotter = self.visualize_tar_pts_and_fb_pts(tar_vert_fb, cur_fb_verts)
            screenshot_path = os.path.join(out_dir, f"fb_control_iter_{iter_count+1:03d}.png")
            plotter.screenshot(screenshot_path)
            color_image = self.visualize_3d_pts_in_rgb(tar_vert_fb, pts_all, cam_id=1)
            rgb_screenshot_path = os.path.join(out_dir, f"fb_control_rgb_iter_{iter_count+1:03d}.png")
            cv2.imwrite(rgb_screenshot_path, color_image)
            diff = cal_diff(tar_vert_fb, cur_fb_verts)
            diff_list.append(diff)
            if diff < tol:
                print(f"Feedback control converged at iteration {iter_count}, diff: {diff}")
                break
            Jac = cal_jacobian(Q_cur, tar_vert_fb, cur_fb_verts)
            # update cable lengths
            
            dl = step_size * Jac.flatten()
            print(f"Iteration {iter_count}, diff: {diff}, dl: {-dl}")
            check_i = input("Press 'q' to quit, any other key to continue: ")
            if check_i.lower() == 'q':
                print("Exiting feedback control.")
                break
            for i in range(self.robot.nCable):
                cur_cl[i] -= dl[i]
            self.move_to_length(cur_cl, [0.08 for _ in range(self.robot.nCable)])
        with open(os.path.join(out_dir, "diff_list.pickle"), 'wb') as f:
            pickle.dump(diff_list, f)


    def exit_all(self):
        """
        Exit all motors and close the driver.
        """
        t_to_initial = 2.0
        cl_speed = [abs(self.cur_cable_length[i]-self.initial_cable_length[i])/t_to_initial for i in range(self.robot.nCable)]
        self.move_to_length(self.initial_cable_length, cl_speed)
        time.sleep(t_to_initial + 0.5)
        self.motor_driver.switch_to_mode(0)
        self.motor_driver.moveToPos_abs(self.motor_ids, self.initial_motor_pos, speed = [100 for _ in range(self.robot.nCable)])
        time.sleep(1.0)
        print("Motors returned to initial positions.")
        print("final motor pos: ", self.motor_driver.readPos(self.motor_ids))
        self.motor_driver.close_driver()

    def checkpoint(self, message:str):
        user_input = input(f"{message} (Press 'q' to quit, any other key to continue): ")
        if user_input.lower() == 'q':
            print("Exiting program.")
            self.exit_all()
            exit(0)

if __name__ == '__main__':
    esee_cdpr = ESEE_CDPR_sys("models/robot_exp.pickle", motorPort="/dev/ttyUSB0")
    print("ESEE CDPR system initialized.")
    minBox, maxBox = esee_cdpr.robot.get_feedback_box(esee_cdpr.starting_vertices)
    # minBox = [0,0,0]
    # maxBox = [0.5, 0.7, 0.6]
    time.sleep(0.1)
    # dual_cam = dual_camera_driver()
    pts1, pts2 = esee_cdpr.camera_driver.get_pts_global()
    points_global_1 = esee_cdpr.camera_driver.filter_pts(pts1, minBox, maxBox)
    points_global_1 = esee_cdpr.camera_driver.downSample_pts(points_global_1, voxel_size=0.005)
    points_global_2 = esee_cdpr.camera_driver.filter_pts(pts2, minBox, maxBox)
    points_global_2 = esee_cdpr.camera_driver.downSample_pts(points_global_2, voxel_size=0.005)
    # esee_cdpr.visualize_mesh_w_feedback(esee_cdpr.starting_vertices, pts_averaged)
    esee_cdpr.visualize_mesh_w_feedback_2(esee_cdpr.starting_vertices, points_global_1, points_global_2)
    pts_all = {
        "pts1": points_global_1,
        "pts2": points_global_2
    }
    with open('initial_finetune_cali_camerapics.pickle', 'wb') as f:
        pickle.dump(pts_all, f)

    esee_cdpr.exit_all()