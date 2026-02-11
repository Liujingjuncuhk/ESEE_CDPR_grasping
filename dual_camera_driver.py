import numpy as np
import cv2 
import open3d as o3d
from matplotlib import pyplot as plt
from kyle_robot_toolbox.camera import Gemini335
import time


class dual_camera_driver():
    def __init__(self):
        cam1_id = "CP1Z842000Y3"
        cam2_id = "CP0E853000A7"
        self.cam_1 = Gemini335(cam1_id)
        self.cam_2 = Gemini335(cam2_id)
        self.camera_list = [self.cam_1, self.cam_2]
        # self.offset = np.array([0.1+0.02+0.025, 0.183+0.0175+0.025, 0.033])
        self.offset = np.array([0.0, 0.0, 0.0])
        # self.R_cam1 = np.array([[  -0.013681,     0.90577,    -0.42355], [0.99983,0.0072786,-0.016729],[-0.01207 , -0.42371, -0.90572]])
        self.R_cam1 = np.array([[  -0.014096, 0.90528,-0.42458],[0.99975, 0.0054548,-0.02156],[-0.017202, -0.42477, -0.90514]])
        # self.T_cam1 = np.array([   -0.19412,    -0.26214,      1.1307])
        self.T_cam1 = np.array([-0.19306 ,   -0.26191 , 1.1345])
        # self.R_cam2 = np.array([[ 0.016412,-0.90289,-0.42956],[ -0.99979,-0.0095436, -0.01814],[0.012279 , 0.42977, -0.90286]])
        self.R_cam2 =  np.array([[  0.0094021,-0.90367, -0.42812],[ -0.99994, -0.0063325, -0.0085935],[0.0050547, 0.42817, -0.90368]])
        # self.T_cam2 =  np.array([ 0.48934, 0.29493, 0.79639])
        self.T_cam2 = np.array([ 0.49035,0.29277,0.80304])
        
        self.box_min = np.array([0.14, 0.1, 0.15])
        self.box_max = np.array([0.40, 0.65, 0.5])

    def cut_depth_image(self, depth_img):
        if depth_img.shape != (720, 1280):
            # leave the center region
            depth_img = depth_img[depth_img.shape[0]//2 - 360:depth_img.shape[0]//2 + 360,
                                  depth_img.shape[1]//2 - 640:depth_img.shape[1]//2 + 640]
        return depth_img

    def pick_points(self, pcd):
        picked_points = []
        print("=== Point Cloud Picker ===")
        print("1) Please pick points using [shift + left click]")
        print("2) Press [shift + right click] to undo a point")
        print("3) After picking points, press 'Q' to close the window and see results")

        vis = o3d.visualization.VisualizerWithEditing()
        vis.create_window(window_name='Pick Points - Shift + Left Click', width=1280, height=720)
        vis.add_geometry(pcd)
        
        # Optional: make point cloud look nicer
        render_option = vis.get_render_option()
        render_option.point_size = 3.0
        render_option.background_color = np.asarray([0, 0, 0])

        vis.run()      # User picks points here
        vis.destroy_window()

        # Get the picked point indices
        picked_indices = vis.get_picked_points()
        
        if len(picked_indices) == 0:
            print("No points were picked.")
            return

        # Get actual 3D coordinates
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors) if pcd.has_colors() else None

        print("\n=== Picked Points ===")
        for i, idx in enumerate(picked_indices):
            coord = points[idx]
            color_info = f", RGB: {colors[idx]}" if colors is not None else ""
            print(f"Point {i+1}: index={idx}, coordinate=({coord[0]:.6f}, {coord[1]:.6f}, {coord[2]:.6f}){color_info}")
            
            picked_points.append(coord)

        return picked_points

    def draw_global_point_in_camera_frame(self, points_global, cam_id):
        if cam_id == 0:
            R_cam2global = self.R_cam1
            T_cam2global = self.T_cam1
        else:
            R_cam2global = self.R_cam2
            T_cam2global = self.T_cam2
        # take a picture
        cam = self.camera_list[cam_id]
        img = cam.read_color_img()
        for point in points_global:
            point_cam = R_cam2global @ (point - self.offset) + T_cam2global
            # use cv2.ProjectPoints to project 3D point to 2D pixel
            K = cam.get_intrinsic()
            dist = cam.get_distortion()
            rvec = cv2.Rodrigues(R_cam2global)[0]
            tvec = T_cam2global.reshape((3, 1))
            imgpts, _ = cv2.projectPoints(np.array([point]), rvec, tvec, K, dist)
            u, v = imgpts[0, 0]
            print(f"Point {point} projects to pixel: ({u}, {v})")
            
            cv2.circle(img, (int(u), int(v)), 5, (0, 255, 0), -1)
        cv2.imshow("Points in Camera Frame", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def get_point_clouds(self):
        points_cam1 = self.cam_1.get_pcd(self.cam_1.read_color_img(), self.cut_depth_image(self.cam_1.read_depth_img()))
        points_cam2 = self.cam_2.get_pcd(self.cam_2.read_color_img(), self.cut_depth_image(self.cam_2.read_depth_img()))
        # Transform to global frame
        points_cam1 = np.asarray(points_cam1.points)
        points_cam2 = np.asarray(points_cam2.points)
        # use intrinsic and extrinsic to transform to global frame
        

        points_cam1_global = (self.R_cam1.T @ (points_cam1.T - self.T_cam1.reshape((3,1)))).T + self.offset
        points_cam2_global = (self.R_cam2.T @ (points_cam2.T - self.T_cam2.reshape((3,1)))).T + self.offset
        return np.vstack((points_cam1_global, points_cam2_global))
    
    def get_point_clouds_single_cam(self, cam_idx):
        cam = self.camera_list[cam_idx]
        points_cam = cam.get_pcd(cam.read_color_img(), self.cut_depth_image(cam.read_depth_img()))
        points_cam = np.asarray(points_cam.points)
        if cam_idx ==0:
            points_cam_global = (self.R_cam1.T @ (points_cam.T - self.T_cam1.reshape((3,1)))).T + self.offset
        else:
            points_cam_global = (self.R_cam2.T @ (points_cam.T - self.T_cam2.reshape((3,1)))).T + self.offset
        return points_cam_global
    
    def get_point_clouds_single_cam_averaged(self, cam_idx, n_frames=5):
        cam = self.camera_list[cam_idx]
        all_points = []
        for _ in range(n_frames):
            points_cam = cam.get_pcd(cam.read_color_img(), self.cut_depth_image(cam.read_depth_img()))
            points_cam = np.asarray(points_cam.points)
            all_points.append(points_cam)
        all_points = np.vstack(all_points)
        if cam_idx ==0:
            points_cam_global = (self.R_cam1.T @ (all_points.T - self.T_cam1.reshape((3,1)))).T + self.offset
        else:
            points_cam_global = (self.R_cam2.T @ (all_points.T - self.T_cam2.reshape((3,1)))).T + self.offset
        # down sampling 
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_cam_global)
        pcd = pcd.voxel_down_sample(voxel_size=0.01)
        points_cam_global = np.asarray(pcd.points)
        return points_cam_global

    def get_pts_global_from_depth(self, depth_imgs):
        points_global_all = []
        for i in range(2):
            depth_img = depth_imgs[i]
            cam = self.camera_list[i]
            R_ext = self.R_cam1 if i ==0 else self.R_cam2
            T_ext = self.T_cam1 if i ==0 else self.T_cam2
            if depth_img.shape != (720, 1280):
                # leave the center region
                depth_img = depth_img[depth_img.shape[0]//2 - 360:depth_img.shape[0]//2 + 360,
                                    depth_img.shape[1]//2 - 640:depth_img.shape[1]//2 + 640]
            h, w = depth_img.shape
            points_global = []
            for v in range(h):
                for u in range(w):
                    z = depth_img[v, u] / 1000.0  # in meters
                    if z == 0:
                        continue
                    x = (u - cam.cx) * z / cam.fx
                    y = (v - cam.cy) * z / cam.fy
                    point_cam = np.array([x, y, z])
                    point_global = R_ext.T @ (point_cam - T_ext) + self.offset
                    points_global.append(point_global)
            points_global_all.extend(points_global)
        return np.array(points_global_all)

    def filter_pts_global_in_box(self, points_global, box_min = np.array([0.14, 0.1, 0.06]), box_max = np.array([0.40, 0.65, 0.5])):
        mask = np.all((points_global >= box_min) & (points_global <= box_max), axis=1)
        return points_global[mask]
    
    def filter_outlier_pts(self, points_global, nb_neighbors=20, std_ratio=2.0):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_global)
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        inlier_cloud = pcd.select_by_index(ind)
        return np.asarray(inlier_cloud.points)
    
    def visualize_point_cloud(self, points_global):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_global)
        o3d.visualization.draw_geometries([pcd])

    def visualize_two_pts(self, points_global_1, points_global_2):
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points_global_1)
        pcd1.paint_uniform_color([1, 0, 0])  # Red for camera 1

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points_global_2)
        pcd2.paint_uniform_color([0, 1, 0])  # Green for camera 2

        o3d.visualization.draw_geometries([pcd1, pcd2])

if __name__ == '__main__':
    dual_cam = dual_camera_driver()
    # global_points = np.array([
    #     [0.03, 0.03, 0.03],
    #     [0.03, 0.1, 0.03],
    #     [0.03, 0.3, 0.03],
    #     [0.03, 0.5, 0.03],
    #     [0.03, 0.73, 0.03],
    #     [0.03, 0.03, 0.5],
    #     [0.03, 0.1, 0.5],
    #     [0.03, 0.3, 0.5],
    #     [0.03, 0.5, 0.5],
    #     [0.03, 0.73, 0.5],
    #     [0.53, 0.03, 0.03],
    #     [0.53, 0.1, 0.03],
    #     [0.53, 0.3, 0.03],
    #     [0.53, 0.5, 0.03],
    #     [0.53, 0.73, 0.03],
    #     [0.53, 0.03, 0.5],
    #     [0.53, 0.1, 0.5],
    #     [0.53, 0.3, 0.5],
    #     [0.53, 0.5, 0.5],
    #     [0.53, 0.73, 0.5],
        
    # ])
    # dual_cam.draw_global_point_in_camera_frame(global_points, cam_id=0)
    # dual_cam.draw_global_point_in_camera_frame(global_points, cam_id=1)
    # exit(0)
    cam1_pts = dual_cam.get_point_clouds_single_cam_averaged(0)
    cam2_pts = dual_cam.get_point_clouds_single_cam_averaged(1)
    # cam1_pts = dual_cam.filter_pts_global_in_box(cam1_pts, np.array([0.45, 0.25, 0.]), np.array([0.53, 0.6, 0.15]))
    # cam2_pts = dual_cam.filter_pts_global_in_box(cam2_pts, np.array([0.45, 0.25, 0.]), np.array([0.53, 0.6, 0.15]))
    cam1_pts = dual_cam.filter_pts_global_in_box(cam1_pts, np.array([-0.1, -0.10, -0.10]), np.array([1, 1, 1]))
    dual_cam.pick_points(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cam1_pts)))
    # cam2_pts = dual_cam.filter_pts_global_in_box(cam2_pts, np.array([0., 0., 0.]), np.array([0.53, 0.6, 0.15]))
    # dual_cam.visualize_two_pts(cam1_pts, cam2_pts)

    # print depth image shapes
    # print("Camera 1 depth image shape:", cam1_depth.shape)
    # print("Camera 2 depth image shape:", cam2_depth.shape)
    # dual_cam.visualize_point_cloud(points_global_filtered)