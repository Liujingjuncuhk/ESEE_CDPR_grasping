import pyrealsense2 as rs
import numpy as np
import cv2
import open3d as o3d
import time
import pyvista as pv

id_1 = '152222071771'
id_2 = '152222071914'

class dualRealSenseDriver:
    def __init__(self, id_1 = '152222071771', id_2 = '152222071914'):
        self.id_1 = id_1
        self.id_2 = id_2
        self.ids = [id_1, id_2]
        # Create a context to manage devices
        self.ctx = rs.context()
        # print device serial number
        devices = self.ctx.query_devices()
        if len(devices) != 2:
            print("No device connected.")
            exit()
        self.set_extrinsic_params()
        for dev in devices:
            serial = dev.get_info(rs.camera_info.serial_number)
            print("Found device serial number: ", serial)
            if serial not in self.ids:
                print(f"Error: Device with serial number {serial} not recognized.")
                exit()
            else:
                if serial == id_1:
                    print("Using device 1, serial number: ", serial)
                    self.pipeline1 = rs.pipeline()
                    self.config1 = rs.config()
                    self.config1.enable_device(id_1)
                    self.config1.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
                    self.config1.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
                    self.pipeline1.start(self.config1)
                elif serial == id_2:
                    print("Using device 2, serial number: ", serial)
                    self.pipeline2 = rs.pipeline()
                    self.config2 = rs.config()
                    self.config2.enable_device(id_2)
                    self.config2.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
                    self.config2.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
                    self.pipeline2.start(self.config2)
        color_profile_1 = rs.video_stream_profile(self.pipeline1.get_active_profile().get_stream(rs.stream.color))
        self.color_intrinsics_1 = color_profile_1.get_intrinsics()
        self.color_K_1 = np.array([[self.color_intrinsics_1.fx, 0, self.color_intrinsics_1.ppx],
                                 [0, self.color_intrinsics_1.fy, self.color_intrinsics_1.ppy],
                                 [0, 0, 1]])
        self.color_distortion_1 = np.array(self.color_intrinsics_1.coeffs)
        color_profile_2 = rs.video_stream_profile(self.pipeline2.get_active_profile().get_stream(rs.stream.color))
        self.color_intrinsics_2 = color_profile_2.get_intrinsics()
        self.color_K_2 = np.array([[self.color_intrinsics_2.fx,
                                    0, self.color_intrinsics_2.ppx],
                                    [0, self.color_intrinsics_2.fy, self.color_intrinsics_2.ppy],
                                    [0, 0, 1]])
        self.color_distortion_2 = np.array(self.color_intrinsics_2.coeffs)
        

    def set_extrinsic_params(self):
        self.R_global2rgb_cam1 = np.array([[-0.00208392, -0.89714812,-0.44172493],[-0.99969033,  0.0128226,  -0.02132661],[ 0.02479719 , 0.4415437 , -0.89689702]])
        self.T_global2rgb_cam1 = np.array([[0.52368597, 0.29831344, 0.79789714]])
        # make distortion coeffs a numpy array
        self.R_depth2global_cam1 = np.array([[ 0.00588417, -0.99973285,  0.02235244],[-0.90267338 , 0.00430804 , 0.43030484],[-0.43028617, -0.02270894, -0.90240687]])
        self.T_depth2global_cam1 = np.array([[0.27944368, 0.10042357, 0.94627525]])

        self.R_global2rgb_cam2 = np.array([[ 0.02115157,  0.91157609, -0.41058696],[ 0.99962341, -0.02646414, -0.00725906],[-0.01748302, -0.41027879, -0.91179255]])
        self.T_global2rgb_cam2 = np.array([[-0.19021806,-0.25731438,1.14084507]])
        # make distortion coeffs a numpy array
        self.R_depth2global_cam2 = np.array([[-0.00660622,  0.99991596, -0.01115738],[ 0.91425253,  0.00151955, -0.40514193],[-0.40509091, -0.01287712, -0.91418572]])
        self.T_depth2global_cam2 = np.array([[0.28119081,0.64783685,0.95389252]])

        self.finetuneR_1 = np.array([[ 9.99997470e-01, -2.08579283e-03,  8.42870858e-04],[ 2.08914381e-03,  9.99989839e-01, -3.99454713e-03],[-8.34530497e-04,  3.99629790e-03,  9.99991667e-01]])
        self.finetunet_1 = np.array([0.00147063, 0.0009194,  0.00359344])
        self.finetuneR_2 = np.array([[ 0.99999736, -0.00132472, -0.00187654],[ 0.00133641,  0.99997964,  0.00623904],[ 0.00186824, -0.00624153,  0.99997878]])
        self.finetune_t_2 = np.array([ 0.00096585, -0.00250919, -0.00212032])
    
    def get_pics(self):
        depth_images = []
        color_images = []
        # get depth image for pipeline 1
        for pipeline in [self.pipeline1, self.pipeline2]:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                print("Failed to get frames.")
                depth_images.append(None)
                color_images.append(None)
                continue
            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            depth_images.append(depth_image)
            color_images.append(color_image)
        return depth_images, color_images
    
    def cap_visulize_point_cloud(self):
        pc1 = rs.pointcloud()
        pc2 = rs.pointcloud()
        frames1 = self.pipeline1.wait_for_frames()
        depth_frame1 = frames1.get_depth_frame()
        color_frame1 = frames1.get_color_frame()
        frames2 = self.pipeline2.wait_for_frames()
        depth_frame2 = frames2.get_depth_frame()
        color_frame2 = frames2.get_color_frame()
        if not depth_frame1 or not color_frame1 or not depth_frame2 or not color_frame2:
            print("Failed to get frames.")
            return
        points1 = pc1.calculate(depth_frame1)
        point_coord1 = np.asanyarray(points1.get_vertices()).view(np.float32).reshape(-1, 3)
        points2 = pc2.calculate(depth_frame2)
        point_coord2 = np.asanyarray(points2.get_vertices()).view(np.float32).reshape(-1, 3)
        # transform to global frame
        pts_1 = (self.R_depth2global_cam1 @ point_coord1.T).T + self.T_depth2global_cam1
        pts_1 = self.filter_pts(pts_1, [0.2, 0.3, 0.25], [0.4, 0.6, 0.4])
        pts_2 = (self.R_depth2global_cam2 @ point_coord2.T).T + self.T_depth2global_cam2
        pts_2 = self.filter_pts(pts_2, [0.2, 0.3, 0.25], [0.4, 0.6, 0.4])
        
        sphere1 = pv.Sphere(radius=0.01, center=(0.155 , 0.3005 ,0.5))
        sphere2 = pv.Sphere(radius=0.01, center=(0.0 , 0.0 ,0.0))
        plotter = pv.Plotter()
        plotter.add_points(pts_1, render_points_as_spheres=True, point_size=2, color='green')
        plotter.add_points(pts_2, render_points_as_spheres=True, point_size=2, color='blue')
        plotter.add_mesh(sphere1, color='red', opacity=0.5)
        plotter.add_mesh(sphere2, color='red', opacity=0.5)
        plotter.show()

    def get_pts_global(self):
        pc1 = rs.pointcloud()
        pc2 = rs.pointcloud()
        frames1 = self.pipeline1.wait_for_frames()
        depth_frame1 = frames1.get_depth_frame()
        color_frame1 = frames1.get_color_frame()
        frames2 = self.pipeline2.wait_for_frames()
        depth_frame2 = frames2.get_depth_frame()
        color_frame2 = frames2.get_color_frame()
        if not depth_frame1 or not color_frame1 or not depth_frame2 or not color_frame2:
            print("Failed to get frames.")
            return
        points1 = pc1.calculate(depth_frame1)
        point_coord1 = np.asanyarray(points1.get_vertices()).view(np.float32).reshape(-1, 3)
        points2 = pc2.calculate(depth_frame2)
        point_coord2 = np.asanyarray(points2.get_vertices()).view(np.float32).reshape(-1, 3)
        # transform to global frame
        pts_1 = (self.R_depth2global_cam1 @ point_coord1.T).T + self.T_depth2global_cam1
        # add finetune
        pts_1 = (self.finetuneR_1 @ pts_1.T).T + self.finetunet_1
        pts_2 = (self.R_depth2global_cam2 @ point_coord2.T).T + self.T_depth2global_cam2
        pts_2 = (self.finetuneR_2 @ pts_2.T).T + self.finetune_t_2
        return pts_1, pts_2

    def visulize_point_cloud(self, pts1, pts2):
        plotter = pv.Plotter()
        plotter.add_points(pts1, render_points_as_spheres=True, point_size=2, color='green')
        plotter.add_points(pts2, render_points_as_spheres=True, point_size=2, color='blue')
        plotter.show()

    def filter_pts(self, point_cloud, min_vals, max_vals):
        # point_cloud: Nx3 numpy array
        # min vals are xyz min
        # max vals are xyz max
        mask = (point_cloud[:, 0] > min_vals[0]) & (point_cloud[:, 0] < max_vals[0]) & \
               (point_cloud[:, 1] > min_vals[1]) & (point_cloud[:, 1] < max_vals[1]) & \
               (point_cloud[:, 2] > min_vals[2]) & (point_cloud[:, 2] < max_vals[2])
        filtered_points = point_cloud[mask]
        return filtered_points

    def downSample_pts(self, point_cloud, voxel_size=0.01):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        downpcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        downsampled_points = np.asarray(downpcd.points)
        return downsampled_points

    def release(self):
        self.pipeline1.stop()
        self.pipeline2.stop()

if __name__ == "__main__":
    driver = dualRealSenseDriver(id_1, id_2)
    driver.visulize_point_cloud()
    driver.release()