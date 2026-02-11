import pickle
import numpy as np
# from lemkelcp import lemketableau
import quantecon as qe
from scipy.interpolate import BSpline, make_interp_spline
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import KDTree
import open3d as o3d
from scipy.ndimage import gaussian_filter
from scipy import interpolate
from scipy.optimize import minimize
import time
from scipy.interpolate import bisplrep, bisplev
from sklearn.neighbors import NearestNeighbors

def cal_vol_tet(tet):
    """
    Calculate the volume of a tetrahedron given its vertices.

    Parameters:
    - tet: A 4x3 numpy array containing the vertices of the tetrahedron.

    Returns:
    - volume: The volume of the tetrahedron.
    """
    # Extract the vertices
    a, b, c, d = tet

    # Calculate the volume using the determinant formula
    volume = np.abs(np.linalg.det(np.array([a - d, b - d, c - d])) / 6)

    return volume

def Rz(theta):
    """
    Rotation matrix around the z-axis.

    Parameters:
    - theta: Angle in radians.

    Returns:
    - R: 3x3 rotation matrix.
    """
    return np.array([[np.cos(theta), -np.sin(theta), 0],
                     [np.sin(theta), np.cos(theta), 0],
                     [0, 0, 1]])

def Ry(theta):
    """
    Rotation matrix around the y-axis.

    Parameters:
    - theta: Angle in radians.

    Returns:
    - R: 3x3 rotation matrix.
    """
    return np.array([[np.cos(theta), 0, np.sin(theta)],
                     [0, 1, 0],
                     [-np.sin(theta), 0, np.cos(theta)]])

def Rx(theta):
    """
    Rotation matrix around the x-axis.

    Parameters:
    - theta: Angle in radians.

    Returns:
    - R: 3x3 rotation matrix.
    """
    return np.array([[1, 0, 0],
                     [0, np.cos(theta), -np.sin(theta)],
                     [0, np.sin(theta), np.cos(theta)]])

def R33_2_R1212(R_list_33):
    nR = len(R_list_33)
    R_list_1212 = [np.eye(12) for _ in range(nR)]   
    for i in range(nR):
        R_list_1212[i][0:3, 0:3] = R_list_33[i].copy()
        R_list_1212[i][3:6, 3:6] = R_list_33[i].copy()
        R_list_1212[i][6:9, 6:9] = R_list_33[i].copy()
        R_list_1212[i][9:12, 9:12] = R_list_33[i].copy()
    return R_list_1212


def add_translation(tar_ee_pos, translation):
    tar_ee_pos_return = tar_ee_pos.copy()
    for i in range(len(tar_ee_pos_return)):
        tar_ee_pos_return[i] += translation
    return tar_ee_pos_return

    
def add_rotation(tar_ee_pos, axis='z', angle_deg=45):
    """
    Rotate a 3D point cloud around an axis passing through its centroid.
    
    Parameters:
    point_cloud : np.ndarray, shape (n, 3)
        Input point cloud with columns [x, y, z]
    axis : str
        Axis of rotation ('x', 'y', or 'z')
    angle_deg : float
        Rotation angle in degrees
    
    Returns:
    np.ndarray, shape (n, 3)
        Rotated point cloud
    """
    # Convert angle to radians
    angle_rad = np.radians(angle_deg)
    
    # Compute centroid
    centroid = np.mean(tar_ee_pos, axis=0)
    
    # Translate points to origin
    centered_points = tar_ee_pos - centroid
    
    # Define rotation matrix based on axis
    if axis == 'x':
        rotation_matrix = np.array([
            [1, 0, 0],
            [0, np.cos(angle_rad), -np.sin(angle_rad)],
            [0, np.sin(angle_rad), np.cos(angle_rad)]
        ])
    elif axis == 'y':
        rotation_matrix = np.array([
            [np.cos(angle_rad), 0, np.sin(angle_rad)],
            [0, 1, 0],
            [-np.sin(angle_rad), 0, np.cos(angle_rad)]
        ])
    else:  # z-axis
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
    
    # Apply rotation
    rotated_points = centered_points @ rotation_matrix
    
    # Translate back to original centroid
    rotated_points += centroid
    
    return rotated_points


def fit_bspline_surface_xy(points: np.ndarray):
    X = points[:, 0]
    Y = points[:, 1]
    Z = points[:, 2]
    x_flat = X.flatten()
    y_flat = Y.flatten()
    z_flat = Z.flatten()
    tck = bisplrep(x_flat, y_flat, z_flat, kx=3, ky=3, s=0.5)
    return tck
    
def filter_outlier_pts(points_global, nb_neighbors=10, std_ratio=0.01):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_global)
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    inlier_cloud = pcd.select_by_index(ind)
    return np.asarray(inlier_cloud.points)

def find_closest_points_sklearn(A, B):
    """
    Find the closest point in B for each point in A.
    
    Parameters:
    A : numpy array of shape (n_samples_A, n_features)
    B : numpy array of shape (n_samples_B, n_features)
    
    Returns:
    distances : array of shape (n_samples_A,) - distance to closest point
    indices   : array of shape (n_samples_A,) - index of closest point in B
    """
    # Build a nearest neighbor model on B
    nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
    nn.fit(B)
    
    distances, indices = nn.kneighbors(A)
    
    # distances and indices are 2D: (n_samples_A, 1)
    return distances.ravel(), indices.ravel()


def projected_gauss_seidel_lcp(
    M: np.ndarray,
    q: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-8,
    omega: float = 1.3,        # over-relaxation (1.0 = pure GS, 1.3–1.9 common in robotics)
    warm_start: np.ndarray | None = None,
    verbose: bool = False
) -> np.ndarray:
    """
    Solve LCP:  w = M z + q >= 0,  z >= 0,  z^T w = 0
    using Projected Gauss-Seidel (successive over-relaxation).
    
    Returns the least 2-norm solution (minimum impulse) — the physically correct one in robotics.
    
    Parameters
    ----------
    M : (n,n) np.ndarray
        Usually symmetric positive semi-definite in robotics (e.g., Delassus matrix)
    q : (n,) np.ndarray
    max_iter, tol, omega : convergence controls
    warm_start : optional initial guess (greatly speeds up sequential solves)
    
    Returns
    -------
    z : (n,) solution vector
    """
    n = len(q)
    M = np.asarray(M, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    
    # Diagonal dominance check (optional warning)
    diag = np.diag(M)
    if np.any(diag <= 0):
        print("Warning: M has non-positive diagonal entries → may diverge!")
    
    z = np.zeros(n, dtype=np.float64) if warm_start is None else warm_start.copy()
    w = M @ z + q
    
    for iteration in range(max_iter):
        z_old = z.copy()
        
        for i in range(n):
            if M[i,i] == 0:
                z[i] = 0  # avoid division by zero
                continue
                
            # Predicted w_i if z_i were free
            w_pred = q[i] + M[i,:i] @ z[:i] + M[i,i+1:] @ z[i+1:]
            
            # Gauss-Seidel update + projection onto z_i >= 0 and w_i >= 0
            z_new = max(0.0, z[i] - omega * (M[i,i] * z[i] + w_pred) / M[i,i])
            
            # Apply relaxation
            z[i] = z_new
            
            # Optional: update w incrementally (saves one full Mv per sweep)
            # w[i] = M[i,i] * z[i] + w_pred
        
        # Full residual (for convergence check)
        w = M @ z + q
        residual = np.maximum(z, w)  # violation = max(z_i, w_i) when one should be zero
        res_norm = np.linalg.norm(residual, np.inf)
        
        if res_norm < tol:
            if verbose:
                print(f"Converged in {iteration+1} iterations (res = {res_norm:.2e})")
            return z
        
        if np.linalg.norm(z - z_old) < tol:
            if verbose:
                print(f"Stalled at iteration {iteration+1}, res = {res_norm:.2e}")
            break
            
    if verbose:
        print(f"Max iterations reached. Final residual: {res_norm:.2e}")
    
    return z

if __name__ == "__main__":
    # Path to your MP4 file
    # Fit the surface with one line!
    feedback_pts_file = "filtered_points.pickle"
    with open(feedback_pts_file, 'rb') as f:
        points = pickle.load(f)
    tck = fit_bspline_surface_xy(points)
    X = points[:, 0]
    Y = points[:, 1]
    Z = points[:, 2]
    minx = np.min(X)
    maxx = np.max(X)
    miny = np.min(Y)
    maxy = np.max(Y)
    x_eval = np.linspace(minx, maxx, 50)
    y_eval = np.linspace(miny, maxy, 50)
    X_eval, Y_eval = np.meshgrid(x_eval, y_eval)
    Z_fit = bisplev(x_eval, y_eval, tck)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot original data points
    ax.scatter(X, Y, Z, c='r', marker='o', label='Original Data')

    # Plot fitted surface
    ax.plot_surface(X_eval, Y_eval, Z_fit, cmap='viridis', alpha=0.8, label='Fitted B-spline Surface')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('B-spline Surface Fitting')
    plt.legend()
    plt.show()