import numpy as np
import pickle
import pyvista as pv

def generate_robot_description(pickleFilename: str, robot_model: str, pullpoints, pulley_location):
    """
    Generates a robot description file in the specified format.

    Parameters:
    - filename: The name of the file to save the robot description.
    - robot_model: The model of the robot.
    - robot_color: The color of the robot in hexadecimal format (e.g., '#FF5733').
    """
    with open(robot_model, 'r') as f:
        num_vert, num_tet = map(int, f.readline().split())
        vertices = np.array([list(map(float, f.readline().split())) for _ in range(num_vert)])
        tetrahedra = np.array([list(map(int, f.readline().split())) for _ in range(num_tet)])
    vertices = vertices * 1e-3
    nCable = len(pullpoints)
    pp_idx = [0 for _ in range(len(pullpoints))]
    ee_idx = [0 for _ in range(len(ee_pos))]
    minx = np.min(vertices[:,0])
    maxx = np.max(vertices[:,0])
    miny = np.min(vertices[:,1])
    maxy = np.max(vertices[:,1])
    
    for i, pp in enumerate(pullpoints):
        minz = pp[2]-1e-3
        maxz = pp[2]+1e-3
        # find the closest vertex index that is not on edges and within the bounding box
        distances = np.linalg.norm(vertices - pp, axis=1)
        mask = (vertices[:,0] > minx+1e-4) & (vertices[:,0] < maxx-1e-4) & (vertices[:,1] > miny+1e-4) & (vertices[:,1] < maxy-1e-4) & (vertices[:,2] > minz) & (vertices[:,2] < maxz)
        distances[~mask] = np.inf
        pp_idx[i] = np.argmin(distances)
        vertices[pp_idx[i]] = pp  # set the pullpoint vertex to exact location
    for i, ee in enumerate(ee_pos):
        minz = ee[2]-1e-3
        maxz = ee[2]+1e-3
        # find the closest vertex index that is not on edges and within the bounding box
        distances = np.linalg.norm(vertices - ee, axis=1)
        mask = (vertices[:,2] > minz) & (vertices[:,2] < maxz)
        distances[~mask] = np.inf
        ee_idx[i] = np.argmin(distances)
        vertices[ee_idx[i]] = ee  # set the pullpoint vertex to exact location

    initial_translation = np.array([270, 380, 300])* 1e-3
    vertices_vis = vertices + initial_translation
    mesh = pv.PolyData(vertices_vis)
    mesh.faces = np.hstack([[4, *tet] for tet in tetrahedra])
    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color='lightblue', show_edges=True)
    
    # Add pullpoints
    pullpoints = vertices_vis[pp_idx]
    plotter.add_points(pullpoints, color='green', point_size=10, render_points_as_spheres=True)
    
    # Add pulley locations
    plotter.add_points(pulley_location, color='green', point_size=10, render_points_as_spheres=True)

    # Add lines
    for i in range(nCable):
        plotter.add_lines(np.array([pulley_location[i], vertices_vis[pp_idx[i]]]), color='green')
    plotter.show_grid()
    plotter.show_axes()
    # make axis equal
    plotter.set_scale(1, 1, 1)
    plotter.show()

    # write each input to a pickle file in the folderName
    with open(pickleFilename, 'wb') as f:
        pickle.dump({
            'vertices': vertices,
            'tetrahedra': tetrahedra,
            'pp_idx': pp_idx,
            'pulley_location': pulley_location,
        }, f)
    

if __name__ == "__main__":
    pickleFilename = './models/robot_grasping_thin.pickle'
    robot_model = 'models/EE_grasping_thin.tet'
    pullpoints = np.array([[-71, 90, 0], [-71, -90, 0], [71, 90, 0], [71, -90, 0], [-71, 25, 3],[-71, -25, 3], [71, 25, 3] ,[71, -25, 3]]) * 1e-3
    # pullpoints = np.array([[-71, 90, 0], [-71, -90, 0], [71, 90, 0], [71, -90, 0], [-71, -25, 3],[-71, 25, 3], [71, -25, 3] ,[71, 25, 3]]) * 1e-3 # not crossing on top
    pullpoints = np.array([[-61, 90, 0], [-61, -90, 0], [61, 90, 0], [61, -90, 0], [-61, 25, 3],[-61, -25, 3], [61, 25, 3] ,[61, -25, 3]]) * 1e-3
    # pullpoints = np.array([[-61, 90, 0], [-61, -90, 0], [61, 90, 0], [61, -90, 0], [-61, -25, 3],[-61, 25, 3], [61, -25, 3] ,[61, 25, 3]]) * 1e-3 # not crossing on top
    ee_pos = np.array([[0,-125,0],[0,125,0]])*1e-3
    pulley_locations = np.array([[116,36,46], [116, 724, 46], [444, 36,46], [444,724, 46], [116,36,516], [116, 724, 516], [464,36,516], [464,724,516]]) * 1e-3
    generate_robot_description(pickleFilename, robot_model, pullpoints, pulley_locations)
    print(f"Robot description saved to {pickleFilename}")


    
