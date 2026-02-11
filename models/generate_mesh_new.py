import pyvista as pv

def convert_vtk_to_tetrahedral_mesh(input_file, output_file, refine_level=1):
    """
    Converts a VTK file containing a mesh to a tetrahedral mesh, with an option to control mesh density.
    
    Parameters:
    - input_file: Path to the input VTK file.
    - output_file: Path to the output file.
    - refine_level: Integer that controls the density of the mesh. Higher values refine the mesh more.
    """
    # Load the VTK file
    mesh = pv.read(input_file)
    
    # Get cell types
    cell_types = mesh.celltypes

    # Extract tetrahedron cells (cell type 10 corresponds to tetrahedra)
    tetrahedra_cells = mesh.extract_cells(cell_types == 10)
    
    # # Refine the mesh if a refine level is provided
    # if refine_level > 1:
    #     # Refine the mesh using the pyvista `subdivide` method
    #     mesh = tetrahedra_cells.subdivide(n_levels=refine_level)
    # else:
    #     # Use the original mesh
    #     mesh = tetrahedra_cells


    # Get vertices and tetrahedron-vertex connectivity
    vertices = mesh.points
    tetrahedra = mesh.cells_dict[10]  # tetrahedron cell type is 10
    
    # Open the output file in write mode
    with open(output_file, 'w') as file:
        # Write the number of vertices and tetrahedra
        num_vertices = len(vertices)
        num_tetrahedra = len(tetrahedra)
        file.write(f"{num_vertices} {num_tetrahedra}\n")

        # Write the vertices positions
        for vertex in vertices:
            file.write(" ".join(map(str, vertex)) + "\n")
        
        # Write the tetrahedron-vertex matrix (4 vertices per tetrahedron)
        for tetra in tetrahedra:
            file.write(" ".join(map(str, tetra)) + "\n")

    print(f"Successfully converted to {output_file}")

    # visulize using pyvista
    plotter = pv.Plotter()
    # mesh2 = pv.PolyData(vertices)
    # mesh2.faces = np.hstack([[4, *tet] for tet in tetrahedra])  # Convert tet-vertices into a flat face list
    # plotter.add_mesh(mesh, show_edges=True)
    plotter.add_mesh(mesh, show_edges=True)
    plotter.show_grid()
    plotter.show_axes()
    # make axis equal
    plotter.set_scale(1, 1, 1)
    plotter.show()


# Example usage with mesh density control (refine_level = 2)
convert_vtk_to_tetrahedral_mesh('./models/EE_grasping_2_modeling.vtk', './models/EE_grasping_thin.tet', refine_level=2)
