import pyvista as pv
import numpy as np


def validate_candidate_boundaries(vtk_file, x_candidates=[3.0, 5.0, 8.0, 10.0, 15.0],
                                  y_candidates=[2.0, 3.0, 5.0, 10.0]):
    """
    Evaluates candidate boundary locations based on field values and spatial derivatives.
    """
    print(f"Loading OpenFOAM dataset: {vtk_file}...")
    mesh = pv.read(vtk_file)
    z_coord = 0.05

    print("\n================================================================================")
    print("                      OUTLET BOUNDARY DIAGNOSTICS (x_max)")
    print("================================================================================")
    print(f"{'x_max':<8} | {'Max |p|':<10} | {'Max |dp/dx|':<12} | {'Max |du/dx|':<12} | Status")
    print("-" * 72)

    for x in x_candidates:
        # Sample two close slices to estimate numerical derivative dp/dx and du/dx
        dx = 0.05
        slice_main = mesh.sample_over_line([x, -10.0, z_coord], [x, 10.0, z_coord], resolution=400)
        slice_next = mesh.sample_over_line([x + dx, -10.0, z_coord], [x + dx, 10.0, z_coord], resolution=400)

        p_main = slice_main['p']
        p_next = slice_next['p']
        u_main = slice_main['U'][:, 0]
        u_next = slice_next['U'][:, 0]

        max_p = np.abs(p_main).max()
        max_dpdx = np.abs((p_next - p_main) / dx).max()
        max_dudx = np.abs((u_next - u_main) / dx).max()

        # Assessment based on physical tolerances
        if max_p < 0.005 and max_dpdx < 0.005:
            status = "EXCELLENT (Safe for PINN)"
        elif max_p < 0.01 and max_dpdx < 0.02:
            status = "ACCEPTABLE (Mild truncation risk)"
        else:
            status = "POOR (Will cause pressure distortion)"

        print(f"{x:<8.1f} | {max_p:<10.5f} | {max_dpdx:<12.5f} | {max_dudx:<12.5f} | {status}")

    print("\n================================================================================")
    print("                      FAR-FIELD BOUNDARY DIAGNOSTICS (y_max)")
    print("================================================================================")
    print(f"{'y_max':<8} | {'Max |p|':<10} | {'Max |U_y|':<10} | {'Max |dp/dy|':<12} | Status")
    print("-" * 72)

    for y in y_candidates:
        dy = 0.05
        slice_main = mesh.sample_over_line([-5.0, y, z_coord], [15.0, y, z_coord], resolution=500)
        slice_next = mesh.sample_over_line([-5.0, y + dy, z_coord], [15.0, y + dy, z_coord], resolution=500)

        p_main = slice_main['p']
        p_next = slice_next['p']
        v_main = slice_main['U'][:, 1]  # Vertical velocity

        max_p = np.abs(p_main).max()
        max_v = np.abs(v_main).max()
        max_dpdy = np.abs((p_next - p_main) / dy).max()

        if max_p < 0.005 and max_v < 0.005:
            status = "EXCELLENT (Safe for PINN)"
        elif max_p < 0.01 and max_v < 0.01:
            status = "ACCEPTABLE"
        else:
            status = "POOR (Blockage effect present)"

        print(f"{y:<8.1f} | {max_p:<10.5f} | {max_v:<10.5f} | {max_dpdy:<12.5f} | {status}")


# Run diagnostics on your OpenFOAM output
validate_candidate_boundaries("openFOAM/VTK/openFOAM_1871.vtk")