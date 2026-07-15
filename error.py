import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import shapely

# Import your PINN setup
import naca_pinn
from naca_pinn import ViscousPINN, get_velocity_pressure, generate_naca_polygon

device = naca_pinn.device


def compare_foam_and_pinn(vtk_path, model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=200):
    print("Loading OpenFOAM VTK data...")
    # 1. Load OpenFOAM Data
    mesh = pv.read(vtk_path)

    # Extract cell centers and data
    centers = mesh.cell_centers().points
    x_foam = centers[:, 0]
    y_foam = centers[:, 1]

    # OpenFOAM vectors are usually (N, 3)
    U_foam = mesh.cell_data['U']
    u_foam_data = U_foam[:, 0]
    v_foam_data = U_foam[:, 1]

    # Pressure (OpenFOAM kinematic pressure p / rho)
    p_foam_data = mesh.cell_data['p']

    print("Loading PINN Model...")
    # 2. Load PINN Data
    model = ViscousPINN(Re=Re, m=m, p=p, t=t).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Create a common 2D grid for comparison
    x_grid = np.linspace(-1, 2, resolution)
    y_grid = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    # Interpolate OpenFOAM unstructured data onto the 2D grid
    print("Interpolating OpenFOAM data onto grid...")
    points = np.column_stack((x_foam, y_foam))
    U_foam_grid = griddata(points, u_foam_data, (X, Y), method='linear')
    V_foam_grid = griddata(points, v_foam_data, (X, Y), method='linear')
    P_foam_grid = griddata(points, p_foam_data, (X, Y), method='linear')

    # Evaluate PINN on the same 2D grid
    print("Evaluating PINN on grid...")
    x_flat = X.flatten()
    y_flat = Y.flatten()

    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    _, u_pinn, v_pinn, p_pinn = get_velocity_pressure(model, x_t, y_t)

    U_pinn_grid = u_pinn.detach().cpu().numpy().reshape(X.shape)
    V_pinn_grid = v_pinn.detach().cpu().numpy().reshape(X.shape)
    P_pinn_grid = p_pinn.detach().cpu().numpy().reshape(X.shape)

    # 4. Mask the interior of the airfoil
    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)

    for grid in [U_foam_grid, V_foam_grid, P_foam_grid, U_pinn_grid, V_pinn_grid, P_pinn_grid]:
        grid[is_inside] = np.nan

    # 5. Calculate Absolute Errors
    Err_U = np.abs(U_foam_grid - U_pinn_grid)
    Err_V = np.abs(V_foam_grid - V_pinn_grid)
    Err_P = np.abs(P_foam_grid - P_pinn_grid)

    # 6. Plotting
    print("Generating comparison plots...")
    fields = [
        (U_foam_grid, U_pinn_grid, Err_U, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V_foam_grid, V_pinn_grid, Err_V, 'Transverse Velocity (v)', 'RdBu_r'),
        (P_foam_grid, P_pinn_grid, Err_P, 'Pressure (p)', 'coolwarm')
    ]

    poly_x, poly_y = airfoil_poly.exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    cols = ['OpenFOAM (Truth)', 'PINN (Prediction)', 'Absolute Error']

    for ax, col in zip(axes[0], cols):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (foam, pinn, err, title, cmap) in enumerate(fields):
        # Calculate shared color limits for FOAM and PINN
        vmin = min(np.nanmin(foam), np.nanmin(pinn))
        vmax = max(np.nanmax(foam), np.nanmax(pinn))

        # FOAM
        cf0 = axes[i, 0].contourf(X, Y, foam, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_ylabel(title + '\n$y$', fontsize=12)

        # PINN
        cf1 = axes[i, 1].contourf(X, Y, pinn, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf1, ax=axes[i, :2], location='right', shrink=0.8)

        # ERROR
        cf2 = axes[i, 2].contourf(X, Y, err, levels=50, cmap='inferno')
        fig.colorbar(cf2, ax=axes[i, 2], location='right', shrink=0.8, label='Error')

        # Draw Airfoil
        for j in range(3):
            axes[i, j].plot(poly_x, poly_y, color='black', linewidth=1.5)
            axes[i, j].fill(poly_x, poly_y, color='white')

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$', fontsize=12)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Update these paths based on your actual file names
    VTK_FILE = "data/openfoam_naca_case_1235.vtk"
    PINN_MODEL = "data/viscous_pinn_0012_Re200.pth"

    compare_foam_and_pinn(
        vtk_path=VTK_FILE,
        model_path=PINN_MODEL,
        Re=200.0,
        resolution=250  # Increase for sharper plots
    )