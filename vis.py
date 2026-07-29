import os
import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.interpolate import griddata
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device

# Reference scales for relative-error normalization. We normalize by a fixed
# freestream scale rather than the local field value, since local-relative
# error (|err| / |foam|) is singular wherever the truth field crosses zero
# (v on the wake centerline, p far downstream, u near the rear stagnation
# region). This is the standard CFD validation convention: velocity error as
# % of freestream, pressure error as % of freestream dynamic pressure.
REFERENCE_VELOCITY = 1.0  # U_inf, nondimensional
REFERENCE_PRESSURE = 0.5 * REFERENCE_VELOCITY ** 2  # q_inf, kinematic (rho=1)
RELATIVE_ERROR_FLOOR_PCT = 1e-3  # log-scale floor so contourf/LogNorm don't choke on exact zeros


def compare_foam_and_pinn(vtk_path, model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=200,
                           x_range=(-1.5, 5.0), y_range=(-1.5, 1.5), error_mode='relative'):
    print("Loading OpenFOAM VTK data...")
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]

    U_foam = mesh.cell_data['U']
    u_foam_data, v_foam_data = U_foam[:, 0], U_foam[:, 1]
    p_foam_data = mesh.cell_data['p']

    print("Loading PINN model...")
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    print("Interpolating OpenFOAM data onto grid...")
    points = np.column_stack((x_foam, y_foam))
    U_foam_grid = griddata(points, u_foam_data, (X, Y), method='linear')
    V_foam_grid = griddata(points, v_foam_data, (X, Y), method='linear')
    P_foam_grid = griddata(points, p_foam_data, (X, Y), method='linear')

    print("Evaluating PINN on grid...")
    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    with torch.no_grad():
        u_pinn, v_pinn, p_pinn = model(x_t, y_t)

    U_pinn_grid = u_pinn.cpu().numpy().reshape(X.shape)
    V_pinn_grid = v_pinn.cpu().numpy().reshape(X.shape)
    P_pinn_grid = p_pinn.cpu().numpy().reshape(X.shape)

    # Mask the interior of the airfoil in both fields
    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)

    for grid in [U_foam_grid, V_foam_grid, P_foam_grid, U_pinn_grid, V_pinn_grid, P_pinn_grid]:
        grid[is_inside] = np.nan

    if error_mode == 'relative':
        Err_U = 100.0 * np.abs(U_foam_grid - U_pinn_grid) / REFERENCE_VELOCITY
        Err_V = 100.0 * np.abs(V_foam_grid - V_pinn_grid) / REFERENCE_VELOCITY
        Err_P = 100.0 * np.abs(P_foam_grid - P_pinn_grid) / REFERENCE_PRESSURE
        err_label = 'Rel. Error (%)'
    elif error_mode == 'absolute':
        Err_U = np.abs(U_foam_grid - U_pinn_grid)
        Err_V = np.abs(V_foam_grid - V_pinn_grid)
        Err_P = np.abs(P_foam_grid - P_pinn_grid)
        err_label = 'Abs. Error'
    else:
        raise ValueError(f"error_mode must be 'relative' or 'absolute', got {error_mode!r}")

    print("Generating comparison plots...")
    fields = [
        (U_foam_grid, U_pinn_grid, Err_U, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V_foam_grid, V_pinn_grid, Err_V, 'Transverse Velocity (v)', 'RdBu_r'),
        (P_foam_grid, P_pinn_grid, Err_P, 'Pressure (p)', 'coolwarm'),
    ]

    poly_x, poly_y = airfoil_poly.exterior.xy

    err_col_title = 'Relative Error' if error_mode == 'relative' else 'Absolute Error'
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0], ['OpenFOAM (Truth)', 'PINN (Prediction)', err_col_title]):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (foam, pinn, err, title, cmap) in enumerate(fields):
        vmin = np.nanmin([foam, pinn])
        vmax = np.nanmax([foam, pinn])

        axes[i, 0].contourf(X, Y, foam, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_ylabel(title + '\n$y$', fontsize=12)

        cf1 = axes[i, 1].contourf(X, Y, pinn, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf1, ax=axes[i, :2], location='right', shrink=0.8)

        err_floor = RELATIVE_ERROR_FLOOR_PCT if error_mode == 'relative' else 1e-6
        err_plot = np.clip(err, err_floor, None)
        err_vmax = np.nanmax(err_plot)
        log_levels = np.logspace(np.log10(err_floor), np.log10(err_vmax), 50)
        cf2 = axes[i, 2].contourf(
            X, Y, err_plot, levels=log_levels, cmap='inferno',
            norm=LogNorm(vmin=err_floor, vmax=err_vmax)
        )
        fig.colorbar(cf2, ax=axes[i, 2], location='right', shrink=0.8, label=err_label)

        for j in range(3):
            axes[i, j].plot(poly_x, poly_y, color='black', linewidth=1.5)
            axes[i, j].fill(poly_x, poly_y, color='white')
            axes[i, j].set_aspect('equal')

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$', fontsize=12)

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/foam_vs_pinn_{tag}_Re{int(Re)}_{error_mode}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")

    rmse_u = np.sqrt(np.nanmean(Err_U ** 2))
    rmse_v = np.sqrt(np.nanmean(Err_V ** 2))
    rmse_p = np.sqrt(np.nanmean(Err_P ** 2))
    unit = '%' if error_mode == 'relative' else '(abs)'
    print(f"RMSE  u: {rmse_u:.4f}{unit}   v: {rmse_v:.4f}{unit}   p: {rmse_p:.4f}{unit}")

    plt.show()


if __name__ == "__main__":
    VTK_FILE = "data/openfoam_naca_case_1235.vtk"
    TAG = "0012"
    RE = 200.0
    PINN_MODEL = f"data/viscous_pinn_{TAG}_Re{int(RE)}.pth"

    compare_foam_and_pinn(
        vtk_path=VTK_FILE,
        model_path=PINN_MODEL,
        Re=RE,
        resolution=250,
        m=0.0,
        p=0.0,
        t=0.12
    )

    # VTK_FILE = "data/openFOAM_1218.vtk"
    # TAG = "2412"
    # RE = 200.0
    # PINN_MODEL = f"data/viscous_pinn_{TAG}_Re{int(RE)}.pth"
    #
    # compare_foam_and_pinn(
    #     vtk_path=VTK_FILE,
    #     model_path=PINN_MODEL,
    #     Re=RE,
    #     resolution=250,
    #     m=0.02,  # <--- Added!
    #     p=0.4,   # <--- Added!
    #     t=0.12
    # )