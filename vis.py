import os
import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device


def compare_foam_and_pinn(vtk_path, model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=200,
                           x_range=(-2, 5.0), y_range=(-3, 3)):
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

    Err_U = np.abs(U_foam_grid - U_pinn_grid)
    Err_V = np.abs(V_foam_grid - V_pinn_grid)
    Err_P = np.abs(P_foam_grid - P_pinn_grid)

    print("Generating comparison plots...")
    fields = [
        (U_foam_grid, U_pinn_grid, Err_U, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V_foam_grid, V_pinn_grid, Err_V, 'Transverse Velocity (v)', 'RdBu_r'),
        (P_foam_grid, P_pinn_grid, Err_P, 'Pressure (p)', 'coolwarm'),
    ]

    poly_x, poly_y = airfoil_poly.exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0], ['OpenFOAM (Truth)', 'PINN (Prediction)', 'Absolute Error']):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (foam, pinn, err, title, cmap) in enumerate(fields):
        vmin = np.nanmin([foam, pinn])
        vmax = np.nanmax([foam, pinn])

        axes[i, 0].contourf(X, Y, foam, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_ylabel(title + '\n$y$', fontsize=12)

        cf1 = axes[i, 1].contourf(X, Y, pinn, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf1, ax=axes[i, :2], location='right', shrink=0.8)

        cf2 = axes[i, 2].contourf(X, Y, err, levels=50, cmap='inferno')
        fig.colorbar(cf2, ax=axes[i, 2], location='right', shrink=0.8, label='Abs. Error')

        for j in range(3):
            axes[i, j].plot(poly_x, poly_y, color='black', linewidth=1.5)
            axes[i, j].fill(poly_x, poly_y, color='white')
            axes[i, j].set_aspect('equal')

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$', fontsize=12)

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/foam_vs_pinn_{tag}_Re{int(Re)}_unif.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")

    rmse_u = np.sqrt(np.nanmean(Err_U ** 2))
    rmse_v = np.sqrt(np.nanmean(Err_V ** 2))
    rmse_p = np.sqrt(np.nanmean(Err_P ** 2))
    print(f"RMSE  u: {rmse_u:.4f}   v: {rmse_v:.4f}   p: {rmse_p:.4f}")

    def nrmse(foam_grid, pinn_grid):
        valid = ~np.isnan(foam_grid) & ~np.isnan(pinn_grid)
        rmse = np.sqrt(np.mean((foam_grid[valid] - pinn_grid[valid]) ** 2))
        val_range = np.max(foam_grid[valid]) - np.min(foam_grid[valid])
        return rmse / val_range if val_range > 0 else np.nan

    l2_u = nrmse(U_foam_grid, U_pinn_grid)
    l2_v = nrmse(V_foam_grid, V_pinn_grid)
    l2_p = nrmse(P_foam_grid, P_pinn_grid)

    print(f"NRMSE         u: {l2_u:.4%}   v: {l2_v:.4%}   p: {l2_p:.4%}")

    plt.show()


if __name__ == "__main__":
    VTK_FILE = "data/openFOAM_2487.vtk"
    TAG = "0012"
    RE = 200.0
    PINN_MODEL = f"data/viscous_pinn_{TAG}_Re{int(RE)}_unif.pth"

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