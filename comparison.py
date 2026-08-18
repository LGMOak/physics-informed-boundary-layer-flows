import os
import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import shapely

# Pull the network architecture directly from your PINN branch
from naca_pinn import ViscousPINN, generate_naca_polygon, device


def _airfoil_outline(m, p, t, num_points=600):
    _, _, poly = generate_naca_polygon(num_points=num_points, m=m, p=p, t=t)
    return poly


def run_thesis_comparison(vtk_path, model_unif_path, model_rej_path, Re=200.0,
                          m=0.0, p=0.0, t=0.12, resolution=250,
                          x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    # 1. Load OpenFOAM Truth
    print(f"Loading OpenFOAM Truth Data from {vtk_path}...")
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]
    U_foam = mesh.cell_data['U']
    u_foam_data, v_foam_data = U_foam[:, 0], U_foam[:, 1]
    p_foam_data = mesh.cell_data['p']

    # 2. Setup Evaluation Grid
    print("Interpolating OpenFOAM data onto standard grid...")
    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)
    x_flat, y_flat = X.flatten(), Y.flatten()

    points = np.column_stack((x_foam, y_foam))
    U_foam_grid = griddata(points, u_foam_data, (X, Y), method='linear')
    V_foam_grid = griddata(points, v_foam_data, (X, Y), method='linear')
    P_foam_grid = griddata(points, p_foam_data, (X, Y), method='linear')

    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    # 3. Evaluate Uniform+RAD Model
    print(f"Evaluating Uniform+RAD Model: {model_unif_path}")
    model_unif = ViscousPINN(Re=Re).to(device)
    model_unif.load_state_dict(torch.load(model_unif_path, map_location=device))
    model_unif.eval()

    with torch.no_grad():
        u_unif, v_unif, p_unif = model_unif(x_t, y_t)
    U_unif_grid = u_unif.cpu().numpy().reshape(X.shape)
    V_unif_grid = v_unif.cpu().numpy().reshape(X.shape)
    P_unif_grid = p_unif.cpu().numpy().reshape(X.shape)

    # 4. Evaluate Rejection Sampling Model
    print(f"Evaluating Rejection Sampling Model: {model_rej_path}")
    model_rej = ViscousPINN(Re=Re).to(device)
    model_rej.load_state_dict(torch.load(model_rej_path, map_location=device))
    model_rej.eval()

    with torch.no_grad():
        u_rej, v_rej, p_rej = model_rej(x_t, y_t)
    U_rej_grid = u_rej.cpu().numpy().reshape(X.shape)
    V_rej_grid = v_rej.cpu().numpy().reshape(X.shape)
    P_rej_grid = p_rej.cpu().numpy().reshape(X.shape)

    # 5. Mask Airfoil Interior to prevent false errors inside the wing
    print("Masking airfoil interior...")
    poly = _airfoil_outline(m, p, t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_points).reshape(X.shape)

    for grid in [U_foam_grid, V_foam_grid, P_foam_grid,
                 U_unif_grid, V_unif_grid, P_unif_grid,
                 U_rej_grid, V_rej_grid, P_rej_grid]:
        grid[is_inside] = np.nan

    # 6. Calculate Absolute Errors
    Err_U_unif = np.abs(U_foam_grid - U_unif_grid)
    Err_V_unif = np.abs(V_foam_grid - V_unif_grid)
    Err_P_unif = np.abs(P_foam_grid - P_unif_grid)

    Err_U_rej = np.abs(U_foam_grid - U_rej_grid)
    Err_V_rej = np.abs(V_foam_grid - V_rej_grid)
    Err_P_rej = np.abs(P_foam_grid - P_rej_grid)

    # --- TERMINAL OUTPUT FOR THESIS TABLE ---
    print("\n" + "=" * 55)
    print(" FINAL THESIS RMSE COMPARISON ".center(55))
    print("=" * 55)
    print(f"{'Variable':<10} | {'Uniform + RAD':<18} | {'Rejection Sampling':<18}")
    print("-" * 55)
    print(f"{'u':<10} | {np.sqrt(np.nanmean(Err_U_unif ** 2)):<18.6f} | {np.sqrt(np.nanmean(Err_U_rej ** 2)):<18.6f}")
    print(f"{'v':<10} | {np.sqrt(np.nanmean(Err_V_unif ** 2)):<18.6f} | {np.sqrt(np.nanmean(Err_V_rej ** 2)):<18.6f}")
    print(f"{'p':<10} | {np.sqrt(np.nanmean(Err_P_unif ** 2)):<18.6f} | {np.sqrt(np.nanmean(Err_P_rej ** 2)):<18.6f}")
    print("=" * 55 + "\n")

    # 7. Generate Thesis Figure
    print("Generating comparison plots...")
    fields = [
        (U_foam_grid, Err_U_unif, Err_U_rej, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V_foam_grid, Err_V_unif, Err_V_rej, 'Transverse Velocity (v)', 'RdBu_r'),
        (P_foam_grid, Err_P_unif, Err_P_rej, 'Pressure (p)', 'coolwarm'),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18, 12), sharex=True, sharey=True)

    col_headers = ['OpenFOAM (Truth)', 'Abs. Error (Uniform + RAD)', 'Abs. Error (Rejection Sampling)']
    for ax, col_title in zip(axes[0], col_headers):
        ax.set_title(col_title, fontsize=14, fontweight='bold')

    poly_x, poly_y = poly.exterior.xy

    for i, (foam, err_unif, err_rej, title, cmap) in enumerate(fields):
        # Plot OpenFOAM Truth
        vmin, vmax = np.nanmin(foam), np.nanmax(foam)
        cf_foam = axes[i, 0].contourf(X, Y, foam, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_ylabel(title + '\n$y$', fontsize=12)
        fig.colorbar(cf_foam, ax=axes[i, 0], location='right', shrink=0.8)

        # Determine shared error scale to make the visual comparison fair
        # Capping at the 99.5th percentile prevents a single pixel from ruining the color scale
        err_vmax = max(np.nanpercentile(err_unif, 99.5), np.nanpercentile(err_rej, 99.5))
        err_levels = np.linspace(0, err_vmax, 50)

        # Plot Uniform Error
        cf_unif = axes[i, 1].contourf(X, Y, err_unif, levels=err_levels, cmap='inferno', vmin=0, vmax=err_vmax,
                                      extend='max')
        fig.colorbar(cf_unif, ax=axes[i, 1], location='right', shrink=0.8)

        # Plot Rejection Error
        cf_rej = axes[i, 2].contourf(X, Y, err_rej, levels=err_levels, cmap='inferno', vmin=0, vmax=err_vmax,
                                     extend='max')
        fig.colorbar(cf_rej, ax=axes[i, 2], location='right', shrink=0.8)

        # Draw airfoil on all panels
        for j in range(3):
            axes[i, j].plot(poly_x, poly_y, color='black', linewidth=1.5)
            axes[i, j].fill(poly_x, poly_y, color='white')
            axes[i, j].set_aspect('equal')

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$', fontsize=12)

    os.makedirs('figures', exist_ok=True)
    out_path = 'figures/thesis_ab_test_comparison.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved Thesis Comparison Figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    TAG = "0012"
    RE = 200.0

    # NOTE: Ensure these paths exactly match what your A/B test script generated
    run_thesis_comparison(
        vtk_path="data/openfoam_naca_case_1235.vtk",
        model_unif_path=f"data/viscous_pinn_{TAG}_Re{int(RE)}_unif.pth",
        model_rej_path=f"data/viscous_pinn_{TAG}_Re{int(RE)}_rej.pth",
        Re=RE,
        resolution=250,
        x_range=(-2.0, 5.0),  # Matches your newly expanded training domain
        y_range=(-3.0, 3.0)
    )