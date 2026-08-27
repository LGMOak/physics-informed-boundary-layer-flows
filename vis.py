import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import pyvista as pv
from scipy.interpolate import griddata
from matplotlib.ticker import FormatStrFormatter
import shapely

from naca_operator import (ViscousOperator, generate_naca_polygon, device,
                            generate_collocation_points, generate_outer_boundaries,
                            compute_loss)

REFERENCE_VELOCITY = 1.0
REFERENCE_PRESSURE = 0.5 * REFERENCE_VELOCITY ** 2


def _airfoil_outline(m, p, t, num_points=600):
    _, _, poly = generate_naca_polygon(num_points=num_points, m=m, p=p, t=t)
    return poly


def _draw_airfoil(ax, poly, alpha_deg=0.0):
    px, py = np.array(poly.exterior.xy)

    # Rotate the airfoil to match the wind-tunnel frame
    theta = np.deg2rad(-alpha_deg)
    px_rot = px * np.cos(theta) - py * np.sin(theta)
    py_rot = px * np.sin(theta) + py * np.cos(theta)

    ax.plot(px_rot, py_rot, color='black', linewidth=1.0)
    ax.fill(px_rot, py_rot, color='white', zorder=5)


def evaluate_alpha_sweep(model_path, tag, m=0.0, p=0.0, t=0.12,
                         alpha_min=-5.0, alpha_max=5.0, n_test=10,
                         n_coloc=60000, n_bnd=2000, n_outer=6000):
    """
    Post-hoc alpha-sweep loss summary for an ALREADY-TRAINED checkpoint.
    Regenerates fresh collocation/boundary points (cheap, geometry-only,
    doesn't depend on training state) and evaluates compute_loss at n_test
    AoA values, reporting best/worst/mean case. No retraining needed.
    """
    alpha_min_rad, alpha_max_rad = np.deg2rad(alpha_min), np.deg2rad(alpha_max)

    print("Loading operator model...")
    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("Regenerating evaluation points...")
    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(n_bnd, m, p, t)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(n_outer)
    x_coloc, y_coloc = generate_collocation_points(n_coloc, airfoil_poly)

    test_alphas = torch.linspace(alpha_min_rad, alpha_max_rad, steps=n_test).to(device)
    val_losses_by_alpha = []
    total_val_loss = 0.0

    for val_alpha in test_alphas:
        a = val_alpha.item()
        alpha_coloc = torch.full((x_coloc.shape[0], 1), a, device=device)
        alpha_bnd = torch.full((x_bnd.shape[0], 1), a, device=device)
        alpha_in = torch.full((x_in.shape[0], 1), a, device=device)
        alpha_slip = torch.full((x_ceil.shape[0], 1), a, device=device)
        alpha_out = torch.full((x_out.shape[0], 1), a, device=device)

        val_loss, val_terms = compute_loss(
            model, alpha_coloc, x_coloc, y_coloc,
            alpha_in, x_in, y_in,
            alpha_slip, x_ceil, y_ceil, x_floor, y_floor,
            alpha_out, x_out, y_out,
            alpha_bnd, x_bnd, y_bnd
        )
        deg = np.rad2deg(a)
        print(f"alpha = {deg:5.2f} deg | Loss: {val_loss.item():.6f} | PDE: {val_terms['PDE']:.5f}")
        total_val_loss += val_loss.item()
        val_losses_by_alpha.append((deg, val_loss.item()))

    val_losses_by_alpha.sort(key=lambda pair: pair[1])
    best_alpha, best_loss = val_losses_by_alpha[0]
    worst_alpha, worst_loss = val_losses_by_alpha[-1]
    mean_loss = total_val_loss / len(test_alphas)

    print(f"\n--- Validation Summary Across AoA Spectrum ({tag}) ---")
    print(f"Best  case: alpha={best_alpha:5.2f} deg | Loss: {best_loss:.6f}")
    print(f"Worst case: alpha={worst_alpha:5.2f} deg | Loss: {worst_loss:.6f}")
    print(f"Mean  case (all {n_test} alphas): {mean_loss:.6f}")

    return {'best': (best_alpha, best_loss), 'worst': (worst_alpha, worst_loss), 'mean': mean_loss}


# ---------------------------------------------------------------------------
# 1. Field sweep across AoA (pure operator output)
# ---------------------------------------------------------------------------

def plot_field_sweep(model_path, alpha_list, tag, m=0.0, p=0.0, t=0.12,
                     alpha_min=-5.0, alpha_max=5.0,
                     x_range=(-2, 5.0), y_range=(-3, 3),
                     resolution=200, save_dir='figures', rotate_view=True):
    """
    Evaluate the trained operator at several AoA values and plot u, v, p fields.
    If rotate_view is True, it applies a 2D rotation to level the freestream.
    """
    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    poly = _airfoil_outline(m, p, t)

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)
    x_flat, y_flat = X.flatten(), Y.flatten()

    test_pts = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_pts).reshape(X.shape)

    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    fields_by_alpha = {}
    with torch.no_grad():
        for alpha_deg in alpha_list:
            alpha_rad = np.deg2rad(alpha_deg)
            alpha_t = torch.full_like(x_t, float(alpha_rad))
            u, v, p_ = model(alpha_t, x_t, y_t)

            U = u.cpu().numpy().reshape(X.shape)
            V = v.cpu().numpy().reshape(X.shape)
            P = p_.cpu().numpy().reshape(X.shape)

            for grid in (U, V, P):
                grid[is_inside] = np.nan

            fields_by_alpha[alpha_deg] = (U, V, P)

    n = len(alpha_list)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n), sharex=True, sharey=True)
    if n == 1:
        axes = axes[None, :]

    col_titles = ['Streamwise velocity (u)', 'Transverse velocity (v)', 'Pressure (p)']
    cmaps = ['RdYlBu_r', 'RdBu_r', 'coolwarm']
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=13, fontweight='bold')

    for row, alpha_deg in enumerate(alpha_list):
        U, V, P = fields_by_alpha[alpha_deg]

        # Apply viewpoint rotation if requested
        if rotate_view:
            theta = np.deg2rad(-alpha_deg)
            X_plot = X * np.cos(theta) - Y * np.sin(theta)
            Y_plot = X * np.sin(theta) + Y * np.cos(theta)
            U_plot = U * np.cos(theta) - V * np.sin(theta)
            V_plot = U * np.sin(theta) + V * np.cos(theta)
        else:
            X_plot, Y_plot = X, Y
            U_plot, V_plot = U, V

        for col, (field, cmap) in enumerate(zip((U_plot, V_plot, P), cmaps)):
            vmax = np.nanmax(np.abs(field)) if col != 0 else np.nanmax(field)
            vmin = np.nanmin(field) if col == 0 else -vmax

            cf = axes[row, col].contourf(X_plot, Y_plot, field, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=axes[row, col], shrink=0.85)

            # Rotate airfoil polygon if view is rotated
            draw_alpha = alpha_deg if rotate_view else 0.0
            _draw_airfoil(axes[row, col], poly, alpha_deg=draw_alpha)

            axes[row, col].set_aspect('equal')

            # Lock the limits so the rotation doesn't warp the axes
            axes[row, col].set_xlim(*x_range)
            axes[row, col].set_ylim(*y_range)

        axes[row, 0].set_ylabel(f"AoA = {alpha_deg:.1f}°\n$y$", fontsize=11)

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$')

    os.makedirs(save_dir, exist_ok=True)
    out_path = f'{save_dir}/field_sweep_aoa_{tag}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 2. Operator vs OpenFOAM at fixed AoA
# ---------------------------------------------------------------------------

def compare_foam_and_operator(vtk_path, model_path, test_alpha_deg, tag,
                              m=0.0, p=0.0, t=0.12,
                              alpha_min=-5.0, alpha_max=5.0,
                              resolution=200,
                              x_range=(-2, 5.0), y_range=(-3, 3),
                              save_dir='figures'):
    """
    Compare against the OpenFOAM baseline at a fixed angle (0 degrees).
    """
    print("Loading OpenFOAM VTK data...")
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]
    U_foam = mesh.cell_data['U']
    u_foam_data, v_foam_data = U_foam[:, 0], U_foam[:, 1]
    p_foam_data = mesh.cell_data['p']

    print("Loading operator model...")
    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max).to(device)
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

    print(f"Evaluating operator at AoA={test_alpha_deg} on grid...")
    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    alpha_rad = np.deg2rad(test_alpha_deg)
    alpha_t = torch.full_like(x_t, float(alpha_rad))

    with torch.no_grad():
        u_pred, v_pred, p_pred = model(alpha_t, x_t, y_t)

    U_pred_grid = u_pred.cpu().numpy().reshape(X.shape)
    V_pred_grid = v_pred.cpu().numpy().reshape(X.shape)
    P_pred_grid = p_pred.cpu().numpy().reshape(X.shape)

    poly = _airfoil_outline(m, p, t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_points).reshape(X.shape)
    for grid in [U_foam_grid, V_foam_grid, P_foam_grid, U_pred_grid, V_pred_grid, P_pred_grid]:
        grid[is_inside] = np.nan

    Err_U = np.abs(U_foam_grid - U_pred_grid)
    Err_V = np.abs(V_foam_grid - V_pred_grid)
    Err_P = np.abs(P_foam_grid - P_pred_grid)

    fields = [
        (U_foam_grid, U_pred_grid, Err_U, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V_foam_grid, V_pred_grid, Err_V, 'Transverse Velocity (v)', 'RdBu_r'),
        (P_foam_grid, P_pred_grid, Err_P, 'Pressure (p)', 'coolwarm'),
    ]
    poly_x, poly_y = poly.exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0], ['OpenFOAM (Truth)', f'Operator (AoA={test_alpha_deg:.0f}°)', 'Abs. Error']):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (foam, pred, err, title, cmap) in enumerate(fields):
        vmin = np.nanmin([foam, pred])
        vmax = np.nanmax([foam, pred])
        field_levels = np.linspace(vmin, vmax, 51)

        axes[i, 0].contourf(X, Y, foam, levels=field_levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        axes[i, 0].set_ylabel(title + '\n$y$', fontsize=12)

        cf1 = axes[i, 1].contourf(X, Y, pred, levels=field_levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        cb1 = fig.colorbar(cf1, ax=axes[i, 1], location='right', shrink=0.8)
        cb1.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

        err_vmax = np.nanpercentile(err, 99)
        err_levels = np.linspace(0, err_vmax, 51)
        cf2 = axes[i, 2].contourf(X, Y, err, levels=err_levels, cmap='inferno',
                                  vmin=0, vmax=err_vmax, extend='max')
        cb2 = fig.colorbar(cf2, ax=axes[i, 2], location='right', shrink=0.8, label='Abs. Error')
        cb2.ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))

        for j in range(3):
            axes[i, j].plot(poly_x, poly_y, color='black', linewidth=1.5)
            axes[i, j].fill(poly_x, poly_y, color='white')
            axes[i, j].set_aspect('equal')

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$', fontsize=12)

    os.makedirs(save_dir, exist_ok=True)
    out_path = f'{save_dir}/operator_vs_foam_aoa_{tag}_a{int(test_alpha_deg)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")

    rmse_u = np.sqrt(np.nanmean(Err_U ** 2))
    rmse_v = np.sqrt(np.nanmean(Err_V ** 2))
    rmse_p = np.sqrt(np.nanmean(Err_P ** 2))
    print(f"RMSE  u: {rmse_u:.5f}   v: {rmse_v:.5f}   p: {rmse_p:.5f}")

    plt.show()


if __name__ == "__main__":
    TAG = "0012"
    ALPHA_MIN, ALPHA_MAX = -5.0, 5.0
    MODEL_PATH = f"data/aoa_operator_0012.pth"

    # Sweep angles from -5 to 5. Set rotate_view=False if you want to see the
    # airfoil fixed and velocity changing angles instead.
    plot_field_sweep(MODEL_PATH, alpha_list=[-5.0, 0.0, 5.0], tag=TAG,
                     m=0.0, p=0.0, t=0.12, alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX,
                     rotate_view=True)

    compare_foam_and_operator(
        vtk_path="data/openfoam_naca_case_1235.vtk",
        model_path=MODEL_PATH,
        test_alpha_deg=0.0,  # Compare only against the AoA=0 OpenFOAM data you have
        tag=TAG,
        m=0.0, p=0.0, t=0.12,
        alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX,
        resolution=250,
    )