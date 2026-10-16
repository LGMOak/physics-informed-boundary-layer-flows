import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from scipy.interpolate import griddata
from matplotlib.ticker import FormatStrFormatter
import shapely
import time

from naca_operator import ViscousOperator, generate_naca_polygon, device
from naca_pinn import ViscousPINN

def nrmse(pred, truth):
    mask = ~(np.isnan(pred) | np.isnan(truth))
    err = pred[mask] - truth[mask]
    rmse = np.sqrt(np.mean(err ** 2))
    denom = np.nanmax(truth[mask]) - np.nanmin(truth[mask])
    return rmse, rmse / (denom + 1e-12)

def l_inf_error(pred, truth):
    mask = ~(np.isnan(pred) | np.isnan(truth))
    return np.nanmax(np.abs(pred[mask] - truth[mask]))

def evaluate_models_and_compare(vtk_path, pinn_path, op_path, test_alpha_deg=0.0,
                                m=0.0, p=0.0, t=0.12, resolution=250,
                                x_range=(-2, 5.0), y_range=(-3, 3)):
    print(f"Loading OpenFOAM Truth from {vtk_path}...")
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]
    u_foam_data, v_foam_data = mesh.cell_data['U'][:, 0], mesh.cell_data['U'][:, 1]
    p_foam_data = mesh.cell_data['p']

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    points = np.column_stack((x_foam, y_foam))
    U_foam = griddata(points, u_foam_data, (X, Y), method='linear')
    V_foam = griddata(points, v_foam_data, (X, Y), method='linear')
    P_foam = griddata(points, p_foam_data, (X, Y), method='linear')

    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)
    alpha_t = torch.full_like(x_t, float(np.deg2rad(test_alpha_deg)))

    # 1. Evaluate PINN
    print("Evaluating Single-Alpha PINN...")
    pinn = ViscousPINN(Re=200).to(device)
    pinn.load_state_dict(torch.load(pinn_path, map_location=device))
    pinn.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        u_pinn, v_pinn, p_pinn = pinn(x_t, y_t)
    pinn_time = (time.perf_counter() - t0) * 1000
    U_pinn, V_pinn, P_pinn = (out.cpu().numpy().reshape(X.shape) for out in (u_pinn, v_pinn, p_pinn))

    # 2. Evaluate Operator
    print("Evaluating Parametric Operator...")
    operator = ViscousOperator(alpha_min_deg=-6.0, alpha_max_deg=6.0).to(device)
    operator.load_state_dict(torch.load(op_path, map_location=device))
    operator.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        u_op, v_op, p_op = operator(alpha_t, x_t, y_t)
    op_time = (time.perf_counter() - t0) * 1000
    U_op, V_op, P_op = (out.cpu().numpy().reshape(X.shape) for out in (u_op, v_op, p_op))

    # 3. Mask interior of the airfoil
    _, _, poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    is_inside = shapely.contains(poly, shapely.points(x_flat, y_flat)).reshape(X.shape)

    for grid in [U_foam, V_foam, P_foam, U_pinn, V_pinn, P_pinn, U_op, V_op, P_op]:
        grid[is_inside] = np.nan

    # 4. Compute Metrics
    fields = {'u': (U_pinn, U_op, U_foam),
              'v': (V_pinn, V_op, V_foam),
              'p': (P_pinn, P_op, P_foam)}

    print(f"\n{'Metric':<18} | {'PINN':<15} | {'Operator':<15} | {'Difference'}")
    print("-" * 65)
    for k, (pred_p, pred_o, truth) in fields.items():
        nrmse_p = nrmse(pred_p, truth)[1] * 100
        nrmse_o = nrmse(pred_o, truth)[1] * 100

        linf_p = l_inf_error(pred_p, truth)
        linf_o = l_inf_error(pred_o, truth)

        print(f"{k} NRMSE (%)        | {nrmse_p:13.3f} % | {nrmse_o:13.3f} % | {nrmse_o - nrmse_p:+13.3f} %")
        print(f"{k} L_inf (Max Err)  | {linf_p:15.4f} | {linf_o:15.4f} | {linf_o - linf_p:+15.4f}")
        print("-" * 65)

    print(f"Inference Time     | {pinn_time:12.1f} ms | {op_time:12.1f} ms |")

    # 5. Plotting
    plot_error_comparison_2way(X, Y, poly,
                               U_foam, V_foam, P_foam,
                               U_pinn, V_pinn, P_pinn,
                               U_op, V_op, P_op)


def plot_error_comparison_2way(X, Y, poly, U_f, V_f, P_f, U_p, V_p, P_p, U_o, V_o, P_o):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

    err_pinn = [np.abs(U_p - U_f), np.abs(V_p - V_f), np.abs(P_p - P_f)]
    err_op = [np.abs(U_o - U_f), np.abs(V_o - V_f), np.abs(P_o - P_f)]

    titles = ['Streamwise Vel (u) Error', 'Transverse Vel (v) Error', 'Pressure (p) Error']
    poly_x, poly_y = poly.exterior.xy

    for col in range(3):
        vmax = max(np.nanpercentile(err_pinn[col], 98),
                   np.nanpercentile(err_op[col], 98))
        levels = np.linspace(0, vmax, 40)

        for row, err_data, row_title in zip([0, 1], [err_pinn, err_op], ["PINN", "Operator"]):
            ax = axes[row, col]
            cf = ax.contourf(X, Y, err_data[col], levels=levels, cmap='inferno', vmin=0, vmax=vmax, extend='max')
            ax.plot(poly_x, poly_y, color='white', linewidth=1.5)
            ax.fill(poly_x, poly_y, color='black')
            ax.set_aspect('equal')

            if row == 0:
                ax.set_title(titles[col], fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f"{row_title}\n$y$", fontsize=12, fontweight='bold')
            if row == 1:
                ax.set_xlabel('$x$', fontsize=12)

            cb = fig.colorbar(cf, ax=ax, location='right', shrink=0.8)
            cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

    plt.suptitle("Spatial Error Comparison: PINN vs. Operator (AoA = 0°)", fontsize=16)
    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/pinn_vs_operator_error.png", dpi=200, bbox_inches='tight')
    print("Saved comparison figure to figures/pinn_vs_operator_error.png")
    plt.show()


if __name__ == "__main__":
    VTK_PATH = "openFOAM/results/run_alpha_0.vtk"
    PINN = "data/viscous_pinn_0012_Re200_full_coverage.pth"
    OPERATOR = "data/operator_minibatch_0012.pth"

    evaluate_models_and_compare(VTK_PATH, PINN, OPERATOR, test_alpha_deg=0.0)