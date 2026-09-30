import os
import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, load_wall_pressure_values, device

FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# 1. Added Unsupervised and updated Sparse to 13
RUN_CONFIGS = {
    "Unsupervised": "unsupervised_coverage",
    "Sparse Coverage": "sparse_13_coverage",
    "Full Coverage": "full_coverage",
}

FIELD_LABELS = ["u", "v", "p"]


def run_tag(m, p, t, Re, suffix):
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    return f"{tag}_Re{int(Re)}_{suffix}"


def evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution=250,
                          x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]

    U_foam = mesh.cell_data['U']
    u_foam_data, v_foam_data = U_foam[:, 0], U_foam[:, 1]
    p_foam_data = mesh.cell_data['p']

    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    points = np.column_stack((x_foam, y_foam))
    foam_grids = {
        'u': griddata(points, u_foam_data, (X, Y), method='linear'),
        'v': griddata(points, v_foam_data, (X, Y), method='linear'),
        'p': griddata(points, p_foam_data, (X, Y), method='linear'),
    }

    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    with torch.no_grad():
        u_pinn, v_pinn, p_pinn = model(x_t, y_t)

    pinn_grids = {
        'u': u_pinn.cpu().numpy().reshape(X.shape),
        'v': v_pinn.cpu().numpy().reshape(X.shape),
        'p': p_pinn.cpu().numpy().reshape(X.shape),
    }

    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)

    for grid in list(foam_grids.values()) + list(pinn_grids.values()):
        grid[is_inside] = np.nan

    def nrmse(foam_grid, pinn_grid):
        valid = ~np.isnan(foam_grid) & ~np.isnan(pinn_grid)
        rmse = np.sqrt(np.mean((foam_grid[valid] - pinn_grid[valid]) ** 2))
        val_range = np.max(foam_grid[valid]) - np.min(foam_grid[valid])
        return rmse / val_range if val_range > 0 else np.nan

    err_grids = {f: np.abs(foam_grids[f] - pinn_grids[f]) for f in FIELD_LABELS}
    rmse = {f: np.sqrt(np.nanmean(err_grids[f] ** 2)) for f in FIELD_LABELS}
    nrmse_vals = {f: nrmse(foam_grids[f], pinn_grids[f]) for f in FIELD_LABELS}
    linf = {f: np.nanmax(err_grids[f]) for f in FIELD_LABELS}

    return {
        'X': X, 'Y': Y,
        'foam': foam_grids, 'pinn': pinn_grids, 'err': err_grids,
        'rmse': rmse, 'nrmse': nrmse_vals, 'linf': linf,
        'airfoil_poly': airfoil_poly,
    }


def plot_field_comparison(result, label, file_suffix, m, p, t, Re):
    X, Y = result['X'], result['Y']
    airfoil_poly = result['airfoil_poly']
    poly_x, poly_y = airfoil_poly.exterior.xy

    field_meta = [
        ('u', 'Streamwise Velocity (u)', 'RdYlBu_r'),
        ('v', 'Transverse Velocity (v)', 'RdBu_r'),
        ('p', 'Pressure (p)', 'coolwarm'),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0], ['OpenFOAM (Truth)', 'PINN (Prediction)', 'Absolute Error']):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (key, title, cmap) in enumerate(field_meta):
        foam, pinn, err = result['foam'][key], result['pinn'][key], result['err'][key]
        vmin, vmax = np.nanmin([foam, pinn]), np.nanmax([foam, pinn])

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

    nrmse = result['nrmse']
    fig.suptitle(
        f"{label} | NRMSE u={nrmse['u']:.2%} v={nrmse['v']:.2%} p={nrmse['p']:.2%}",
        fontsize=13, y=1.01
    )

    out_path = f"{FIGURES_DIR}/foam_vs_pinn_{run_tag(m, p, t, Re, file_suffix)}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_sensor_placement_grid(vtk_path, configs, m=0.0, p=0.0, t=0.12, suffix="0012"):
    xb, yb, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = np.append(xb.cpu().numpy().flatten(), xb.cpu().numpy().flatten()[0])
    yb_plot = np.append(yb.cpu().numpy().flatten(), yb.cpu().numpy().flatten()[0])

    fig, axes = plt.subplots(1, len(configs), figsize=(6 * len(configs), 4), sharey=True)
    if len(configs) == 1:
        axes = [axes]

    for ax, (label, n_sensors) in zip(axes, configs):
        if n_sensors == 0:
            x_sensors, y_sensors = [], []
        else:
            x_cfd, y_cfd, _ = load_wall_pressure_values(vtk_path, n_sensors=n_sensors)
            x_sensors = x_cfd.detach().cpu().numpy()
            y_sensors = y_cfd.detach().cpu().numpy()

        ax.plot(xb_plot, yb_plot, 'k-', linewidth=1.5)
        if len(x_sensors) > 0:
            ax.scatter(x_sensors, y_sensors, color='red', s=50, zorder=5)
        ax.set_title(f"{label}\n(n={len(x_sensors)})", fontsize=11)
        ax.set_xlabel("x/c")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("y")
    out_path = f"{FIGURES_DIR}/sensor_placement_comparison_{suffix}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_nrmse_summary(nrmse_data, suffix="0012"):
    labels = list(nrmse_data.keys())
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, field in enumerate(FIELD_LABELS):
        vals = [nrmse_data[l][field] * 100 for l in labels]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=f"${field}$")
        ax.bar_label(bars, fmt='%.1f%%', fontsize=9, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=11)
    ax.set_ylabel('NRMSE (%)', fontsize=12)
    ax.set_title('Field Reconstruction Error by Hybrid Strategy', fontsize=14)
    ax.legend(fontsize=11)
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.3, which='both')

    out_path = f"{FIGURES_DIR}/nrmse_hybrid_summary_{suffix}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_surface_cp(surface_vtk_path, model_paths, Re=200.0, suffix="0012"):
    mesh = pv.read(surface_vtk_path)
    centers = np.round(mesh.cell_centers().points[:, :2], 8)
    p_cell = np.asarray(mesh.cell_data['p']).reshape(-1)

    centers, ui = np.unique(centers, axis=0, return_index=True)
    p_cell = p_cell[ui]

    # 2. Mask the trailing edge exactly like the training script
    skin_mask = centers[:, 0] < 0.99
    x_skin = centers[skin_mask, 0]
    y_skin = centers[skin_mask, 1]
    cp_foam = p_cell[skin_mask] / 0.5

    top_mask = y_skin >= 0
    bot_mask = ~top_mask

    sort_top = np.argsort(x_skin[top_mask])
    sort_bot = np.argsort(x_skin[bot_mask])

    x_top, cp_foam_top = x_skin[top_mask][sort_top], cp_foam[top_mask][sort_top]
    x_bot, cp_foam_bot = x_skin[bot_mask][sort_bot], cp_foam[bot_mask][sort_bot]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_top, cp_foam_top, 'k-', linewidth=2.5, label="OpenFOAM (Upper)")
    ax.plot(x_bot, cp_foam_bot, 'k--', linewidth=2.5, label="OpenFOAM (Lower)")

    colors = ['tab:blue', 'tab:orange', 'tab:green']
    cp_rmses = {}

    for idx, (label, model_path) in enumerate(model_paths.items()):
        if not os.path.exists(model_path):
            continue
        model = ViscousPINN(Re=Re).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        with torch.no_grad():
            _, _, p_top = model(torch.tensor(x_top, dtype=torch.float32).view(-1, 1).to(device),
                                torch.tensor(y_skin[top_mask][sort_top], dtype=torch.float32).view(-1, 1).to(device))
            _, _, p_bot = model(torch.tensor(x_bot, dtype=torch.float32).view(-1, 1).to(device),
                                torch.tensor(y_skin[bot_mask][sort_bot], dtype=torch.float32).view(-1, 1).to(device))

        cp_pinn_top = (p_top.cpu().numpy().flatten()) / 0.5
        cp_pinn_bot = (p_bot.cpu().numpy().flatten()) / 0.5

        # 3. Calculate exact Cp RMSE
        err_sq = np.concatenate(((cp_foam_top - cp_pinn_top) ** 2, (cp_foam_bot - cp_pinn_bot) ** 2))
        cp_rmses[label] = np.sqrt(np.mean(err_sq))

        ax.plot(x_top, cp_pinn_top, color=colors[idx % len(colors)], label=f"{label} (Upper)")
        ax.plot(x_bot, cp_pinn_bot, color=colors[idx % len(colors)], linestyle='--')

    ax.invert_yaxis()
    ax.set_xlabel('$x/c$', fontsize=12)
    ax.set_ylabel('$C_p$', fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.savefig(f"{FIGURES_DIR}/cp_hybrid_comparison_{suffix}.png", dpi=200, bbox_inches='tight')
    plt.close(fig)

    return cp_rmses


def compare_all_methods(vtk_path, surface_vtk_path, m=0.0, p=0.0, t=0.12, Re=200.0, resolution=200, suffix="0012"):
    nrmse_data = {}
    valid_model_paths = {}

    print(f"\n{'=' * 50}\nEvaluating NACA {suffix}\n{'=' * 50}")

    for label, config_suffix in RUN_CONFIGS.items():
        tag = run_tag(m, p, t, Re, config_suffix)
        model_path = f"data/viscous_pinn_{tag}.pth"

        if not os.path.exists(model_path):
            print(f"Skipping {label}: {model_path} not found.")
            continue

        result = evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution)
        plot_field_comparison(result, label, config_suffix, m, p, t, Re)

        nrmse_data[label] = result['nrmse']
        valid_model_paths[label] = model_path

    cp_rmses = {}
    if valid_model_paths:
        cp_rmses = plot_surface_cp(surface_vtk_path, valid_model_paths, Re=Re, suffix=suffix)

    if nrmse_data:
        plot_nrmse_summary(nrmse_data, suffix=suffix)

    # 4. Print unified statistical table for thesis
    print(f"\n--- Final Statistics Table (NACA {suffix}) ---")
    print(f"{'Method':<18} | {'u NRMSE':<10} | {'v NRMSE':<10} | {'p NRMSE':<10} | {'Cp RMSE':<10}")
    print("-" * 65)
    for label in valid_model_paths.keys():
        u_err = f"{nrmse_data[label]['u'] * 100:.2f}%"
        v_err = f"{nrmse_data[label]['v'] * 100:.2f}%"
        p_err = f"{nrmse_data[label]['p'] * 100:.2f}%"
        cp_err = f"{cp_rmses.get(label, np.nan):.4f}"
        print(f"{label:<18} | {u_err:<10} | {v_err:<10} | {p_err:<10} | {cp_err:<10}")


if __name__ == "__main__":
    VTK_FILE_0012 = "data/openFOAM_3497.vtk"
    SURFACE_VTK_0012 = "data/airfoil_3497.vtk"

    plot_sensor_placement_grid(
        SURFACE_VTK_0012,
        configs=[
            ("Unsupervised", 0),
            ("Sparse Coverage", 13),
            ("Full Coverage", None),
        ],
        suffix="0012"
    )

    compare_all_methods(
        vtk_path=VTK_FILE_0012,
        surface_vtk_path=SURFACE_VTK_0012,
        m=0.0, p=0.0, t=0.12,
        Re=200.0,
        resolution=250,
        suffix="0012"
    )

    VTK_FILE_2412 = "data/openFOAM_3715.vtk"
    SURFACE_VTK_2412 = "data/airfoil_3715.vtk"

    plot_sensor_placement_grid(
        SURFACE_VTK_2412,
        configs=[
            ("Unsupervised", 0),
            ("Sparse Coverage", 13),
            ("Full Coverage", None),
        ],
        m=0.02, p=0.4, t=0.12,
        suffix="2412"
    )

    compare_all_methods(
        vtk_path=VTK_FILE_2412,
        surface_vtk_path=SURFACE_VTK_2412,
        m=0.02, p=0.4, t=0.12,
        Re=200.0,
        resolution=250,
        suffix="2412"
    )