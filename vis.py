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

# Define the models we want to compare based on your naca_pinn_4.py runs
RUN_CONFIGS = {
    "Rejection (Full CFD)": "rejection_weights_full",
    "Rejection (12 Taps, Linear)": "rejection_weights_taps12",
    "Rejection (12 Taps, Clustered)": "rejection_weights_taps12clustered",
}

FIELD_LABELS = ["u", "v", "p"]


def run_tag(m, p, t, Re, suffix):
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    return f"{tag}_Re{int(Re)}_{suffix}"


def evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution=250,
                          x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    """Interpolates OpenFOAM data and evaluates the PINN on a shared grid."""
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

    return {
        'X': X, 'Y': Y,
        'foam': foam_grids, 'pinn': pinn_grids, 'err': err_grids,
        'rmse': rmse, 'nrmse': nrmse_vals,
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
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_sensor_placement(vtk_path, n_sensors, m=0.0, p=0.0, t=0.12, label=None, tap_method='cosine'):
    """Visualise where the wall-pressure supervision taps land on the airfoil surface.
    Kept separate from training so it can be called standalone to sanity-check a tap
    layout (e.g. linear vs. cosine-clustered) before committing to a training run."""
    xb, yb, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = np.append(xb.cpu().numpy().flatten(), xb.cpu().numpy().flatten()[0])
    yb_plot = np.append(yb.cpu().numpy().flatten(), yb.cpu().numpy().flatten()[0])

    x_cfd, y_cfd, _ = load_wall_pressure_values(vtk_path, n_sensors=n_sensors, sensor_method=tap_method)
    x_sensors = x_cfd.detach().cpu().numpy()
    y_sensors = y_cfd.detach().cpu().numpy()

    title_label = label or f"n={n_sensors}"
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(xb_plot, yb_plot, 'k-', linewidth=1.5, label='NACA 0012 Surface')
    ax.scatter(x_sensors, y_sensors, color='red', s=50, zorder=5,
               label=f'Sensor Taps (n={len(x_sensors)})')

    ax.set_xlabel("x/c")
    ax.set_ylabel("y")
    ax.set_title(f"Physical Sensor Placement ({title_label}, requested {n_sensors}, got {len(x_sensors)})")
    ax.axis('equal')
    ax.legend()
    ax.grid(True, alpha=0.3)

    out_path = f"{FIGURES_DIR}/sensor_placement_{title_label.replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_sensor_placement_grid(vtk_path, configs, m=0.0, p=0.0, t=0.12):
    """Side-by-side comparison of multiple tap layouts on one figure.
    configs: list of (label, n_sensors, tap_method) tuples, e.g.
        [("Full CFD", None, None), ("Sparse, Linear", 12, "linear"), ("Sparse, Clustered", 12, "cosine")]
    """
    xb, yb, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = np.append(xb.cpu().numpy().flatten(), xb.cpu().numpy().flatten()[0])
    yb_plot = np.append(yb.cpu().numpy().flatten(), yb.cpu().numpy().flatten()[0])

    fig, axes = plt.subplots(1, len(configs), figsize=(6 * len(configs), 4), sharey=True)
    if len(configs) == 1:
        axes = [axes]

    for ax, (label, n_sensors, tap_method) in zip(axes, configs):
        x_cfd, y_cfd, _ = load_wall_pressure_values(
            vtk_path, n_sensors=n_sensors, sensor_method=tap_method or 'cosine'
        )
        x_sensors = x_cfd.detach().cpu().numpy()
        y_sensors = y_cfd.detach().cpu().numpy()

        ax.plot(xb_plot, yb_plot, 'k-', linewidth=1.5)
        ax.scatter(x_sensors, y_sensors, color='red', s=50, zorder=5)
        ax.set_title(f"{label}\n(n={len(x_sensors)})", fontsize=11)
        ax.set_xlabel("x/c")
        # ax.axis('equal')
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("y")

    out_path = f"{FIGURES_DIR}/sensor_placement_comparison.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_nrmse_summary(nrmse_data):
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

    out_path = f"{FIGURES_DIR}/nrmse_hybrid_summary.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_surface_cp(surface_vtk_path, model_paths, Re=200.0):
    print("\nExtracting Surface Cp from OpenFOAM vs PINN Methods...")
    mesh = pv.read(surface_vtk_path)
    if 'p' not in mesh.point_data and 'p' in mesh.cell_data:
        mesh = mesh.cell_data_to_point_data()

    points = mesh.points
    x_foam, y_foam = points[:, 0], points[:, 1]
    p_foam = mesh.point_data['p']
    Cp_foam = 2.0 * p_foam

    top_mask = y_foam >= 0
    bot_mask = y_foam < 0
    sort_top = np.argsort(x_foam[top_mask])
    sort_bot = np.argsort(x_foam[bot_mask])
    x_top, Cp_foam_top = x_foam[top_mask][sort_top], Cp_foam[top_mask][sort_top]
    x_bot, Cp_foam_bot = x_foam[bot_mask][sort_bot], Cp_foam[bot_mask][sort_bot]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_top, Cp_foam_top, 'k-', linewidth=2.5, label="OpenFOAM (Upper)")
    ax.plot(x_bot, Cp_foam_bot, 'k--', linewidth=2.5, label="OpenFOAM (Lower)")

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
    x_t = torch.tensor(x_foam, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_foam, dtype=torch.float32).view(-1, 1).to(device)

    for idx, (label, model_path) in enumerate(model_paths.items()):
        if not os.path.exists(model_path):
            continue

        model = ViscousPINN(Re=Re).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        with torch.no_grad():
            _, _, p_pinn = model(x_t, y_t)

        Cp_pinn = 2.0 * p_pinn.cpu().numpy().flatten()
        cp_rmse = np.sqrt(np.mean((Cp_foam - Cp_pinn) ** 2))
        print(f"{label:<30} | C_p RMSE: {cp_rmse:.5f}")

        ax.plot(x_top, Cp_pinn[top_mask][sort_top], color=colors[idx % len(colors)], alpha=0.8, label=label)
        ax.plot(x_bot, Cp_pinn[bot_mask][sort_bot], color=colors[idx % len(colors)], alpha=0.8, linestyle='--')

    ax.invert_yaxis()
    ax.set_xlabel('$x/c$', fontsize=12)
    ax.set_ylabel('Coefficient of Pressure ($C_p$)', fontsize=12)
    ax.set_title(f"Surface Pressure Coefficient Distribution ($Re={int(Re)}$)", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)

    out_path = f"{FIGURES_DIR}/cp_hybrid_comparison.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)


def compare_all_methods(vtk_path, surface_vtk_path, m=0.0, p=0.0, t=0.12, Re=200.0, resolution=200):
    nrmse_data = {}
    valid_model_paths = {}

    for label, suffix in RUN_CONFIGS.items():
        tag = run_tag(m, p, t, Re, suffix)
        model_path = f"data/viscous_pinn_{tag}.pth"

        if not os.path.exists(model_path):
            print(f"Skipping {label}: {model_path} not found.")
            continue

        print(f"\nEvaluating {label}...")
        result = evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution)
        print(f"  RMSE  u: {result['rmse']['u']:.4f}   v: {result['rmse']['v']:.4f}   p: {result['rmse']['p']:.4f}")
        print(f"  NRMSE u: {result['nrmse']['u']:.4%}   v: {result['nrmse']['v']:.4%}   p: {result['nrmse']['p']:.4%}")

        plot_field_comparison(result, label, suffix, m, p, t, Re)
        nrmse_data[label] = result['nrmse']
        valid_model_paths[label] = model_path

    if nrmse_data:
        plot_nrmse_summary(nrmse_data)

    if valid_model_paths:
        plot_surface_cp(surface_vtk_path, valid_model_paths, Re=Re)


if __name__ == "__main__":
    VTK_FILE = "data/openFOAM_2487.vtk"
    SURFACE_VTK = "data/airfoil_2487.vtk"

    x_lin, y_lin, _ = load_wall_pressure_values(SURFACE_VTK, n_sensors=12, sensor_method='linear')
    x_cos, y_cos, _ = load_wall_pressure_values(SURFACE_VTK, n_sensors=12, sensor_method='cosine')

    print("linear x/c: ", sorted(x_lin.detach().cpu().numpy().flatten()))
    print("cosine x/c: ", sorted(x_cos.detach().cpu().numpy().flatten()))

    # Side-by-side sanity-check of all three tap layouts before/after training
    plot_sensor_placement_grid(
        SURFACE_VTK,
        configs=[
            ("Full CFD", None, None),
            ("Sparse, Linear", 12, "linear"),
            ("Sparse, Clustered", 12, "cosine"),
        ],
    )

    compare_all_methods(
        vtk_path=VTK_FILE,
        surface_vtk_path=SURFACE_VTK,
        m=0.0, p=0.0, t=0.12,
        Re=200.0,
        resolution=250
    )