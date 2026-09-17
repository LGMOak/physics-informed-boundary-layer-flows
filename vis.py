import os
import re
import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

METHOD_TAGS = {
    1: "pure_uniform",
    2: "uniform_boxes",
    3: "uniform_weights",
    4: "uniform_rad",
    5: "rejection_base",
    6: "rejection_weights",
}
METHOD_LABELS = {
    1: "Uniform",
    2: "Uniform Boxes",
    3: "Uniform + Dynamic Weights",
    4: "Uniform + RAD",
    5: "Rejection Sampling",
    6: "Rejection + Dynamic Weights",
}
FIELD_LABELS = ["u", "v", "p"]
FIGURES_DIR = "figures"

os.makedirs(FIGURES_DIR, exist_ok=True)


def run_tag(m, p, t, Re, method):
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    return f"{tag}_Re{int(Re)}_{METHOD_TAGS[method]}"


# ---------------------------------------------------------------------------
# Core evaluation: PINN vs OpenFOAM on a shared grid
# ---------------------------------------------------------------------------

def evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution=250,
                           x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    """Interpolates OpenFOAM data and evaluates the PINN on a shared grid.

    Returns a dict of grids (X, Y, foam/pinn/err per field) and scalar
    NRMSE/RMSE metrics. Airfoil interior is masked to NaN in all grids.
    """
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


# ---------------------------------------------------------------------------
# Per-method field comparison plot (3 rows: u, v, p x 3 cols: FOAM/PINN/Err)
# ---------------------------------------------------------------------------

def plot_field_comparison(result, method, m, p, t, Re, save=True):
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
        f"{METHOD_LABELS[method]} | NRMSE u={nrmse['u']:.2%} v={nrmse['v']:.2%} p={nrmse['p']:.2%}",
        fontsize=13, y=1.01
    )

    plt.tight_layout()
    if save:
        tag = run_tag(m, p, t, Re, method)
        out_path = f"{FIGURES_DIR}/foam_vs_pinn_{tag}.png"
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"Saved {out_path}")
    return fig


# ---------------------------------------------------------------------------
# Cross-method NRMSE summary (the headline sampling-strategy result)
# ---------------------------------------------------------------------------

def plot_nrmse_summary(nrmse_by_method, save=True):
    """nrmse_by_method: dict[method_int] -> {'u':.., 'v':.., 'p':..}"""
    methods = sorted(nrmse_by_method.keys())
    labels = [METHOD_LABELS[m] for m in methods]
    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, field in enumerate(FIELD_LABELS):
        vals = [nrmse_by_method[m][field] * 100 for m in methods]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=f"${field}$")
        ax.bar_label(bars, fmt='%.1f%%', fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('NRMSE (%)')
    ax.set_title('Field Reconstruction Error by Sampling Strategy (vs. OpenFOAM)')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.3, which='both')

    plt.tight_layout()
    if save:
        out_path = f"{FIGURES_DIR}/nrmse_summary_by_method.png"
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"Saved {out_path}")
    return fig


# ---------------------------------------------------------------------------
# Parse stdout training log for per-epoch self-reported loss curves
# ---------------------------------------------------------------------------

LOG_HEADER_RE = re.compile(r"Training Viscous NACA .* \| Method (\d+): (\w+)")
LOG_EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)\s+\|\s+Loss:\s+([\d.eE+-]+)\s+\|\s+LR:\s+([\d.eE+-]+)\s+\|\s+"
    r"Cont:\s+([\d.eE+-]+)\s+\|\s+MomX:\s+([\d.eE+-]+)\s+\|\s+MomY:\s+([\d.eE+-]+)\s+\|\s+"
    r"Wall:\s+([\d.eE+-]+)\s+\|\s+Inlet:\s+([\d.eE+-]+)\s+\|\s+Outlet:\s+([\d.eE+-]+)"
)


def parse_training_log(log_path):
    """Returns dict[method_int] -> {'epoch': [...], 'loss': [...], 'lr': [...]}."""
    curves = {}
    current_method = None
    with open(log_path, 'r') as f:
        for line in f:
            header_match = LOG_HEADER_RE.search(line)
            if header_match:
                current_method = int(header_match.group(1))
                curves.setdefault(current_method, {'epoch': [], 'loss': [], 'lr': []})
                continue
            epoch_match = LOG_EPOCH_RE.search(line)
            if epoch_match and current_method is not None:
                epoch, loss, lr = epoch_match.group(1), epoch_match.group(2), epoch_match.group(3)
                curves[current_method]['epoch'].append(int(epoch))
                curves[current_method]['loss'].append(float(loss))
                curves[current_method]['lr'].append(float(lr))
    return curves


def plot_loss_curves(curves, save=True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for method, data in sorted(curves.items()):
        ax1.plot(data['epoch'], data['loss'], label=METHOD_LABELS[method])
        ax2.plot(data['epoch'], data['lr'], label=METHOD_LABELS[method])

    ax1.set_yscale('log')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Self-Reported Total Loss')
    ax1.set_title('Training Loss (Adam Phase)')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3, which='both')

    ax2.set_yscale('log')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Learning Rate')
    ax2.set_title('ReduceLROnPlateau Schedule')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, which='both')

    plt.tight_layout()
    if save:
        out_path = f"{FIGURES_DIR}/loss_curves_by_method.png"
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"Saved {out_path}")
    return fig


# ---------------------------------------------------------------------------
# Collocation point density comparison across sampling strategies
# ---------------------------------------------------------------------------

def plot_collocation_distributions(coloc_paths, airfoil_poly, save=True,
                                   x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    """coloc_paths: dict[method_int] -> path to coloc_points_*.npz"""

    # Filter for only the unique spatial distributions
    # (1: Uniform, 2: Boxes, 4: RAD, 5: Rejection)
    unique_spatial_methods = [1, 2, 4, 5]
    methods = [m for m in sorted(coloc_paths.keys()) if m in unique_spatial_methods]
    n_methods = len(methods)

    # Define grid layout (2 rows, 2 columns)
    ncols = 2
    nrows = (n_methods + ncols - 1) // ncols

    # Adjust figsize to match the new 2x2 grid
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows), sharex=True, sharey=True)

    # Flatten the axes array for easy 1D iteration
    if type(axes) == np.ndarray:
        axes = axes.flatten()
    else:
        axes = [axes]

    poly_x, poly_y = airfoil_poly.exterior.xy

    for i, (ax, method) in enumerate(zip(axes, methods)):
        data = np.load(coloc_paths[method])
        ax.scatter(data['x'], data['y'], s=0.5, alpha=0.25, color='steelblue', rasterized=True)
        ax.plot(poly_x, poly_y, color='black', linewidth=1.2)
        ax.fill(poly_x, poly_y, color='white')

        ax.set_title(METHOD_LABELS[method], fontsize=11)
        ax.set_xlim(*x_range)
        ax.set_ylim(*y_range)
        ax.set_aspect('equal')

        # Only put y-labels on the first column
        if i % ncols == 0:
            ax.set_ylabel('$y$')

        # Only put x-labels on the bottom row
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel('$x$')

    # Remove any empty subplots if there are fewer methods than grid spaces
    for i in range(n_methods, len(axes)):
        fig.delaxes(axes[i])

    # Adjust title position for a multi-row grid
    fig.suptitle('Collocation Point Distributions by Sampling Strategy', y=0.96, fontsize=14)

    plt.tight_layout()
    if save:
        out_path = f"{FIGURES_DIR}/collocation_distributions.png"
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"Saved {out_path}")

    return fig


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def compare_foam_and_pinn(vtk_path, model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=200,
                           x_range=(-2, 5.0), y_range=(-3, 3), method=4, show=True):
    """Single-method entry point kept for backward compatibility with the
    original script. Prints RMSE/NRMSE and saves the field comparison plot."""
    result = evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution, x_range, y_range)
    print(f"RMSE  u: {result['rmse']['u']:.4f}   v: {result['rmse']['v']:.4f}   p: {result['rmse']['p']:.4f}")
    print(f"NRMSE u: {result['nrmse']['u']:.4%}   v: {result['nrmse']['v']:.4%}   p: {result['nrmse']['p']:.4%}")
    plot_field_comparison(result, method, m, p, t, Re)
    if show:
        plt.show()
    return result


def plot_surface_cp(surface_vtk_path, model_paths, Re=200.0, save=True):
    print(f"\nExtracting Surface Cp from OpenFOAM vs PINN Methods...")

    # 1. Load OpenFOAM surface data
    mesh = pv.read(surface_vtk_path)
    points = mesh.points
    x_foam, y_foam = points[:, 0], points[:, 1]

    # Handle point data vs cell data depending on VTK format
    p_foam = mesh.point_data.get('p')
    if p_foam is None:
        p_foam = mesh.cell_data.get('p')
        points = mesh.cell_centers().points
        x_foam, y_foam = points[:, 0], points[:, 1]

    Cp_foam = 2.0 * p_foam

    # Split and sort for clean line plotting
    top_mask = (y_foam >= 0) & (x_foam < 0.995)  # Exclude the blunt cutoff artifact
    bot_mask = (y_foam < 0) & (x_foam < 0.995)
    sort_top = np.argsort(x_foam[top_mask])
    sort_bot = np.argsort(x_foam[bot_mask])

    x_top, Cp_foam_top = x_foam[top_mask][sort_top], Cp_foam[top_mask][sort_top]
    x_bot, Cp_foam_bot = x_foam[bot_mask][sort_bot], Cp_foam[bot_mask][sort_bot]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_top, Cp_foam_top, 'k-', linewidth=2.5, label="OpenFOAM (Upper)")
    ax.plot(x_bot, Cp_foam_bot, 'k--', linewidth=2.5, label="OpenFOAM (Lower)")

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'mediumblue']

    # 2. Evaluate PINNs at the exact OpenFOAM surface coordinates
    x_t = torch.tensor(x_foam, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_foam, dtype=torch.float32).view(-1, 1).to(device)

    highlight_methods = [1, 2, 3, 4, 5, 6]
    for method_id, model_path in model_paths.items():
        if not os.path.exists(model_path) or method_id not in highlight_methods:
            continue

        model = ViscousPINN(Re=Re).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        with torch.no_grad():
            _, _, p_pinn = model(x_t, y_t)

        Cp_pinn = 2.0 * p_pinn.cpu().numpy().flatten()

        # Calculate and print the RMSE against OpenFOAM
        cp_rmse = np.sqrt(np.mean((Cp_foam - Cp_pinn) ** 2))
        print(f"Method {method_id} ({METHOD_LABELS[method_id]:<25}) | C_p RMSE: {cp_rmse:.5f}")

        # Plot upper surface with label, lower surface without
        ax.plot(x_top, Cp_pinn[top_mask][sort_top], color=colors[method_id - 1], alpha=0.8,
                label=f"Method {method_id} ({METHOD_LABELS[method_id]})")
        ax.plot(x_bot, Cp_pinn[bot_mask][sort_bot], color=colors[method_id - 1], alpha=0.8, linestyle='--')

    ax.invert_yaxis()
    ax.set_xlabel('$x/c$', fontsize=12)
    ax.set_ylabel('Coefficient of Pressure ($C_p$)', fontsize=12)
    ax.set_title(f"Surface Pressure Coefficient Distribution ($Re={int(Re)}$)", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save:
        out_path = f"{FIGURES_DIR}/cp_distribution_comparison.png"
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        print(f"Saved {out_path}")

    return fig


def compare_all_methods(vtk_path, m=0.0, p=0.0, t=0.12, Re=200.0, resolution=200,
                         x_range=(-2, 5.0), y_range=(-3, 3), log_path="naca_pinn.out", show=True):
    """Runs the full sampling-strategy comparison: per-method field plots,
    cross-method NRMSE summary, loss-curve comparison, and collocation
    density plots. Skips methods whose model file is missing."""
    nrmse_by_method = {}
    coloc_paths = {}
    airfoil_poly = None

    for method in METHOD_TAGS:
        tag = run_tag(m, p, t, Re, method)
        model_path = f"data/viscous_pinn_{tag}.pth"
        coloc_path = f"data/coloc_points_{tag}.npz"

        if not os.path.exists(model_path):
            print(f"Skipping method {method} ({METHOD_TAGS[method]}): {model_path} not found.")
            continue

        print(f"\nEvaluating method {method} ({METHOD_TAGS[method]})...")
        result = evaluate_pinn_vs_foam(vtk_path, model_path, Re, m, p, t, resolution, x_range, y_range)
        print(f"  RMSE  u: {result['rmse']['u']:.4f}   v: {result['rmse']['v']:.4f}   p: {result['rmse']['p']:.4f}")
        print(f"  NRMSE u: {result['nrmse']['u']:.4%}   v: {result['nrmse']['v']:.4%}   p: {result['nrmse']['p']:.4%}")

        plot_field_comparison(result, method, m, p, t, Re)
        nrmse_by_method[method] = result['nrmse']
        airfoil_poly = result['airfoil_poly']

        if os.path.exists(coloc_path):
            coloc_paths[method] = coloc_path

    if nrmse_by_method:
        plot_nrmse_summary(nrmse_by_method)

    # if os.path.exists(log_path):
    #     curves = parse_training_log(log_path)
    #     if curves:
    #         plot_loss_curves(curves)
    # else:
    #     print(f"Log file {log_path} not found, skipping loss-curve plot.")

    if coloc_paths and airfoil_poly is not None:
        plot_collocation_distributions(coloc_paths, airfoil_poly, x_range=x_range, y_range=y_range)

    if show:
        plt.show()

    return nrmse_by_method


if __name__ == "__main__":
    VTK_FILE = "data/openFOAM_6310.vtk"
    SURFACE_VTK = "data/airfoil_6310.vtk"

    compare_all_methods(
        vtk_path=VTK_FILE,
        m=0.0, p=0.0, t=0.12,
        Re=200.0,
        resolution=250,
        log_path="naca_pinn.out",
    )

    model_dict = {m: f"data/viscous_pinn_0012_Re200_{METHOD_TAGS[m]}.pth" for m in range(1, 7)}
    plot_surface_cp(SURFACE_VTK, model_dict, Re=200.0)
    plt.show()