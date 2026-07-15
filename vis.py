import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import naca_pinn
import shapely
from naca_pinn import (ViscousPINN, generate_naca_polygon, get_velocity_pressure,
                        naca_camber_thickness)

device = naca_pinn.device

# ---------------------------------------------------------------------------
# Consistent styling across all plots in this file
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    'figure.dpi': 110,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.35,
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'lines.linewidth': 2.0,
})

WALL_COLOR = '0.15'
PINN_COLOR = '#d62728'
PINN_COLOR2 = '#1f77b4'
XFOIL_COLOR = '0.1'


def _airfoil_surface_height(x_val, m, p, t):
    """Upper-surface y-coordinate (camber + half-thickness) at chordwise x_val."""
    x_arr = np.atleast_1d(np.asarray(x_val, dtype=float))
    yc, _, yt = naca_camber_thickness(x_arr, m, p, t)
    return yc + yt


def _blasius_delta(x_val, Re, c=1.0):
    """Blasius laminar BL thickness heuristic (used for diagnostic scaling only)."""
    x_clamped = np.clip(x_val, 1e-3, None)
    Re_x = Re * x_clamped / c
    return 5.0 * x_clamped / np.sqrt(Re_x)


def plot_shapely_geometry(m=0.0, p=0.0, t=0.12):
    """Visualise the Shapely airfoil polygon."""
    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)

    x, y = airfoil_poly.exterior.xy

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(x, y, color=WALL_COLOR, linewidth=2)
    ax.fill(x, y, color='0.6', alpha=0.35)
    ax.set_title(f'Shapely Geometry Verification (NACA {int(m * 100)}{int(p * 10)}{int(t * 100):02d})')
    ax.set_xlabel('$x/c$')
    ax.set_ylabel('$y/c$')
    plt.tight_layout()
    plt.show()


def load_xfoil_cp(filename):
    """Parses XFOIL CP file"""
    x_val, cp_val = [], []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    x_val.append(float(parts[0]))
                    cp_val.append(float(parts[-1]))
                except ValueError:
                    continue
    return np.array(x_val), np.array(cp_val)


def load_xfoil_dump(filename):
    """Parses XFOIL boundary layer dump file"""
    x_val, cf_val = [], []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 7:
                try:
                    # Column 1 is x, Column 6 is Cf
                    x_val.append(float(parts[1]))
                    cf_val.append(float(parts[6]))
                except ValueError:
                    continue
    return np.array(x_val), np.array(cf_val)


def plot_viscous_validation(model_path, cp_path, dump_path, Re=1000.0, m=0.0, p=0.0, t=0.12):
    # 1. Load trained PINN onto correct device
    model = ViscousPINN(Re=Re, m=m, p=p, t=t).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Get high-res boundary points via the updated Shapely function
    x_bnd, y_bnd, nx, ny, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    x_bnd.requires_grad_(True)
    y_bnd.requires_grad_(True)

    # Forward pass utilizing stream function extraction (Requires graph for Cf)
    psi, u, v, p_pred = get_velocity_pressure(model, x_bnd, y_bnd)

    # Extract Cp from PINN
    cp_pinn = 2.0 * p_pred.detach().cpu().numpy().flatten()

    # Compute velocity gradients at the wall for Cf
    u_x = torch.autograd.grad(u, x_bnd, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y_bnd, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, x_bnd, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y_bnd, torch.ones_like(v), create_graph=True)[0]

    # Tangent unit vectors (tx, ty) derived from outward normals
    tx, ty = ny, -nx

    # Compute normal derivatives of tangential velocity components
    du_dn = u_x * nx + u_y * ny
    dv_dn = v_x * nx + v_y * ny
    dut_dn = du_dn * tx + dv_dn * ty

    # Cf calculation
    cf_pinn = 2.0 * (1.0 / Re) * dut_dn.detach().cpu().numpy().flatten()

    x_pinn = x_bnd.detach().cpu().numpy().flatten()
    y_pinn = y_bnd.detach().cpu().numpy().flatten()

    # Filter for upper surface plotting
    upper_mask = y_pinn >= 0
    sort_idx = np.argsort(x_pinn[upper_mask])

    x_plot_pinn = x_pinn[upper_mask][sort_idx]
    cp_plot_pinn = cp_pinn[upper_mask][sort_idx]
    cf_plot_pinn = cf_pinn[upper_mask][sort_idx]

    # 3. Load ground truth XFOIL data
    x_xfoil_cp, cp_xfoil = load_xfoil_cp(cp_path)
    x_xfoil_dump, cf_xfoil = load_xfoil_dump(dump_path)

    # 4. Generate Two-Panel Layout Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    ax1.plot(x_xfoil_cp, cp_xfoil, 'o', color=XFOIL_COLOR, markersize=4,
              markerfacecolor='none', label='XFOIL Ground Truth')
    ax1.plot(x_plot_pinn, cp_plot_pinn, '-', color=PINN_COLOR, label='Viscous PINN Prediction')
    ax1.invert_yaxis()
    ax1.set_ylabel('Pressure Coefficient ($C_p$)')
    ax1.set_title(f'NACA {int(m*100)}{int(p*10)}{int(t*100):02d} Aerodynamic Validation at Re = {int(Re)}')
    ax1.legend()

    half_len = len(x_xfoil_dump) // 2
    ax2.plot(x_xfoil_dump[:half_len], cf_xfoil[:half_len], 'o', color=XFOIL_COLOR,
              markersize=4, markerfacecolor='none', label='XFOIL Ground Truth')
    ax2.plot(x_plot_pinn, cf_plot_pinn, '-', color=PINN_COLOR2, label='Viscous PINN Prediction')
    ax2.axhline(0.0, color='0.6', linewidth=1, linestyle=':')
    ax2.set_xlabel('Chord Position ($x/c$)')
    ax2.set_ylabel('Skin Friction Coefficient ($C_f$)')
    ax2.legend()

    plt.tight_layout()
    plt.show()


def plot_boundary_layer_profiles(model_path, Re=1000.0, m=0.0, p=0.0, t=0.12,
                                  stations=(0.2, 0.5, 0.8)):
    """
    Plots u-velocity boundary-layer profiles at chordwise stations.
    Self-similar scaling uses the Blasius heuristic strictly as a visual diagnostic tool.
    """
    model = ViscousPINN(Re=Re, m=m, p=p, t=t).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(stations)))

    fig, (ax_raw, ax_eta) = plt.subplots(1, 2, figsize=(12, 5.5))

    max_delta = max(_blasius_delta(xs, Re) for xs in stations)

    for i, x_stat in enumerate(stations):
        y_surface = _airfoil_surface_height(x_stat, m, p, t)[0]
        delta = _blasius_delta(x_stat, Re)

        # sample out to a few boundary-layer thicknesses, denser near the wall
        eta_grid = np.linspace(0, 6, 150)
        y_dist = eta_grid * delta
        y_points = y_surface + y_dist
        x_points = np.full_like(y_points, x_stat)

        x_t = torch.tensor(x_points, dtype=torch.float32).view(-1, 1).to(device)
        y_t = torch.tensor(y_points, dtype=torch.float32).view(-1, 1).to(device)

        _, u, _, _ = get_velocity_pressure(model, x_t, y_t)
        u_np = u.detach().cpu().numpy().flatten()

        label = f'$x/c = {x_stat:.2g}$ ($\\delta \\approx {delta:.3f}$)'
        ax_raw.plot(u_np, y_dist, color=colors[i], label=label)
        ax_eta.plot(u_np, eta_grid, color=colors[i], label=f'$x/c = {x_stat:.2g}$')

    for ax in (ax_raw, ax_eta):
        ax.axvline(1.0, color='0.5', linestyle='--', alpha=0.7, label='Free-stream ($u=1$)')
        ax.axvline(0.0, color='0.2', linestyle=':', alpha=0.7, label='Wall ($u=0$)')
        ax.set_xlabel('Streamwise Velocity ($u / U_\\infty$)')
        ax.set_xlim(-0.15, 1.25)
        ax.legend(fontsize=9)

    ax_raw.set_ylabel('Distance from wall, $y - y_{surface}$')
    ax_raw.set_ylim(0, 1.5 * max_delta)
    ax_raw.set_title('Raw Distance from Wall')

    ax_eta.set_ylabel(r'Self-similar height, $\eta = (y-y_{surface})/\delta_{Blasius}(x)$')
    ax_eta.set_ylim(0, 6)
    ax_eta.set_title('Self-Similar (Blasius) Scaling Diagnostic')

    fig.suptitle(f'Boundary Layer Velocity Profiles (Upper Surface) | Re = {int(Re)}', y=1.02)
    plt.tight_layout()
    plt.show()


def plot_wall_weights(wall_weights_path):
    """
    Plots the self-adaptive lambda_wall weight.
    """
    data = np.load(wall_weights_path)
    x_bnd, y_bnd, lam = data['x_bnd'], data['y_bnd'], data['lambda_wall']

    upper_mask = y_bnd >= 0
    lower_mask = ~upper_mask

    fig, (ax_xc, ax_shape) = plt.subplots(1, 2, figsize=(13, 4.5))

    up_sort = np.argsort(x_bnd[upper_mask])
    lo_sort = np.argsort(x_bnd[lower_mask])
    ax_xc.plot(x_bnd[upper_mask][up_sort], lam[upper_mask][up_sort],
               color=PINN_COLOR, label='Upper surface')
    ax_xc.plot(x_bnd[lower_mask][lo_sort], lam[lower_mask][lo_sort],
               color=PINN_COLOR2, label='Lower surface')
    ax_xc.set_xlabel('Chord Position ($x/c$)')
    ax_xc.set_ylabel(r'Self-adaptive weight $\lambda_{wall}$')
    ax_xc.set_title(r'$\lambda_{wall}$ vs Chordwise Position')
    ax_xc.legend()

    sc = ax_shape.scatter(x_bnd, y_bnd, c=lam, cmap='inferno', s=14)
    fig.colorbar(sc, ax=ax_shape, label=r'$\lambda_{wall}$')
    ax_shape.set_xlabel('$x/c$')
    ax_shape.set_ylabel('$y/c$')
    ax_shape.set_title(r'Spatial Distribution of $\lambda_{wall}$')
    ax_shape.set_aspect('equal')

    fig.suptitle('Wall Self-Adaptive Weight Diagnostic', y=1.03)
    plt.tight_layout()
    plt.show()


def plot_interior_weight_field(coloc_points_path, m=0.0, p=0.0, t=0.12,
                                x_range=(-0.3, 1.3), y_range=(-0.3, 0.3)):
    """
    Scatter of interior collocation points colored by the fixed SDF-distance weight.
    """
    data = np.load(coloc_points_path)
    # Updated to read sdf_weight from the generated npz file
    x, y, w = data['x'], data['y'], data['sdf_weight']

    mask = (x > x_range[0]) & (x < x_range[1]) & (y > y_range[0]) & (y < y_range[1])

    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    poly_x, poly_y = airfoil_poly.exterior.xy

    fig, ax = plt.subplots(figsize=(11, 4.5))
    sc = ax.scatter(x[mask], y[mask], c=w[mask], cmap='magma', s=8, alpha=0.85)
    fig.colorbar(sc, ax=ax, label='SDF interior weight')
    ax.plot(poly_x, poly_y, color='cyan', linewidth=1.5)
    ax.fill(poly_x, poly_y, color='black')
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_xlabel('$x/c$')
    ax.set_ylabel('$y/c$')
    ax.set_title('Interior Collocation Points: Signed Distance Weight')
    plt.tight_layout()
    plt.show()


def plot_flow_fields(model_path, Re=1000.0, m=0.0, p=0.0, t=0.12,
                      x_range=(-3, 5), y_range=(-3, 3), resolution=200):
    """Generates 2D contour plots of u, v, and p fields, masking the airfoil interior."""
    model = ViscousPINN(Re=Re, m=m, p=p, t=t).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)

    x_grid = np.linspace(x_range[0], x_range[1], resolution)
    y_grid = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = X.flatten()
    y_flat = Y.flatten()

    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points)

    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    _, u, v, p_pred = get_velocity_pressure(model, x_t, y_t)

    u_np = u.detach().cpu().numpy().flatten()
    v_np = v.detach().cpu().numpy().flatten()
    p_np = p_pred.detach().cpu().numpy().flatten()

    u_np[is_inside] = np.nan
    v_np[is_inside] = np.nan
    p_np[is_inside] = np.nan

    U = u_np.reshape(X.shape)
    V = v_np.reshape(X.shape)
    P = p_np.reshape(X.shape)

    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    ax_u = axes[0]
    cf1 = ax_u.contourf(X, Y, U, levels=60, cmap='RdYlBu_r')
    fig.colorbar(cf1, ax=ax_u, label='$u / U_\\infty$')
    ax_u.set_title('Streamwise Velocity ($u$) Field')
    ax_u.set_ylabel('$y$')

    ax_v = axes[1]
    lim_v = np.nanmax(np.abs(V))
    cf2 = ax_v.contourf(X, Y, V, levels=60, cmap='RdBu_r', vmin=-lim_v, vmax=lim_v)
    fig.colorbar(cf2, ax=ax_v, label='$v / U_\\infty$')
    ax_v.set_title('Transverse Velocity ($v$) Field')
    ax_v.set_ylabel('$y$')

    ax_p = axes[2]
    lim_p = np.nanmax(np.abs(P))
    cf3 = ax_p.contourf(X, Y, P, levels=60, cmap='coolwarm', vmin=-lim_p, vmax=lim_p)
    fig.colorbar(cf3, ax=ax_p, label='Pressure')
    ax_p.set_title('Pressure ($p$) Field')
    ax_p.set_xlabel('$x$')
    ax_p.set_ylabel('$y$')

    poly_x, poly_y = airfoil_poly.exterior.xy
    for ax in axes:
        ax.plot(poly_x, poly_y, color=WALL_COLOR, linewidth=2)
        ax.fill(poly_x, poly_y, color='white')

    plt.tight_layout()
    plt.show()


def plot_residual_field(model_path, Re=1000.0, m=0.0, p=0.0, t=0.12,
                         x_range=(-3, 5), y_range=(-3, 3), resolution=200):
    """Generates a 2D heatmap of the Navier-Stokes PDE residuals."""
    from naca_pinn import compute_pde_residuals

    model = ViscousPINN(Re=Re, m=m, p=p, t=t).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)

    x_grid = np.linspace(x_range[0], x_range[1], resolution)
    y_grid = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = X.flatten()
    y_flat = Y.flatten()

    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points)

    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    res = compute_pde_residuals(model, x_t, y_t)
    res_np = res.detach().cpu().numpy().flatten()

    res_np[is_inside] = np.nan
    Res = res_np.reshape(X.shape)

    fig, ax = plt.subplots(figsize=(11, 5.5))

    vmax = np.nanpercentile(Res, 98)

    cf = ax.contourf(X, Y, Res, levels=50, cmap='inferno', vmax=vmax)
    fig.colorbar(cf, ax=ax, label='PDE Residual (Mean Squared Error)')

    ax.set_title('Navier-Stokes PDE Residual Heatmap')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$y$')

    poly_x, poly_y = airfoil_poly.exterior.xy
    ax.plot(poly_x, poly_y, color='cyan', linewidth=2)
    ax.fill(poly_x, poly_y, color='black')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    Re = 200
    m, p, t = 0.0, 0.0, 0.12
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"

    # plot_shapely_geometry(m=m, p=p, t=t)

    # Make sure you have the XFOIL data files generated or comment this out
    try:
        plot_viscous_validation(
            model_path=f'data/viscous_pinn_{tag}_Re{int(Re)}.pth',
            cp_path=f'xfoil_cp_{tag}.txt',
            dump_path=f'xfoil_dump_{tag}.txt',
            Re=Re, m=m, p=p, t=t
        )
    except FileNotFoundError:
        print("XFOIL validation files not found. Skipping validation plot.")

    plot_boundary_layer_profiles(
        f'data/viscous_pinn_{tag}_Re{int(Re)}.pth', Re=Re, m=m, p=p, t=t,
        stations=(0.2, 0.5, 0.8)
    )

    plot_wall_weights(f'data/wall_weights_{tag}_Re{int(Re)}.npz')

    plot_interior_weight_field(f'data/coloc_points_{tag}_Re{int(Re)}.npz', m=m, p=p, t=t)

    plot_flow_fields(f'data/viscous_pinn_{tag}_Re{int(Re)}.pth', Re=Re, m=m, p=p, t=t)

    plot_residual_field(f'data/viscous_pinn_{tag}_Re{int(Re)}.pth', Re=Re, m=m, p=p, t=t)