import torch
import numpy as np
import matplotlib.pyplot as plt
import naca_pinn
import shapely
from naca_pinn import ViscousPINN, generate_naca_polygon, get_velocity_pressure

device = naca_pinn.device


def plot_shapely_geometry(m=0.0, p=0.0, t=0.12):
    """Visualise the Shapely airfoil polygon."""
    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=m, p=p, t=t)

    # Extract coordinates from the Shapely Polygon
    x, y = airfoil_poly.exterior.xy

    plt.figure(figsize=(10, 3))
    plt.plot(x, y, 'k-', linewidth=2)
    plt.fill(x, y, color='gray', alpha=0.3)
    plt.title(f'Shapely Geometry Verification (NACA {int(m * 100)}{int(p * 10)}{int(t * 100):02d})')
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.5)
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


def plot_viscous_validation(model_path, cp_path, dump_path, Re=1000.0):
    # 1. Load trained PINN onto correct device
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Get high-res boundary points via the updated Shapely function
    x_bnd, y_bnd, nx, ny, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=0.0, p=0.0, t=0.12)
    x_bnd.requires_grad_(True)
    y_bnd.requires_grad_(True)

    # Forward pass utilizing stream function extraction (Requires graph for Cf)
    psi, u, v, p = get_velocity_pressure(model, x_bnd, y_bnd)

    # Extract Cp from PINN
    cp_pinn = 2.0 * p.detach().cpu().numpy().flatten()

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
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # Top Subplot: Pressure Coefficient (Cp)
    ax1.plot(x_xfoil_cp, cp_xfoil, 'ko', markersize=4, label='XFOIL Ground Truth')
    ax1.plot(x_plot_pinn, cp_plot_pinn, 'r-', linewidth=2, label='Viscous PINN Prediction')
    ax1.invert_yaxis()  # Standard aerodynamic convention
    ax1.set_ylabel('Pressure Coefficient ($C_p$)', fontsize=12)
    ax1.set_title(f'NACA 0012 Aerodynamic Validation at Re = {int(Re)}', fontsize=14)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Bottom Subplot: Skin Friction Coefficient (Cf)
    half_len = len(x_xfoil_dump) // 2
    ax2.plot(x_xfoil_dump[:half_len], cf_xfoil[:half_len], 'ko', markersize=4, label='XFOIL Ground Truth')
    ax2.plot(x_plot_pinn, cf_plot_pinn, 'b-', linewidth=2, label='Viscous PINN Prediction')
    ax2.set_xlabel('Chord Position ($x/c$)', fontsize=12)
    ax2.set_ylabel('Skin Friction Coefficient ($C_f$)', fontsize=12)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()


def plot_boundary_layer_profiles(model_path, Re=1000.0, stations=[0.2, 0.5, 0.8]):
    """Plots u-velocity profiles at specific x-stations along the chord."""
    from naca_pinn import naca_camber_thickness

    # Load model
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    plt.figure(figsize=(10, 6))
    colors = ['r', 'g', 'b']

    for i, x_stat in enumerate(stations):
        # 1. Find the y-coordinate of the airfoil surface at this x-station
        x_val = np.array([x_stat])
        _, _, yt = naca_camber_thickness(x_val, m=0.0, p=0.0, t=0.12)
        y_surface = yt[0]  # Upper surface

        # 2. Generate a vertical line of points from the surface up to y=0.5
        y_points = np.linspace(y_surface, 0.5, 100)
        x_points = np.full_like(y_points, x_stat)

        # Convert to tensors
        x_t = torch.tensor(x_points, dtype=torch.float32).view(-1, 1).to(device)
        y_t = torch.tensor(y_points, dtype=torch.float32).view(-1, 1).to(device)

        # 3. Predict flow using stream function helper (no graph needed here)
        psi, u, v, p = get_velocity_pressure(model, x_t, y_t)
        u_np = u.detach().cpu().numpy().flatten()

        # Calculate distance from wall for plotting
        y_dist = y_points - y_surface

        # 4. Plot
        plt.plot(u_np, y_dist, label=f'x/c = {x_stat}', color=colors[i], linewidth=2)

    plt.axvline(x=1.0, color='k', linestyle='--', alpha=0.5, label='Free-stream (u=1)')
    plt.axvline(x=0.0, color='k', linestyle=':', alpha=0.5, label='Wall (u=0)')

    plt.title('Boundary Layer Velocity Profiles (Upper Surface)', fontsize=14)
    plt.xlabel('Streamwise Velocity ($u$)', fontsize=12)
    plt.ylabel('Distance from Wall ($y - y_{surface}$)', fontsize=12)
    plt.xlim(-0.1, 1.2)
    plt.ylim(0, 0.2)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()


def plot_flow_fields(model_path, Re=1000.0, x_range=(-3, 5), y_range=(-3, 3), resolution=200):
    """Generates 2D contour plots of u, v, and p fields, masking the airfoil interior."""
    # 1. Load the model
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Get airfoil polygon for masking
    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=0.0, p=0.0, t=0.12)

    # 2. Create a dense evaluation grid
    x_grid = np.linspace(x_range[0], x_range[1], resolution)
    y_grid = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = X.flatten()
    y_flat = Y.flatten()

    # 3. Mask out points inside the airfoil using Shapely
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points)

    # Convert to PyTorch tensors
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    # 4. Predict
    psi, u, v, p = get_velocity_pressure(model, x_t, y_t)

    u_np = u.detach().cpu().numpy().flatten()
    v_np = v.detach().cpu().numpy().flatten()
    p_np = p.detach().cpu().numpy().flatten()

    # Apply mask to keep the inside of the airfoil blank (NaN)
    u_np[is_inside] = np.nan
    v_np[is_inside] = np.nan
    p_np[is_inside] = np.nan

    # Reshape back to grid dimensions
    U = u_np.reshape(X.shape)
    V = v_np.reshape(X.shape)
    P = p_np.reshape(X.shape)

    # 5. Plot the fields
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    # Streamwise Velocity (u)
    ax_u = axes[0]
    cf1 = ax_u.contourf(X, Y, U, levels=50, cmap='jet')
    fig.colorbar(cf1, ax=ax_u, label='u-velocity')
    ax_u.set_title('Streamwise Velocity ($u$) Field')
    ax_u.set_ylabel('$y$')

    # Transverse Velocity (v)
    ax_v = axes[1]
    cf2 = ax_v.contourf(X, Y, V, levels=50, cmap='jet')
    fig.colorbar(cf2, ax=ax_v, label='v-velocity')
    ax_v.set_title('Transverse Velocity ($v$) Field')
    ax_v.set_ylabel('$y$')

    # Pressure (p)
    ax_p = axes[2]
    cf3 = ax_p.contourf(X, Y, P, levels=50, cmap='coolwarm')
    fig.colorbar(cf3, ax=ax_p, label='Pressure')
    ax_p.set_title('Pressure ($p$) Field')
    ax_p.set_xlabel('$x$')
    ax_p.set_ylabel('$y$')

    # Draw the airfoil boundary explicitly on each plot
    poly_x, poly_y = airfoil_poly.exterior.xy
    for ax in axes:
        ax.plot(poly_x, poly_y, 'k-', linewidth=2)
        ax.fill(poly_x, poly_y, color='white')
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.show()


def plot_residual_field(model_path, Re=1000.0, x_range=(-3, 5), y_range=(-3, 3), resolution=200):
    """Generates a 2D heatmap of the Navier-Stokes PDE residuals."""
    from naca_pinn import compute_pde_residuals

    # 1. Load the model
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Get airfoil polygon for masking
    _, _, _, _, airfoil_poly, _ = generate_naca_polygon(num_points=600, m=0.0, p=0.0, t=0.12)

    # 2. Create evaluation grid
    x_grid = np.linspace(x_range[0], x_range[1], resolution)
    y_grid = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = X.flatten()
    y_flat = Y.flatten()

    # 3. Mask out points inside the airfoil
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points)

    # 4. Tensors WITH gradients
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)

    # 5. Compute Residuals
    # compute_pde_residuals automatically uses get_uvp internally now
    res = compute_pde_residuals(model, x_t, y_t)
    res_np = res.detach().cpu().numpy().flatten()

    # Apply mask
    res_np[is_inside] = np.nan
    Res = res_np.reshape(X.shape)

    # 6. Plot the heatmap
    plt.figure(figsize=(12, 6))

    vmax = np.nanpercentile(Res, 98)

    cf = plt.contourf(X, Y, Res, levels=50, cmap='hot', vmax=vmax)
    plt.colorbar(cf, label='PDE Residual (Mean Squared Error)')

    plt.title('Navier-Stokes PDE Residual Heatmap')
    plt.xlabel('$x$')
    plt.ylabel('$y$')

    poly_x, poly_y = airfoil_poly.exterior.xy
    plt.plot(poly_x, poly_y, 'c-', linewidth=2)
    plt.fill(poly_x, poly_y, color='black')

    plt.axis('equal')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # plot_shapely_geometry(m=0.0, p=0.0, t=0.12)

    # Make sure these paths match your XFOIL files!
    plot_viscous_validation(
        model_path='data/viscous_pinn_0012_Re1000.pth',
        cp_path='xfoil_cp_0012.txt',
        dump_path='xfoil_dump_0012.txt',
        Re=1000.0
    )

    plot_boundary_layer_profiles('data/viscous_pinn_0012_Re1000.pth', stations=[0.2, 0.5, 0.8])

    plot_flow_fields('data/viscous_pinn_0012_Re1000.pth', Re=1000.0)

    plot_residual_field('data/viscous_pinn_0012_Re1000.pth', Re=1000.0)