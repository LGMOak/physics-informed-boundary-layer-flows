import torch
import numpy as np
import matplotlib.pyplot as plt
import shapely
import matplotlib.colors as colors

# Import your existing functions
from naca_pinn import ViscousPINN, compute_pde_residuals, generate_naca_polygon, device


def plot_spatial_residuals(model_path, Re=200.0, resolution=200, x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    print(f"Loading model from: {model_path}")

    # 1. Load the trained baseline model
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Create a dense spatial grid
    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = torch.tensor(X.flatten(), dtype=torch.float32, requires_grad=True).view(-1, 1).to(device)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32, requires_grad=True).view(-1, 1).to(device)

    # 3. Compute PDE residuals
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, x_flat, y_flat)

    # Calculate total residual magnitude
    res_mag = torch.sqrt(res_cont ** 2 + res_mom_x ** 2 + res_mom_y ** 2)
    res_mag = res_mag.detach().cpu().numpy().reshape(X.shape)

    # 4. Mask the inside of the airfoil so it doesn't skew the plot
    _, _, airfoil_poly = generate_naca_polygon()
    pts = shapely.points(X.flatten(), Y.flatten())
    is_inside = shapely.contains(airfoil_poly, pts).reshape(X.shape)
    res_mag[is_inside] = np.nan

    # 5. Plotting
    fig, ax = plt.subplots(figsize=(10, 6))

    # Using a LogNorm because residuals usually span several orders of magnitude
    vmin = max(1e-4, np.nanmin(res_mag))
    vmax = np.nanmax(res_mag)

    cf = ax.contourf(X, Y, res_mag, levels=100, cmap='inferno', norm=colors.LogNorm(vmin=vmin, vmax=vmax))
    fig.colorbar(cf, ax=ax, label='PDE Residual Magnitude (Log Scale)')

    # Draw the airfoil body
    poly_x, poly_y = airfoil_poly.exterior.xy
    ax.plot(poly_x, poly_y, color='white', linewidth=1.5)
    ax.fill(poly_x, poly_y, color='black')

    ax.set_title(f"Spatial PDE Residual Distribution\nModel: {model_path.split('/')[-1]}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect('equal')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Point this to your trained Pure Uniform method
    plot_spatial_residuals("data/viscous_pinn_0012_Re200_pure_uniform.pth")