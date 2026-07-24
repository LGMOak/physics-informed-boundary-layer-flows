import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device


def plot_pde_residuals(model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=300):
    print(f"Loading PINN model from {model_path}...")
    model = ViscousPINN(Re=Re).to(device)

    if not os.path.exists(model_path):
        print(f"Error: Could not find model at {model_path}. Run training first.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Create dense grid over the Wind Tunnel domain
    print("Generating evaluation grid...")
    x_grid = np.linspace(-5.0, 5.0, resolution)
    y_grid = np.linspace(-3.0, 3.0, int(resolution * (3.0 / 6.5)))  # Scaled to maintain aspect ratio
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)

    print("Evaluating Physics Gradients (this may take a moment)...")
    u, v, press = model(x_flat, y_flat)

    # Note: create_graph=True is absolutely required here to allow second derivatives
    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    # First derivatives
    u_x, u_y = grad(u, x_flat), grad(u, y_flat)
    v_x, v_y = grad(v, x_flat), grad(v, y_flat)
    p_x, p_y = grad(press, x_flat), grad(press, y_flat)

    # Second derivatives
    u_xx, u_yy = grad(u_x, x_flat), grad(u_y, y_flat)
    v_xx, v_yy = grad(v_x, x_flat), grad(v_y, y_flat)

    inv_Re = 1.0 / Re

    # Calculate absolute residuals
    print("Calculating absolute Navier-Stokes residuals...")
    cont = torch.abs(u_x + v_y).detach().cpu().numpy().reshape(X.shape)
    mom_x = torch.abs(u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)).detach().cpu().numpy().reshape(X.shape)
    mom_y = torch.abs(u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)).detach().cpu().numpy().reshape(X.shape)

    # Mask the interior of the airfoil so we don't plot internal singularities
    print("Masking airfoil interior...")
    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    test_points = shapely.points(X.flatten(), Y.flatten())
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)

    cont[is_inside] = np.nan
    mom_x[is_inside] = np.nan
    mom_y[is_inside] = np.nan

    print("Generating heatmaps...")
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fields = [
        (cont, 'Continuity Residual (Mass Conservation)', 'magma'),
        (mom_x, 'X-Momentum Residual', 'inferno'),
        (mom_y, 'Y-Momentum Residual', 'inferno')
    ]

    poly_x, poly_y = airfoil_poly.exterior.xy

    for i, (field, title, cmap) in enumerate(fields):
        # Clip top 0.1% of outliers to prevent single-pixel spikes from ruining the scale
        vmax = np.nanpercentile(field, 99.9)

        # Use pcolormesh with a LogNorm scale for high dynamic range
        cf = axes[i].pcolormesh(X, Y, field, norm=LogNorm(vmin=1e-4, vmax=vmax), cmap=cmap, shading='nearest')

        # Format colorbar
        cbar = fig.colorbar(cf, ax=axes[i], pad=0.02)
        cbar.set_label('Abs. Error (Log Scale)', fontsize=10)

        # Draw Airfoil
        axes[i].plot(poly_x, poly_y, color='white', linewidth=1.5)
        axes[i].fill(poly_x, poly_y, color='black')

        axes[i].set_title(title, fontweight='bold')
        axes[i].set_aspect('equal')
        axes[i].set_ylabel('y')

    axes[-1].set_xlabel('x')
    plt.tight_layout()

    os.makedirs('figures', exist_ok=True)
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    save_path = f'figures/pde_residuals_{tag}_Re{int(Re)}.png'
    plt.savefig(save_path, dpi=150)
    print(f"Saved residual plots to {save_path}")
    plt.show()


if __name__ == "__main__":
    # Test for NACA 0012
    TAG_0012 = "0012"
    RE = 200.0
    plot_pde_residuals(f"data/viscous_pinn_{TAG_0012}_Re{int(RE)}.pth", Re=RE, m=0.0, p=0.0, t=0.12)

    # Test for NACA 2412 (Uncomment if you want to run both sequentially)
    # TAG_2412 = "2412"
    # plot_pde_residuals(f"data/viscous_pinn_{TAG_2412}_Re{int(RE)}.pth", Re=RE, m=0.02, p=0.4, t=0.12)