import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from euler_deeponet import EulerDeepONet

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")

def analytical_velocity(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0, alpha=0.0):
    Z = X + 1j * Y
    Delta = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zeta = np.where(np.abs(0.5 * (Z + Delta)) >= np.abs(0.5 * (Z - Delta)),
                    0.5 * (Z + Delta), 0.5 * (Z - Delta))
    z0 = mu_x + 1j * mu_y
    R = np.sqrt((c - mu_x) ** 2 + mu_y ** 2)
    Gamma = 4 * np.pi * R * np.sin(alpha - np.angle(c - z0))

    V_zeta = (np.exp(-1j * alpha)
              - np.exp(1j * alpha) * R ** 2 / (zeta - z0) ** 2
              - 1j * Gamma / (2 * np.pi * (zeta - z0)))
    dz_dzeta = 1.0 - c ** 2 / zeta ** 2

    is_te = np.abs(zeta - c) < 1e-6
    V_te = ((2 * np.exp(1j * alpha) * R ** 2 / (c - z0) ** 3 + 1j * Gamma / (2 * np.pi * (c - z0) ** 2))
            / (2 * c ** 2 / c ** 3))
    safe = np.where(np.abs(dz_dzeta) < 1e-3, dz_dzeta + 1e-4j, dz_dzeta)
    V_z = np.where(is_te, V_te, V_zeta / safe)

    return V_z.real, -V_z.imag


def deeponet_inference(model, X, Y, mu_x=-0.1, mu_y=0.0):
    """
    Extracts (u, v, p) from the DeepONet for a specific airfoil geometry.
    """
    # 1. Flatten the spatial grid
    x_flat = X.ravel()
    y_flat = Y.ravel()

    # 2. Create the parameter arrays (same length as the spatial grid)
    mu_x_arr = np.full_like(x_flat, mu_x)
    mu_y_arr = np.full_like(y_flat, mu_y)

    # 3. Convert to Tensors
    mu_tensor = torch.tensor(np.column_stack((mu_x_arr, mu_y_arr)), dtype=torch.float32).to(device)
    xy_tensor = torch.tensor(np.column_stack((x_flat, y_flat)), dtype=torch.float32).to(device)

    # 4. Forward Pass
    with torch.no_grad():
        u, v, p = model(mu_tensor, xy_tensor)

    # 5. Reshape back to the grid for plotting
    U = u.cpu().numpy().reshape(X.shape)
    V = v.cpu().numpy().reshape(X.shape)
    P = p.cpu().numpy().reshape(X.shape)

    return U, V, P


def plot_diagnostics(model_path="data/euler_deeponet.pth", test_mu_x=-0.1, test_mu_y=0.02):
    model = EulerDeepONet().to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"--- Loaded DeepONet Model for mu_x={test_mu_x}, mu_y={test_mu_y} ---")
    except Exception as e:
        print(f"Using untrained model: {e}")
    model.eval()

    # Grid setup
    coords = np.linspace(-4, 4, 300)
    X, Y = np.meshgrid(coords, coords)

    # 1. Calculate Analytical Solution for the test parameters
    U_a, V_a = analytical_velocity(X, Y, mu_x=test_mu_x, mu_y=test_mu_y)
    Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)
    P_a = 0.5 * (1.0 - Mag_a ** 2)

    # 2. Extract DeepONet Prediction for the test parameters
    U_p, V_p, P_p = deeponet_inference(model, X, Y, mu_x=test_mu_x, mu_y=test_mu_y)
    Mag_p = np.sqrt(U_p ** 2 + V_p ** 2)

    # Clip analytical fields to suppress the internal leading-edge singularity
    Mag_a = np.clip(Mag_a, 0, 2.5)
    P_a = np.clip(P_a, -2.0, 1.0)

    # Calculate Errors
    Err_V = np.abs(Mag_p - Mag_a)
    Err_P = np.abs(P_p - P_a)

    # 3. Generate the specific test airfoil boundary for plotting
    R = np.sqrt((1.0 - test_mu_x) ** 2 + test_mu_y ** 2)
    theta = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    zeta = (test_mu_x + 1j * test_mu_y) + R * np.exp(1j * theta)
    z = zeta + (1.0 / zeta)
    airfoil = np.column_stack((z.real, z.imag))

    # locate the leading edge
    le_idx = np.argmin(airfoil[:, 0])
    le_x, le_y = airfoil[le_idx, 0], airfoil[le_idx, 1]

    # Mask errors inside the airfoil and near singularities
    dist_to_te = np.sqrt((X - 2.0) ** 2 + Y ** 2)
    dist_to_le = np.sqrt((X - le_x) ** 2 + (Y - le_y) ** 2)

    mask_radius = 0.15
    Err_V[dist_to_le < mask_radius] = 0.0
    Err_V[dist_to_te < mask_radius] = 0.0
    Err_P[dist_to_le < mask_radius] = 0.0
    Err_P[dist_to_te < mask_radius] = 0.0

    print("\n--- Error Diagnostics ---")
    print(f"Max Velocity Error: {np.max(Err_V):.4f}")
    print(f"Mean Velocity Error: {np.mean(Err_V):.4f}")
    print("-------------------------\n")

    # 3. Generate the specific test airfoil boundary for plotting
    R = np.sqrt((1.0 - test_mu_x) ** 2 + test_mu_y ** 2)
    theta = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    zeta = (test_mu_x + 1j * test_mu_y) + R * np.exp(1j * theta)
    z = zeta + (1.0 / zeta)
    airfoil = np.column_stack((z.real, z.imag))

    # Plotting: 2 Rows (Velocity, Pressure), 3 Columns (PINN, Analytical, Error)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    v_max = 2.0
    p_min, p_max = -1.0, 1.0
    err_max = 0.15

    panels = [
        (Mag_p, "DeepONet Velocity Field", "jet", 0, v_max),
        (Mag_a, "Analytical Velocity Field", "jet", 0, v_max),
        (Err_V, "Velocity Error", "viridis", 0, err_max),
        (P_p, "DeepONet Pressure", "seismic", p_min, p_max),
        (P_a, "Analytical Pressure", "seismic", p_min, p_max),
        (Err_P, "Pressure Error", "viridis", 0, err_max),
    ]

    for ax, (field, title, cmap, vmin, vmax) in zip(axes.flatten(), panels):
        cf = ax.contourf(X, Y, field, levels=np.linspace(vmin, vmax, 50), cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=ax, fraction=0.046, format='%.3g')

        if "Velocity Field" in title:
            ax.streamplot(X, Y, U_p, V_p, density=1.0, color="white", linewidth=0.5, arrowsize=0.5)

        ax.add_patch(Polygon(airfoil, closed=True, facecolor="white", edgecolor="black", lw=1.5, zorder=5))
        ax.set_title(title, fontweight='bold')
        ax.set_xlim(-4, 4)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")

    os.makedirs('figures', exist_ok=True)
    plt.tight_layout()
    # Save the figure with the parameters in the filename
    filename = f"figures/flow_deeponet_{test_mu_x}_{test_mu_y}.png"
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")


if __name__ == "__main__":
    # Original symmetric airfoil
    plot_diagnostics(test_mu_x=-0.1, test_mu_y=0.0)
    # Test a cambered, asymmetrical airfoil
    plot_diagnostics(test_mu_x=-0.1, test_mu_y=0.05)