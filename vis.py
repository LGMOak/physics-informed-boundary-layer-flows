import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from euler_pinn import EulerPINN, generate_foil_boundary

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

def pinn_inference(model, X, Y):
    """
    Directly extracts (u, v, p) from PINN
    """
    x_t = torch.tensor(X.ravel(), dtype=torch.float32).view(-1, 1).requires_grad_(True)
    y_t = torch.tensor(Y.ravel(), dtype=torch.float32).view(-1, 1).requires_grad_(True)

    u, v, p = model(x_t, y_t)

    U = u.detach().numpy().reshape(X.shape)
    V = v.detach().numpy().reshape(X.shape)
    P = p.detach().numpy().reshape(X.shape)

    return U, V, P

def plot_diagnostics(model_path="data/euler_pinn.pth"):
    model = EulerPINN()
    try:
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        print("--- Model Loaded ---")
    except Exception as e:
        print(f"Using untrained model: {e}")
    model.eval()

    # Grid setup
    coords = np.linspace(-4, 4, 300)
    X, Y = np.meshgrid(coords, coords)

    # Calculate Analytical Velocities
    U_a, V_a = analytical_velocity(X, Y)
    Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)

    # Calculate Analytical Pressure (Bernoulli: P = 0.5 * (1 - V^2))
    P_a = 0.5 * (1.0 - Mag_a ** 2)

    # Extract PINN Velocities AND Pressure directly
    U_p, V_p, P_p = pinn_inference(model, X, Y)
    Mag_p = np.sqrt(U_p ** 2 + V_p ** 2)

    # Clip analytical fields to suppress the internal leading-edge singularity
    Mag_a = np.clip(Mag_a, 0, 2.5)
    P_a = np.clip(P_a, -2.0, 1.0)

    # Calculate Errors
    Err_V = np.abs(Mag_p - Mag_a)
    Err_P = np.abs(P_p - P_a)

    # Mask errors inside the airfoil and singularities so they don't blow up the max stats
    dist_to_le = np.sqrt((X - (-2.0)) ** 2 + Y ** 2)
    dist_to_te = np.sqrt((X - 2.0) ** 2 + Y ** 2)
    mask_radius = 0.15
    Err_V[dist_to_le < mask_radius] = 0.0
    Err_V[dist_to_te < mask_radius] = 0.0
    Err_P[dist_to_le < mask_radius] = 0.0
    Err_P[dist_to_te < mask_radius] = 0.0

    dist_to_nose = np.sqrt((X - (-2.0)) ** 2 + Y ** 2)
    Err_V[dist_to_nose < 0.1] = 0.0
    Err_P[dist_to_nose < 0.1] = 0.0

    print("\n--- Error Diagnostics ---")
    print(f"Max Velocity Error: {np.max(Err_V):.4f}")
    print(f"Mean Velocity Error: {np.mean(Err_V):.4f}")
    print(f"Max Pressure Error: {np.max(Err_P):.4f}")
    print("-------------------------\n")

    # Get boundary coordinates for plotting (convert from tensors to numpy)
    x_b, y_b, _, _ = generate_foil_boundary(300)
    airfoil = np.column_stack((x_b.cpu().detach().numpy().flatten(),
                               y_b.cpu().detach().numpy().flatten()))

    # Plotting: 2 Rows (Velocity, Pressure), 3 Columns (PINN, Analytical, Error)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # Define max/min scales for consistent colorbars
    v_max = 2.0
    p_min, p_max = -1.0, 1.0
    err_max = 0.05

    panels = [
        # Row 1: Velocity
        (Mag_p, "PINN Velocity Field", "jet", 0, v_max),
        (Mag_a, "Analytical Velocity Field", "jet", 0, v_max),
        (Err_V, "Velocity Error", "viridis", 0, err_max),
        # Row 2: Pressure
        (P_p, "PINN Pressure", "seismic", p_min, p_max),
        (P_a, "Analytical Pressure", "seismic", p_min, p_max),
        (Err_P, "Pressure Error", "viridis", 0, err_max),
    ]

    for ax, (field, title, cmap, vmin, vmax) in zip(axes.flatten(), panels):
        cf = ax.contourf(X, Y, field,levels=np.linspace(vmin, vmax, 50), cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=ax, fraction=0.046, format='%.3g')

        # Only overlay streamlines on the velocity plots (first 3)
        if "Velocity Field" in title:
            ax.streamplot(X, Y, U_p, V_p, density=1.0, color="white", linewidth=0.5, arrowsize=0.5)

        ax.add_patch(Polygon(airfoil, closed=True, facecolor="white", edgecolor="black", lw=1.5, zorder=5))
        ax.set_title(title, fontweight='bold')
        ax.set_xlim(-4, 4)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")

    os.makedirs('figures', exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/flow_diagnostics.png", dpi=150)
    print("Saved figures/flow_diagnostics.png")

if __name__ == "__main__":
    plot_diagnostics()