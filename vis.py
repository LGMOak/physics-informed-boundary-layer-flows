import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from euler_deeponet import EulerDeepONet, generate_foil_boundary, is_exterior, get_cylinder_radius

# Determine device
device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Visualization running on: {device}")


def analytical_velocity(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0, alpha=0.0):
    """Calculates the exact analytical inviscid velocity field for a Joukowsky airfoil."""
    Z = X + 1j * Y
    z0 = mu_x + 1j * mu_y
    R = get_cylinder_radius(mu_x, mu_y, c)
    Gamma = 4 * np.pi * R * np.sin(alpha + np.angle(1.0 - z0))

    # Check if we are evaluating a 1D boundary loop to avoid multi-valued square roots
    if len(X.shape) == 1 or X.shape[0] == 1:
        theta_surf = np.linspace(0, 2 * np.pi, len(X.flatten()), endpoint=False)
        zeta = z0 + R * np.exp(1j * theta_surf)
    else:
        Delta = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
        zeta = np.where(np.abs(0.5 * (Z + Delta)) >= np.abs(0.5 * (Z - Delta)),
                        0.5 * (Z + Delta), 0.5 * (Z - Delta))

    V_zeta = (np.exp(-1j * alpha)
              - np.exp(1j * alpha) * R ** 2 / (zeta - z0) ** 2
              - 1j * Gamma / (2 * np.pi * (zeta - z0)))

    dz_dzeta = 1.0 - c ** 2 / zeta ** 2

    # Smooth thresholding near singular trailing edge cusp
    is_te = np.abs(zeta - c) < 0.04
    V_te = ((2 * np.exp(1j * alpha) * R ** 2 / (c - z0) ** 3
             + 1j * Gamma / (2 * np.pi * (c - z0) ** 2))
            / (2 / c))

    safe_dz = np.where(is_te, 1.0, dz_dzeta)
    V_z = np.where(is_te, V_te, V_zeta / safe_dz)

    return V_z.real, -V_z.imag


def plot_deeponet_diagnostics(mu_x=-0.12, mu_y=0.07, c=1.0):
    """
    Instantly evaluates the trained DeepONet on a specified geometry
    and saves a qualitative field comparison against the analytical solution.
    """
    model_path = 'data/euler_deeponet.pth'
    if not os.path.exists(model_path):
        print(f"Could not find trained model at {model_path}. Please train your DeepONet first.")
        return

    # Load the trained DeepONet
    model = EulerDeepONet(hidden_dim=256, p=96).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Successfully loaded DeepONet from {model_path}")

    # Generate spatial coordinate grid
    coords = np.linspace(-4, 4, 300)
    X, Y = np.meshgrid(coords, coords)
    ext = is_exterior(X.ravel(), Y.ravel(), mu_x=mu_x, mu_y=mu_y, c=c).reshape(X.shape)

    # 1. Compute Analytical Fields
    U_a, V_a = analytical_velocity(X, Y, mu_x=mu_x, mu_y=mu_y, c=c)
    Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)
    P_a = 0.5 * (1.0 - Mag_a ** 2)

    # Clip extreme values around singularities for beautiful plotting
    Mag_a = np.clip(Mag_a, 0.0, 2.5)
    P_a = np.clip(P_a, -2.0, 1.0)

    # 2. Query DeepONet (Inference is nearly instantaneous!)
    # Format inputs to match DeepONet's batched expectations:
    # mu_branch shape: (B, 2) -> (1, 2)
    # xy_trunk shape: (B, N, 2) -> (1, N_points, 2)
    mu_tensor = torch.tensor([[mu_x, mu_y]], dtype=torch.float32).to(device)
    xy_tensor = torch.stack([
        torch.tensor(X.ravel(), dtype=torch.float32),
        torch.tensor(Y.ravel(), dtype=torch.float32)
    ], dim=1).unsqueeze(0).to(device)  # Shape: (1, 90000, 2)

    with torch.no_grad():
        preds = model(mu_tensor, xy_tensor)  # Shape: (1, 90000, 3)

    U_p = preds[0, :, 0].cpu().numpy().reshape(X.shape)
    V_p = preds[0, :, 1].cpu().numpy().reshape(X.shape)
    P_p = preds[0, :, 2].cpu().numpy().reshape(X.shape)
    Mag_p = np.sqrt(U_p ** 2 + V_p ** 2)

    # 3. Mask interior coordinates (inside the airfoil)
    def mask_interior(field):
        masked_field = np.array(field, dtype=float)
        masked_field[~ext] = np.nan
        return masked_field

    Mag_a, P_a, U_a, V_a = map(mask_interior, [Mag_a, P_a, U_a, V_a])
    Mag_p, P_p, U_p, V_p = map(mask_interior, [Mag_p, P_p, U_p, V_p])

    # Compute absolute differences
    Err_V = np.abs(Mag_p - Mag_a)
    Err_P = np.abs(P_p - P_a)

    # Generate smooth streamline arrays
    def prepare_streamlines(U, V):
        return np.where(np.isfinite(U), U, 1.0), np.where(np.isfinite(V), V, 0.0)

    Up_s, Vp_s = prepare_streamlines(U_p, V_p)
    Ua_s, Va_s = prepare_streamlines(U_a, V_a)

    # Load airfoil boundary geometry for patching the plot interior
    x_b, y_b, _, _ = generate_foil_boundary(300, mu_x=mu_x, mu_y=mu_y, c=c)
    airfoil_vertices = np.column_stack([x_b.cpu().numpy().flatten(), y_b.cpu().numpy().flatten()])

    # Build qualitative grid plot
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f'DeepONet Operator Performance | mu_x={mu_x} mu_y={mu_y}', fontsize=15, fontweight='bold')

    v_max = 2.0
    err_v_max = max(float(np.nanpercentile(Err_V[np.isfinite(Err_V)], 98)), 0.02)
    err_p_max = max(float(np.nanpercentile(Err_P[np.isfinite(Err_P)], 98)), 0.02)

    panels = [
        (Mag_p, 'DeepONet Predicted Velocity', 'jet', 0.0, v_max, Up_s, Vp_s),
        (Mag_a, 'Exact Analytical Velocity', 'jet', 0.0, v_max, Ua_s, Va_s),
        (Err_V, 'Velocity Field Absolute Error', 'viridis', 0.0, err_v_max, None, None),
        (P_p, 'DeepONet Predicted Pressure', 'seismic', -1.0, 1.0, None, None),
        (P_a, 'Exact Analytical Pressure', 'seismic', -1.0, 1.0, None, None),
        (Err_P, 'Pressure Field Absolute Error', 'viridis', 0.0, err_p_max, None, None),
    ]

    for ax, (field, title, cmap, vmin, vmax, Us, Vs) in zip(axes.flatten(), panels):
        levels = np.linspace(vmin, vmax, 50)
        cf = ax.contourf(X, Y, field, levels=levels, cmap=cmap, extend='both')
        fig.colorbar(cf, ax=ax)

        if Us is not None:
            ax.streamplot(coords, coords, Us, Vs, density=1.0, color='white', linewidth=0.5)

        # Draw physical airfoil boundary
        ax.add_patch(Polygon(airfoil_vertices, closed=True, facecolor='lightgray', edgecolor='black', lw=1.5, zorder=5))
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect('equal')

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/deeponet_fields_{mu_x}_{mu_y}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved Qualitative Diagnostics Plot to: {out_path}")
    plt.close()


if __name__ == "__main__":
    # Test a symmetric case
    plot_deeponet_diagnostics(mu_x=-0.12, mu_y=0.0)
    # Test a cambered case
    plot_deeponet_diagnostics(mu_x=-0.12, mu_y=0.08)