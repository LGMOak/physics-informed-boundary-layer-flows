import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from euler_pinn import EulerPINN, generate_foil_boundary, is_exterior, get_cylinder_radius, device


def analytical_velocity(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0, alpha=0.0):
    Z = X + 1j * Y
    z0 = mu_x + 1j * mu_y
    R = get_cylinder_radius(mu_x, mu_y, c)
    Gamma = 4 * np.pi * R * np.sin(alpha + np.angle(1.0 - z0))

    # ENHANCED FIX: Check if coordinates represent the explicit surface boundary loop
    # If points are on the surface, calculate zeta directly to avoid multi-valued square roots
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

    # Smooth thresholding right next to the singular trailing edge cusp
    is_te = np.abs(zeta - c) < 0.04
    V_te = ((2 * np.exp(1j * alpha) * R ** 2 / (c - z0) ** 3
             + 1j * Gamma / (2 * np.pi * (c - z0) ** 2))
            / (2 / c))

    safe_dz = np.where(is_te, 1.0, dz_dzeta)
    V_z = np.where(is_te, V_te, V_zeta / safe_dz)

    return V_z.real, -V_z.imag


def plot_diagnostics(mu_x=-0.1, mu_y=0.0, c=1.0):
    model_path = f'data/euler_pinn_{mu_x}_{mu_y}.pth'

    # Initialize with correct Gamma
    R = get_cylinder_radius(mu_x, mu_y, c)
    z0 = mu_x + 1j * mu_y
    Gamma_analytical = 4 * np.pi * R * np.sin(np.angle(1.0 - z0))

    model = EulerPINN(gamma=Gamma_analytical).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"--- Loaded: {model_path} ---")
    except Exception as e:
        print(f"Error loading {model_path}: {e}. Train the model first.")
        return
    model.eval()

    coords = np.linspace(-4, 4, 300)
    X, Y = np.meshgrid(coords, coords)
    ext = is_exterior(X.ravel(), Y.ravel(), mu_x=mu_x, mu_y=mu_y, c=c).reshape(X.shape)

    # 1. Analytical Fields
    U_a, V_a = analytical_velocity(X, Y, mu_x=mu_x, mu_y=mu_y, c=c)
    Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)
    P_a = 0.5 * (1.0 - Mag_a ** 2)
    Mag_a, P_a = np.clip(Mag_a, 0.0, 2.5), np.clip(P_a, -2.0, 1.0)

    # 2. PINN Fields
    x_t = torch.tensor(X.ravel(), dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(Y.ravel(), dtype=torch.float32).view(-1, 1).to(device)
    with torch.no_grad():
        u_p, v_p, p_p = model(x_t, y_t)
    U_p = u_p.cpu().numpy().reshape(X.shape)
    V_p = v_p.cpu().numpy().reshape(X.shape)
    P_p = p_p.cpu().numpy().reshape(X.shape)
    Mag_p = np.sqrt(U_p ** 2 + V_p ** 2)

    # 3. Mask out the interior
    def mask_ext(F):
        out = np.array(F, dtype=float)
        out[~ext] = np.nan
        return out

    Mag_a, P_a, U_a, V_a = mask_ext(Mag_a), mask_ext(P_a), mask_ext(U_a), mask_ext(V_a)
    Mag_p, P_p, U_p, V_p = mask_ext(Mag_p), mask_ext(P_p), mask_ext(U_p), mask_ext(V_p)

    Err_V = np.abs(Mag_p - Mag_a)
    Err_P = np.abs(P_p - P_a)

    # Plotting
    x_b, y_b, _, _ = generate_foil_boundary(300, mu_x=mu_x, mu_y=mu_y, c=c)
    airfoil = np.column_stack([x_b.cpu().numpy().flatten(), y_b.cpu().numpy().flatten()])

    def stream_fill(U, V):
        return (np.where(np.isfinite(U), U, 1.0), np.where(np.isfinite(V), V, 0.0))

    Up_s, Vp_s = stream_fill(U_p, V_p)
    Ua_s, Va_s = stream_fill(U_a, V_a)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f'Euler PINN vs Analytical | mu_x={mu_x} mu_y={mu_y}', fontsize=14, fontweight='bold')

    v_max = 2.0
    err_v_max = max(float(np.nanpercentile(Err_V, 98)), 0.02)
    err_p_max = max(float(np.nanpercentile(Err_P, 98)), 0.02)

    panels = [
        (Mag_p, 'PINN Velocity', 'jet', 0, v_max, Up_s, Vp_s),
        (Mag_a, 'Analytical Velocity', 'jet', 0, v_max, Ua_s, Va_s),
        (Err_V, 'Velocity |Error|', 'viridis', 0, err_v_max, None, None),
        (P_p, 'PINN Pressure', 'seismic', -1, 1, None, None),
        (P_a, 'Analytical Pressure', 'seismic', -1, 1, None, None),
        (Err_P, 'Pressure |Error|', 'viridis', 0, err_p_max, None, None),
    ]

    for ax, (field, title, cmap, vmin, vmax, Us, Vs) in zip(axes.flatten(), panels):
        contour_levels = np.linspace(vmin, vmax, 50)

        cf = ax.contourf(X, Y, field, levels=contour_levels, cmap=cmap, extend='both')
        fig.colorbar(cf, ax=ax)
        if Us is not None:
            ax.streamplot(coords, coords, Us, Vs, density=1.0, color='white', linewidth=0.5)
        ax.add_patch(Polygon(airfoil, closed=True, facecolor='white', edgecolor='black', lw=1.5, zorder=5))
        ax.set_title(title, fontweight='bold')
        ax.set_xlim(-4, 4);
        ax.set_ylim(-3, 3);
        ax.set_aspect('equal')

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/diagnostics_{mu_x}_{mu_y}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved Qualitative Field Plot: {out_path}")
    plt.close()


if __name__ == "__main__":
    plot_diagnostics(mu_x=-0.1, mu_y=0.0)
    plot_diagnostics(mu_x=-0.1, mu_y=0.05)