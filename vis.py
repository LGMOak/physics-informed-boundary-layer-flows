import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from euler_pinn import EulerPINN, get_cylinder_radius, device


def get_analytical_gamma(mu_x, mu_y, c=1.0, alpha=0.0):
    R = get_cylinder_radius(mu_x, mu_y, c)
    z0 = mu_x + 1j * mu_y
    # Note: Using your exact formula from training.
    # (If you want positive lift later, change the '-' to a '+')
    Gamma_phys = 4 * np.pi * R * np.sin(alpha - np.angle(c - z0))
    return Gamma_phys, R


def analytical_velocity(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0, alpha=0.0):
    Z = X + 1j * Y
    Delta = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zeta = np.where(np.abs(0.5 * (Z + Delta)) >= np.abs(0.5 * (Z - Delta)),
                    0.5 * (Z + Delta), 0.5 * (Z - Delta))

    z0 = mu_x + 1j * mu_y
    Gamma_phys, R = get_analytical_gamma(mu_x, mu_y, c, alpha)

    # Complex velocity in computational plane
    V_zeta = (np.exp(-1j * alpha)
              - np.exp(1j * alpha) * R ** 2 / (zeta - z0) ** 2
              - 1j * Gamma_phys / (2 * np.pi * (zeta - z0)))

    dz_dzeta = 1.0 - c ** 2 / zeta ** 2

    # Avoid singularity at the exact trailing edge
    safe_dz = np.where(np.abs(dz_dzeta) < 1e-4, dz_dzeta + 1e-4j, dz_dzeta)
    V_z = V_zeta / safe_dz

    return V_z.real, -V_z.imag


def pinn_physical_inference(model, X, Y, mu_x, mu_y, c=1.0):
    """Maps physical grid to computational plane, queries PINN, maps back."""
    Z = X + 1j * Y

    # 1. Invert Joukowsky mapping to find computational coordinates
    Delta = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zeta = np.where(np.abs(0.5 * (Z + Delta)) >= np.abs(0.5 * (Z - Delta)),
                    0.5 * (Z + Delta), 0.5 * (Z - Delta))

    chi = zeta.real
    eta = zeta.imag

    # 2. Query the PINN in the computational domain
    chi_t = torch.tensor(chi.ravel(), dtype=torch.float32).view(-1, 1).to(device)
    eta_t = torch.tensor(eta.ravel(), dtype=torch.float32).view(-1, 1).to(device)

    with torch.no_grad():
        u_c, v_c = model(chi_t, eta_t)

    u_c = u_c.cpu().numpy().reshape(X.shape)
    v_c = v_c.cpu().numpy().reshape(X.shape)

    # 3. Chain rule: Map computational velocity back to physical velocity
    V_zeta_pinn = u_c - 1j * v_c
    dz_dzeta = 1.0 - c ** 2 / zeta ** 2
    safe_dz = np.where(np.abs(dz_dzeta) < 1e-4, dz_dzeta + 1e-4j, dz_dzeta)

    V_z_pinn = V_zeta_pinn / safe_dz

    return V_z_pinn.real, -V_z_pinn.imag


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0):
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)
    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y
    return np.abs(zeta - zeta_0) > (R + 1e-5)


def plot_diagnostics(mu_x=-0.1, mu_y=0.0, c=1.0):
    model_path = f'data/euler_pinn_{mu_x}_{mu_y}.pth'

    Gamma_phys, R = get_analytical_gamma(mu_x, mu_y, c)

    # Need the same scale factor used during training to initialize the model correctly
    z_bnd_dummy = mu_x + 1j * mu_y + R * np.exp(1j * np.linspace(0, 2 * np.pi, 200))
    z_phys_dummy = z_bnd_dummy + (c ** 2 / z_bnd_dummy)
    scale = np.max(z_phys_dummy.real) - np.min(z_phys_dummy.real)
    Gamma_norm = Gamma_phys / scale

    model = EulerPINN(gamma=Gamma_norm, mu_x=mu_x, mu_y=mu_y).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"--- Loaded: {model_path} ---")
    except Exception as e:
        print(f"Warning - untrained model ({e})")
        return
    model.eval()

    coords = np.linspace(-4, 4, 300)
    X, Y = np.meshgrid(coords, coords)
    ext = is_exterior(X.ravel(), Y.ravel(), mu_x=mu_x, mu_y=mu_y, c=c).reshape(X.shape)

    # 1. Analytical Fields
    U_a, V_a = analytical_velocity(X, Y, mu_x=mu_x, mu_y=mu_y, c=c)
    Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)
    P_a = 0.5 * (1.0 - Mag_a ** 2)

    # 2. PINN Physical Fields
    U_p, V_p = pinn_physical_inference(model, X, Y, mu_x, mu_y, c)
    Mag_p = np.sqrt(U_p ** 2 + V_p ** 2)
    P_p = 0.5 * (1.0 - Mag_p ** 2)

    Mag_a, P_a = np.clip(Mag_a, 0.0, 2.5), np.clip(P_a, -2.0, 1.0)
    Mag_p, P_p = np.clip(Mag_p, 0.0, 2.5), np.clip(P_p, -2.0, 1.0)

    def mask_ext(F):
        out = np.array(F, dtype=float)
        out[~ext] = np.nan
        return out

    Mag_a, P_a, U_a, V_a = mask_ext(Mag_a), mask_ext(P_a), mask_ext(U_a), mask_ext(V_a)
    Mag_p, P_p, U_p, V_p = mask_ext(Mag_p), mask_ext(P_p), mask_ext(U_p), mask_ext(V_p)

    Err_V = np.abs(Mag_p - Mag_a)
    Err_P = np.abs(P_p - P_a)

    print(f"\n--- Error Diagnostics  mu_x={mu_x}  mu_y={mu_y} ---")
    print(f"  Velocity : max={np.nanmax(Err_V):.4f}   mean={np.nanmean(Err_V):.4f}")
    print(f"  Pressure : max={np.nanmax(Err_P):.4f}   mean={np.nanmean(Err_P):.4f}")

    # Generate physical airfoil polygon for plotting
    theta = np.linspace(0, 2 * np.pi, 300)
    zeta_b = (mu_x + 1j * mu_y) + R * np.exp(1j * theta)
    z_b = zeta_b + (c ** 2 / zeta_b)
    airfoil = np.column_stack([z_b.real, z_b.imag])

    def stream_fill(U, V):
        return (np.where(np.isfinite(U), U, 1.0),
                np.where(np.isfinite(V), V, 0.0))

    Up_s, Vp_s = stream_fill(U_p, V_p)
    Ua_s, Va_s = stream_fill(U_a, V_a)

    v_max, p_min, p_max = 2.0, -1.0, 1.0
    err_v_max = max(float(np.nanpercentile(Err_V, 97)), 0.02)
    err_p_max = max(float(np.nanpercentile(Err_P, 97)), 0.02)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f'Euler PINN (Trained in $\zeta$-plane) vs Analytical | mu_x={mu_x} mu_y={mu_y}',
                 fontsize=13, fontweight='bold')

    panels = [
        (Mag_p, 'PINN Velocity', 'jet', 0, v_max, Up_s, Vp_s),
        (Mag_a, 'Analytical Velocity', 'jet', 0, v_max, Ua_s, Va_s),
        (Err_V, 'Velocity |Error|', 'viridis', 0, err_v_max, None, None),
        (P_p, 'PINN Pressure', 'seismic', p_min, p_max, None, None),
        (P_a, 'Analytical Pressure', 'seismic', p_min, p_max, None, None),
        (Err_P, 'Pressure |Error|', 'viridis', 0, err_p_max, None, None),
    ]

    for ax, (field, title, cmap, vmin, vmax, Us, Vs) in zip(axes.flatten(), panels):
        cf = ax.contourf(X, Y, field, levels=np.linspace(vmin, vmax, 50),
                         cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        fig.colorbar(cf, ax=ax, fraction=0.046, format='%.3g')

        if Us is not None:
            ax.streamplot(coords, coords, Us, Vs, density=1.0, color='white', linewidth=0.5)

        ax.add_patch(Polygon(airfoil, closed=True, facecolor='white', edgecolor='black', lw=1.5, zorder=5))
        ax.set_title(title, fontweight='bold')
        ax.set_xlim(-4, 4);
        ax.set_ylim(-3, 3);
        ax.set_aspect('equal')

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/computational_diagnostics_{mu_x}_{mu_y}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}\n")
    plt.close()


if __name__ == "__main__":
    plot_diagnostics(mu_x=-0.1, mu_y=0.0)
    plot_diagnostics(mu_x=-0.1, mu_y=0.05)