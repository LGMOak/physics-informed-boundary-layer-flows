import torch
import numpy as np
import os
import csv
import matplotlib.pyplot as plt
from euler_pinn import EulerPINN, generate_foil_boundary, is_exterior, get_cylinder_radius, generate_farfield, device
from vis import analytical_velocity


def validate_model(mu_x=-0.1, mu_y=0.0, c=1.0, experiment_name="Baseline"):
    model_path = f'data/euler_pinn_{mu_x}_{mu_y}.pth'

    # Target Circulation
    R = get_cylinder_radius(mu_x, mu_y, c)
    z0 = mu_x + 1j * mu_y
    Gamma_t = 4 * np.pi * R * np.sin(np.angle(1.0 - z0))

    model = EulerPINN(gamma=Gamma_t).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    except Exception as e:
        print(f"Error loading {model_path}")
        return
    model.eval()

    num_bnd = 1000
    x_b, y_b, nx_b, ny_b = generate_foil_boundary(num_bnd, mu_x=mu_x, mu_y=mu_y, c=c)

    with torch.no_grad():
        u_p, v_p, _ = model(x_b, y_b)

    x_b_np = x_b.cpu().numpy().flatten()
    y_b_np = y_b.cpu().numpy().flatten()

    # Calculate Velocity Magnitudes
    U_a, V_a = analytical_velocity(x_b_np, y_b_np, mu_x, mu_y, c)
    Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)
    Mag_p = np.sqrt(u_p.cpu().numpy().flatten() ** 2 + v_p.cpu().numpy().flatten() ** 2)

    # Cp = 1 - (V / V_inf)^2 (Assuming V_inf = 1.0)
    Cp_a = 1.0 - Mag_a ** 2
    Cp_p = 1.0 - Mag_p ** 2

    # Arc-length parameterisation: LE (s=0) → TE (s=1) on both surfaces.
    le_idx = num_bnd // 2

    def arc_length_normalised(xv, yv):
        """Cumulative arc length along a curve, normalised to [0, 1]."""
        dx = np.diff(xv)
        dy = np.diff(yv)
        ds = np.sqrt(dx ** 2 + dy ** 2)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        return s / s[-1] if s[-1] > 0 else s

    # Upper surface: reverse so it runs LE → TE
    x_up = x_b_np[:le_idx][::-1]
    y_up = y_b_np[:le_idx][::-1]
    cp_a_upper = Cp_a[:le_idx][::-1]
    cp_p_upper = Cp_p[:le_idx][::-1]
    s_upper = arc_length_normalised(x_up, y_up)

    # Lower surface: already runs LE → TE
    x_lo = np.append(x_b_np[le_idx:], x_b_np[0])
    y_lo = np.append(y_b_np[le_idx:], y_b_np[0])
    cp_a_lower = np.append(Cp_a[le_idx:], Cp_a[0])
    cp_p_lower = np.append(Cp_p[le_idx:], Cp_p[0])
    s_lower = arc_length_normalised(x_lo, y_lo)

    # Plot Cp
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_title(f'Surface Pressure Coefficient ($C_p$) | mu_y={mu_y}', fontsize=14)

    ax.plot(s_upper, cp_a_upper, 'k-',  linewidth=2, label='Analytical (Upper)')
    ax.plot(s_lower, cp_a_lower, 'k--', linewidth=2, label='Analytical (Lower)')
    ax.scatter(s_upper, cp_p_upper, color='red',  s=8, alpha=0.7, label='PINN (Upper)')
    ax.scatter(s_lower, cp_p_lower, color='blue', s=8, alpha=0.7, label='PINN (Lower)')

    # LE at s=0, TE at s=1 on both curves
    for xv, label in [(0.0, 'LE'), (1.0, 'TE')]:
        ax.axvline(x=xv, color='gray', linestyle=':', linewidth=1.0, alpha=0.8)
        ax.text(xv, ax.get_ylim()[1] * 0.97, label, ha='center', va='top',
                fontsize=9, color='gray')

    ax.invert_yaxis()
    ax.set_xlabel('Normalised Arc Length', fontsize=11)
    ax.set_ylabel('$C_p$', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

    os.makedirs('figures', exist_ok=True)
    fig.tight_layout()
    fig.savefig(f'figures/cp_plot_{mu_x}_{mu_y}_{experiment_name}.png', dpi=150)
    print(f"Saved Cp Plot: figures/cp_plot_{mu_x}_{mu_y}_{experiment_name}.png")
    plt.close(fig)

    # Metric 1: Global Mean Velocity Error (Sampled Grid)
    coords = np.linspace(-4, 4, 200)
    X, Y = np.meshgrid(coords, coords)
    ext = is_exterior(X.ravel(), Y.ravel(), mu_x=mu_x, mu_y=mu_y, c=c)
    X_ext, Y_ext = X.ravel()[ext], Y.ravel()[ext]

    U_a_ext, V_a_ext = analytical_velocity(X_ext, Y_ext, mu_x, mu_y, c)
    Mag_a_ext = np.sqrt(U_a_ext ** 2 + V_a_ext ** 2)

    x_t = torch.tensor(X_ext, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(Y_ext, dtype=torch.float32).view(-1, 1).to(device)
    with torch.no_grad():
        u_p_ext, v_p_ext, _ = model(x_t, y_t)
    Mag_p_ext = np.sqrt(u_p_ext.cpu().numpy().flatten() ** 2 + v_p_ext.cpu().numpy().flatten() ** 2)

    global_mse = np.mean((Mag_p_ext - Mag_a_ext) ** 2)

    # Metric 2: Max Error at Trailing Edge (Spectral Bias Metric)
    # The trailing edge is exactly at x_b_np == x_max
    te_index = np.argmax(x_b_np)
    max_te_error = np.abs(Mag_p[te_index] - Mag_a[te_index])

    # Metric 3: Circulation (Stokes Theorem check)
    dx = torch.roll(x_b, -1, 0) - x_b
    dy = torch.roll(y_b, -1, 0) - y_b
    with torch.no_grad():
        Gamma_pred = float(torch.sum(u_p * dx + v_p * dy).cpu())

    # Boundary violation check
    plot_slip_violation(
        u_p, v_p, nx_b, ny_b, s_upper, s_lower, le_idx, mu_x, mu_y, experiment_name
    )

    plot_farfield_violation(
        model, Gamma_t, mu_x, mu_y, experiment_name
    )

    # Logging to CSV
    csv_file = 'data/results.csv'
    file_exists = os.path.isfile(csv_file)

    with open(csv_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Experiment', 'mu_x', 'mu_y', 'Target Gamma', 'Pred Gamma', 'Global MSE', 'Max TE Error'])
        writer.writerow([experiment_name, mu_x, mu_y, round(Gamma_t, 4), round(Gamma_pred, 4), round(global_mse, 6),
                         round(max_te_error, 4)])

    print(f"\n--- Metrics for {experiment_name} (mu_y={mu_y}) logged to results.csv ---")
    print(f"  Target Gamma: {Gamma_t:.4f} | PINN Gamma: {Gamma_pred:.4f}")
    print(f"  Global MSE:   {global_mse:.6f}")
    print(f"  Max TE Error: {max_te_error:.4f}")


def plot_slip_violation(u_p, v_p, nx_b, ny_b, s_upper, s_lower, le_idx, mu_x, mu_y, experiment_name):
    """Plots the normal velocity (V dot n) leakage through the airfoil surface."""
    # Calculate Slip Velocity (Normal Component)
    v_normal = (u_p * nx_b + v_p * ny_b).cpu().numpy().flatten()

    # Split into upper and lower surfaces using the existing arc_length logic
    v_norm_upper = v_normal[:le_idx][::-1]
    v_norm_lower = np.append(v_normal[le_idx:], v_normal[0])

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_title(f'Slip Condition Violation (V dot n) | mu_y={mu_y}')

    ax.plot(s_upper, v_norm_upper, color='red', label='Upper Surface Leakage')
    ax.plot(s_lower, v_norm_lower, color='blue', linestyle='--', label='Lower Surface Leakage')
    ax.axhline(0, color='black', linewidth=1)

    ax.set_xlabel('Normalised Arc Length (0=LE, 1=TE)')
    ax.set_ylabel('Normal Velocity Error')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(f'figures/slip_error_{mu_x}_{mu_y}_{experiment_name}.png', dpi=150)
    plt.close(fig)

    return np.max(np.abs(v_normal)), np.mean(np.abs(v_normal))


def plot_farfield_violation(model, Gamma_t, mu_x, mu_y, experiment_name):
    """Plots the absolute error of the PINN at the R=6 far-field boundary."""
    x_ff, y_ff = generate_farfield(1000, radius=6.0)

    with torch.no_grad():
        u_ff_p, v_ff_p, p_ff_p = model(x_ff, y_ff)

    # Calculate Analytical Far-field Targets
    r2_ff = x_ff ** 2 + y_ff ** 2 + 1e-8
    u_ff_t = 1.0 - (Gamma_t / (2 * np.pi)) * y_ff / r2_ff
    v_ff_t = (Gamma_t / (2 * np.pi)) * x_ff / r2_ff
    p_ff_t = 0.5 - 0.5 * (u_ff_t ** 2 + v_ff_t ** 2)

    # Calculate errors
    err_u = (u_ff_p - u_ff_t).cpu().numpy().flatten()
    err_v = (v_ff_p - v_ff_t).cpu().numpy().flatten()
    err_p = (p_ff_p - p_ff_t).cpu().numpy().flatten()

    # Get angle theta for the x-axis mapping
    theta = np.arctan2(y_ff.cpu().numpy().flatten(), x_ff.cpu().numpy().flatten())
    sort_idx = np.argsort(theta)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_title(f'Far-Field Boundary Violations at R=6 | mu_y={mu_y}')

    ax.plot(theta[sort_idx], err_u[sort_idx], label='Delta u', alpha=0.8)
    ax.plot(theta[sort_idx], err_v[sort_idx], label='Delta v', alpha=0.8)
    ax.plot(theta[sort_idx], err_p[sort_idx], label='Delta p', alpha=0.8)
    ax.axhline(0, color='black', linewidth=1)

    ax.set_xlabel('Angle Theta (Radians)')
    ax.set_ylabel('Error')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(f'figures/farfield_error_{mu_x}_{mu_y}_{experiment_name}.png', dpi=150)
    plt.close(fig)

    return np.max(np.sqrt(err_u ** 2 + err_v ** 2))


if __name__ == "__main__":
    validate_model(mu_x=-0.1, mu_y=0.0, experiment_name="Baseline")
    validate_model(mu_x=-0.1, mu_y=0.05, experiment_name="Baseline")