import torch
import numpy as np
import os
import csv
import matplotlib.pyplot as plt

# Import necessary helpers from deeponet script
from euler_deeponet import EulerDeepONet, generate_foil_boundary, is_exterior, get_cylinder_radius

# Determine device
device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")


def analytical_velocity(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0, alpha=0.0):
    Z = X + 1j * Y
    z0 = mu_x + 1j * mu_y
    R = get_cylinder_radius(mu_x, mu_y, c)
    Gamma = 4 * np.pi * R * np.sin(alpha + np.angle(1.0 - z0))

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

    is_te = np.abs(zeta - c) < 0.04
    V_te = ((2 * np.exp(1j * alpha) * R ** 2 / (c - z0) ** 3
             + 1j * Gamma / (2 * np.pi * (c - z0) ** 2))
            / (2 / c))

    safe_dz = np.where(is_te, 1.0, dz_dzeta)
    V_z = np.where(is_te, V_te, V_zeta / safe_dz)

    return V_z.real, -V_z.imag


def validate_deeponet_operator():
    """
    Performs a grid validation across multiple unseen parameter pairs inside the operator's
    trained parameter space, calculating error distributions and surface pressure metrics.
    """
    model_path = 'data/euler_deeponet.pth'
    if not os.path.exists(model_path):
        print(f"Could not find trained model at {model_path}.")
        return

    # Load DeepONet
    model = EulerDeepONet(hidden_dim=128, p=96).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Define various test profiles to assess generalization capabilities
    test_cases = [
        {"mu_x": -0.10, "mu_y": 0.00, "label": "Symmetric, Medium", "ucolor": "red", "lcolor": "blue"},
        {"mu_x": -0.10, "mu_y": 0.09, "label": "Cambered, Medium", "ucolor": "blue", "lcolor": "forestgreen"},
        {"mu_x": -0.06, "mu_y": 0.12, "label": "Thin, High Camber", "ucolor": "forestgreen", "lcolor": "darkorange"},
        {"mu_x": -0.17, "mu_y": 0.04, "label": "Thick, Low Camber", "ucolor": "darkorange", "lcolor": "red"}
    ]

    c = 1.0
    num_bnd = 1000

    # Prepare beautiful plot showing predicted surface Cp vs analytical across all test cases
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Surface Pressure Coefficient ($C_p$) Generalization Performance", fontsize=16, fontweight='bold')

    results_to_log = []

    for idx, case in enumerate(test_cases):
        mu_x, mu_y = case["mu_x"], case["mu_y"]
        ax = axes.flatten()[idx]

        # Calculate exact circulation
        R = get_cylinder_radius(mu_x, mu_y, c)
        z0 = mu_x + 1j * mu_y
        Gamma_t = 4 * np.pi * R * np.sin(np.angle(1.0 - z0))

        # 1. Surface boundary analysis
        x_b, y_b, _, _ = generate_foil_boundary(num_bnd, mu_x=mu_x, mu_y=mu_y, c=c)

        # Prepare inputs for DeepONet
        mu_tensor = torch.tensor([[mu_x, mu_y]], dtype=torch.float32).to(device)
        xy_bnd_tensor = torch.stack([x_b.squeeze(), y_b.squeeze()], dim=1).unsqueeze(0).to(
            device)  # Shape: (1, 1000, 2)

        with torch.no_grad():
            preds_bnd = model(mu_tensor, xy_bnd_tensor)

        u_p = preds_bnd[0, :, 0].cpu().numpy()
        v_p = preds_bnd[0, :, 1].cpu().numpy()
        p_p = preds_bnd[0, :, 2].cpu().numpy()

        x_b_np = x_b.cpu().numpy().flatten()
        y_b_np = y_b.cpu().numpy().flatten()

        # Calculate surface quantities
        U_a, V_a = analytical_velocity(x_b_np, y_b_np, mu_x, mu_y, c)
        Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)
        Mag_p = np.sqrt(u_p ** 2 + v_p ** 2)

        # Pressure coefficient Cp = 1 - (V/V_inf)^2
        Cp_a = 1.0 - Mag_a ** 2
        Cp_p = 1.0 - Mag_p ** 2

        # Normalised arc-length calculation
        le_idx = num_bnd // 2

        def arc_length_normalised(xv, yv):
            dx = np.diff(xv)
            dy = np.diff(yv)
            ds = np.sqrt(dx ** 2 + dy ** 2)
            s = np.concatenate([[0.0], np.cumsum(ds)])
            return s / s[-1] if s[-1] > 0 else s

        # Split into upper and lower surfaces
        x_up, y_up = x_b_np[:le_idx][::-1], y_b_np[:le_idx][::-1]
        cp_a_upper, cp_p_upper = Cp_a[:le_idx][::-1], Cp_p[:le_idx][::-1]
        s_upper = arc_length_normalised(x_up, y_up)

        x_lo = np.append(x_b_np[le_idx:], x_b_np[0])
        y_lo = np.append(y_b_np[le_idx:], y_b_np[0])
        cp_a_lower, cp_p_lower = np.append(Cp_a[le_idx:], Cp_a[0]), np.append(Cp_p[le_idx:], Cp_p[0])
        s_lower = arc_length_normalised(x_lo, y_lo)

        # Draw subplot
        ax.plot(s_upper, cp_a_upper, 'k-', linewidth=2, label='Analytical (Upper)')
        ax.plot(s_lower, cp_a_lower, 'k--', linewidth=2, label='Analytical (Lower)')
        ax.scatter(s_upper, cp_p_upper, color=case["ucolor"], s=10, alpha=0.7, label='DeepONet (Upper)')
        ax.scatter(s_lower, cp_p_lower, color=case['lcolor'], marker='x', s=8, alpha=0.5, label='DeepONet (Lower)')

        # Annotations
        ax.axvline(x=0.0, color='gray', linestyle=':', linewidth=1.0)
        ax.axvline(x=1.0, color='gray', linestyle=':', linewidth=1.0)
        ax.text(0.0, ax.get_ylim()[1] * 0.95, 'LE', ha='center', va='top', fontsize=9, color='gray')
        ax.text(1.0, ax.get_ylim()[1] * 0.95, 'TE', ha='center', va='top', fontsize=9, color='gray')

        ax.invert_yaxis()  # Standard aerodynamic convention
        ax.set_title(f'{case["label"]} | $\mu_x$={mu_x}, $\mu_y$={mu_y}', fontweight='bold')
        ax.set_xlabel('Normalised Arc Length')
        ax.set_ylabel('$C_p$')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize=9, loc='lower left')

        # 2. Compute Global Mesh Error (Testing general fluid domain performance)
        coords = np.linspace(-4, 4, 150)
        X, Y = np.meshgrid(coords, coords)
        ext = is_exterior(X.ravel(), Y.ravel(), mu_x=mu_x, mu_y=mu_y, c=c)
        X_ext, Y_ext = X.ravel()[ext], Y.ravel()[ext]

        U_a_ext, V_a_ext = analytical_velocity(X_ext, Y_ext, mu_x, mu_y, c)
        Mag_a_ext = np.sqrt(U_a_ext ** 2 + V_a_ext ** 2)

        # Query DeepONet on domain points
        xy_domain_tensor = torch.stack([
            torch.tensor(X_ext, dtype=torch.float32),
            torch.tensor(Y_ext, dtype=torch.float32)
        ], dim=1).unsqueeze(0).to(device)

        with torch.no_grad():
            preds_domain = model(mu_tensor, xy_domain_tensor)

        u_p_ext = preds_domain[0, :, 0].cpu().numpy()
        v_p_ext = preds_domain[0, :, 1].cpu().numpy()
        Mag_p_ext = np.sqrt(u_p_ext ** 2 + v_p_ext ** 2)

        global_mse = float(np.mean((Mag_p_ext - Mag_a_ext) ** 2))

        # 3. Calculate Trailing Edge Spectral Bias error
        te_index = np.argmax(x_b_np)
        te_error = float(np.abs(Mag_p[te_index] - Mag_a[te_index]))

        # 4. Integrate predicted circulation around the boundary using line-integral
        # dx, dy along the airfoil coordinates
        dx_t = torch.tensor(np.diff(np.append(x_b_np, x_b_np[0])), dtype=torch.float32).to(device)
        dy_t = torch.tensor(np.diff(np.append(y_b_np, y_b_np[0])), dtype=torch.float32).to(device)

        # average surface velocities
        u_p_avg = torch.tensor(0.5 * (u_p + np.roll(u_p, -1)), dtype=torch.float32).to(device)
        v_p_avg = torch.tensor(0.5 * (v_p + np.roll(v_p, -1)), dtype=torch.float32).to(device)

        Gamma_pred = float(torch.sum(u_p_avg * dx_t + v_p_avg * dy_t).cpu())

        results_to_log.append([
            case["label"], mu_x, mu_y, round(Gamma_t, 4), round(Gamma_pred, 4), round(global_mse, 6), round(te_error, 4)
        ])

    os.makedirs('figures', exist_ok=True)
    fig.tight_layout()
    fig.savefig('figures/deeponet_cp_generalization.png', dpi=150)
    print("Saved systematic Cp generalisation plots: figures/deeponet_cp_generalization.png")
    plt.close(fig)

    # Log to CSV
    csv_file = 'data/results_deeponet.csv'
    os.makedirs('data', exist_ok=True)

    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['GeomLabel', 'mu_x', 'mu_y', 'Target Gamma', 'Operator Gamma', 'Global MSE', 'Max TE Error'])
        writer.writerows(results_to_log)

    print(f"\n--- Generalization Metrics logged to {csv_file} ---")
    for row in results_to_log:
        print(
            f"Profile: {row[0]:20s} | MSE: {row[5]:.6f} | TE Error: {row[6]:.4f} | Target Gamma: {row[3]:.4f} / Pred: {row[4]:.4f}")


if __name__ == "__main__":
    validate_deeponet_operator()