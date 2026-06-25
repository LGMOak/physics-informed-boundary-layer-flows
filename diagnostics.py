import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt

# Import model and geometry helpers from your main script
from euler_deeponet import EulerDeepONet, generate_foil_boundary, is_exterior, get_cylinder_radius, \
    compute_pde_residuals

# Determine device
device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Diagnostics running on: {device}")


def analytical_velocity(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0, alpha=0.0):
    """
    Computes the exact analytical velocity field for a given Joukowsky airfoil geometry.
    Used as the ground truth to calculate absolute prediction errors.
    """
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

    # Smooth trailing edge singularities
    is_te = np.abs(zeta - c) < 0.04
    V_te = ((2 * np.exp(1j * alpha) * R ** 2 / (c - z0) ** 3
             + 1j * Gamma / (2 * np.pi * (c - z0) ** 2))
            / (2 / c))

    safe_dz = np.where(is_te, 1.0, dz_dzeta)
    V_z = np.where(is_te, V_te, V_zeta / safe_dz)

    return V_z.real, -V_z.imag


def run_local_diagnostics(model, mu_x=-0.10, mu_y=0.05, c=1.0):
    """
    Performs spatial modal SVD analysis on Trunk activations and pointwise
    PDE residual contour mapping for a single selected geometry configuration.
    """
    print(f"\n--- Running Local Diagnostics for mu_x={mu_x}, mu_y={mu_y} ---")

    # Prepare coordinate grid
    coords = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(coords, coords)

    ext = is_exterior(X.ravel(), Y.ravel(), mu_x=mu_x, mu_y=mu_y, c=c)
    X_ext, Y_ext = X.ravel()[ext], Y.ravel()[ext]

    xy_flat = torch.stack([
        torch.tensor(X_ext, dtype=torch.float32),
        torch.tensor(Y_ext, dtype=torch.float32)
    ], dim=1).to(device)

    # 1. Singular Value Decomposition (SVD / POD Analysis)
    print("Evaluating Trunk feature spectrum...")
    with torch.no_grad():
        trunk_features = model.trunk_net(xy_flat)
    T = trunk_features.cpu().numpy()

    _, S, _ = np.linalg.svd(T, full_matrices=False)
    S_normalized = S / np.sum(S)
    cumulative_energy = np.cumsum(S_normalized)

    # 2. Pointwise PDE Residual Mapping
    print("Calculating pointwise physical PDE residuals...")
    mu_tensor = torch.tensor([[mu_x, mu_y]], dtype=torch.float32).to(device)
    xy_tensor = xy_flat.unsqueeze(0).clone().requires_grad_(True)

    residuals_flat = compute_pde_residuals(model, mu_tensor, xy_tensor)
    residuals_np = residuals_flat.detach().cpu().numpy().squeeze()

    residual_grid = np.zeros_like(X.ravel())
    residual_grid[ext] = residuals_np
    residual_grid[~ext] = np.nan
    residual_grid = residual_grid.reshape(X.shape)

    # 3. Plotting Local Diagnostic Insights
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"DeepONet Local Diagnostics | mu_x={mu_x}, mu_y={mu_y}",
                 fontsize=14, fontweight='bold')

    # Plot 1: POD Modes decay
    ax1.semilogy(S_normalized[:50], 'bo-', linewidth=2, label='Relative Singular Values')
    ax1.plot(cumulative_energy[:50], 'r--', label='Cumulative Energy')
    ax1.axhline(y=0.99, color='green', linestyle=':', label='99% Energy Threshold')
    ax1.set_title("Trunk Feature Singular Value (POD) Spectrum", fontweight='bold')
    ax1.set_xlabel("Mode Index (Top 50)")
    ax1.set_ylabel("Relative Singular Value / Energy")
    ax1.grid(True, which="both", linestyle='--', alpha=0.5)
    ax1.legend()

    # Plot 2: Local PDE Error Map
    x_b, y_b, _, _ = generate_foil_boundary(300, mu_x=mu_x, mu_y=mu_y, c=c)
    airfoil_vertices = np.column_stack([x_b.cpu().numpy().flatten(), y_b.cpu().numpy().flatten()])

    cf = ax2.contourf(X, Y, np.log10(residual_grid + 1e-8), levels=50, cmap='inferno')
    cbar = fig.colorbar(cf, ax=ax2)
    cbar.set_label('$\log_{10}(\mathcal{L}_{PDE})$')

    ax2.fill(airfoil_vertices[:, 0], airfoil_vertices[:, 1], color='lightgray', edgecolor='black', lw=1.5, zorder=5)
    ax2.set_title("Spatial Distribution of Physical PDE Residuals", fontweight='bold')
    ax2.set_xlim(-3, 3)
    ax2.set_ylim(-2, 2)
    ax2.set_aspect('equal')

    os.makedirs('figures', exist_ok=True)
    out_path = 'figures/operator_diagnostic_insights.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved local diagnostic plots to: {out_path}")
    plt.close()

    modes_99 = np.unravel_index(np.argmax(cumulative_energy >= 0.99), cumulative_energy.shape)[0] + 1
    print(f"--> Trunk Net uses {modes_99} distinct modes to express 99% of its learned features.")
    if modes_99 < 15:
        print("    WARNING: High spectral bias. The trunk network's outputs may be too simple or collapsed.")


def run_parameter_space_sweep(model, n_grid=10, c=1.0):
    """
    Evaluates the trained DeepONet's velocity prediction error and PDE residuals across a uniform
    2D grid of geometry parameters (mu_x, mu_y) to build a Parameter-Space Generalization Heatmap.
    """
    print(f"\n--- Running Parameter-Space Error Sweep ({n_grid}x{n_grid} grid) ---")

    # Create evaluation parameter space bounds
    mu_x_vals = np.linspace(-0.20, -0.02, n_grid)
    mu_y_vals = np.linspace(0.0, 0.15, n_grid)
    MU_X, MU_Y = np.meshgrid(mu_x_vals, mu_y_vals)

    error_grid_mse = np.zeros_like(MU_X)
    pde_residual_grid = np.zeros_like(MU_X)

    # Standardized spatial grid to evaluate each geometry configuration (near-field)
    coords = np.linspace(-3, 3, 50)
    X_eval, Y_eval = np.meshgrid(coords, coords)

    for i in range(n_grid):
        for j in range(n_grid):
            mx = MU_X[i, j]
            my = MU_Y[i, j]

            # Mask out inner coordinates specific to this configuration
            ext_mask = is_exterior(X_eval.ravel(), Y_eval.ravel(), mu_x=mx, mu_y=my, c=c)
            X_ext, Y_ext = X_eval.ravel()[ext_mask], Y_eval.ravel()[ext_mask]

            if len(X_ext) == 0:
                continue

            # Get exact analytical velocities for ground truth comparison
            U_a, V_a = analytical_velocity(X_ext, Y_ext, mu_x=mx, mu_y=my, c=c)
            Mag_a = np.sqrt(U_a ** 2 + V_a ** 2)

            # Formulate tensors for DeepONet
            xy_tensor = torch.stack([
                torch.tensor(X_ext, dtype=torch.float32),
                torch.tensor(Y_ext, dtype=torch.float32)
            ], dim=1).unsqueeze(0).to(device)
            mu_tensor = torch.tensor([[mx, my]], dtype=torch.float32).to(device)

            # Evaluate predictions
            with torch.no_grad():
                preds = model(mu_tensor, xy_tensor)
            u_p = preds[0, :, 0].cpu().numpy()
            v_p = preds[0, :, 1].cpu().numpy()
            Mag_p = np.sqrt(u_p ** 2 + v_p ** 2)

            # Record Global Velocity MSE
            mse = np.mean((Mag_p - Mag_a) ** 2)
            error_grid_mse[i, j] = mse

            # Record Pointwise PDE Residual
            xy_tensor_res = xy_tensor.clone().requires_grad_(True)
            res = compute_pde_residuals(model, mu_tensor, xy_tensor_res)
            pde_residual_grid[i, j] = float(torch.mean(res).item())

    # Plot Parameter-Space Generalization Insights
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("DeepONet Generalization Heatmaps over Parameter Space ($\mu$-Space)",
                 fontsize=14, fontweight='bold')

    # Left subplot: Prediction Error (Log10 Velocity MSE)
    cf1 = ax1.contourf(MU_X, MU_Y, np.log10(error_grid_mse + 1e-8), levels=35, cmap='plasma')
    cbar1 = fig.colorbar(cf1, ax=ax1)
    cbar1.set_label('$\log_{10}(\\text{Velocity Magnitude MSE})$')
    ax1.set_title("Inference Prediction Error", fontweight='bold')
    ax1.set_xlabel("Thickness Parameter ($\mu_x$)")
    ax1.set_ylabel("Camber Parameter ($\mu_y$)")
    ax1.grid(True, linestyle=':', alpha=0.5)

    # Right subplot: Physical Consistency (Log10 Mean PDE Residual)
    cf2 = ax2.contourf(MU_X, MU_Y, np.log10(pde_residual_grid + 1e-8), levels=35, cmap='inferno')
    cbar2 = fig.colorbar(cf2, ax=ax2)
    cbar2.set_label('$\log_{10}(\\text{Mean PDE Residual})$')
    ax2.set_title("Physical Constraint Consistency", fontweight='bold')
    ax2.set_xlabel("Thickness Parameter ($\mu_x$)")
    ax2.set_ylabel("Camber Parameter ($\mu_y$)")
    ax2.grid(True, linestyle=':', alpha=0.5)

    out_path = 'figures/parameter_space_error_map.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved Parameter-Space Generalization plots to: {out_path}")
    plt.close()

    # Quantitative analysis output
    max_err_idx = np.unravel_index(np.argmax(error_grid_mse), error_grid_mse.shape)
    min_err_idx = np.unravel_index(np.argmin(error_grid_mse), error_grid_mse.shape)

    print("\n--- Parameter-Space Evaluation ---")
    print(
        f"Best Generalization Zone (Min Error):  mu_x={MU_X[min_err_idx]:.3f}, mu_y={MU_Y[min_err_idx]:.3f} | MSE={error_grid_mse[min_err_idx]:.6f}")
    print(
        f"Most Stiff Geometry Zone (Max Error):  mu_x={MU_X[max_err_idx]:.3f}, mu_y={MU_Y[max_err_idx]:.3f} | MSE={error_grid_mse[max_err_idx]:.6f}")


def run_diagnostics():
    model_path = 'data/euler_deeponet.pth'
    if not os.path.exists(model_path):
        print(f"Could not find trained model at {model_path}. Please train the model first.")
        return

    # Load Model
    model = EulerDeepONet(hidden_dim=256, p=96).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Part 1: Local Diagnostics
    run_local_diagnostics(model, mu_x=-0.10, mu_y=0.05)

    # Part 2: Global Parameter Space Sweep
    run_parameter_space_sweep(model, n_grid=12)


if __name__ == "__main__":
    run_diagnostics()