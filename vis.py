import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import re
from naca_pinn import EulerPINN, generate_naca_boundary, is_exterior

# Set device (CPU, CUDA, or XPU)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")


def parse_xfoil_cp_file(filepath):
    """
    Robustly parses XFOIL Cp file.
    Handles both 2-column (x, Cp) and 3-column (x, y, Cp) formats.
    Skips headers and non-numeric lines.
    """
    if not os.path.exists(filepath):
        print(f"Warning: Reference file '{filepath}' not found.")
        return None, None, None

    x_ref = []
    cp_ref = []
    cl_val = None

    print(f"Reading XFOIL reference data from: {filepath}")
    with open(filepath, 'r') as f:
        for line in f:
            # Check for CL in the header
            if "CL =" in line or "cl =" in line:
                match = re.search(r'C[Ll]\s*=\s*([-+]?\d*\.\d+|\d+)', line, re.IGNORECASE)
                if match:
                    cl_val = float(match.group(1))

            # Skip comments or header rows
            if line.strip().startswith('#') or line.strip().startswith('i') or not line.strip():
                continue

            parts = line.split()
            # Try to parse row values
            if len(parts) >= 2:
                try:
                    val0 = float(parts[0])
                    # If 2 columns, second is Cp. If 3 columns, third is Cp.
                    val_cp = float(parts[-1])
                    x_ref.append(val0)
                    cp_ref.append(val_cp)
                except ValueError:
                    # Skip rows that don't contain numeric data
                    continue

    return np.array(x_ref), np.array(cp_ref), cl_val


def load_trained_model(m, p, t, alpha=0.0):
    """Loads the saved PyTorch model state."""
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    model_path = f"data/naca_pinn_{tag}.pth"

    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Have you trained it yet?")
        return None, tag

    # Read the expected reference Cp file to grab the matching Gamma
    cp_file = f"cp_naca{tag}_alpha{alpha:.1f}.txt"
    cl_val = 0.0
    if os.path.exists(cp_file):
        _, _, extracted_cl = parse_xfoil_cp_file(cp_file)
        if extracted_cl is not None:
            cl_val = extracted_cl

    gamma_target = 0.5 * cl_val
    print(f"Initializing model with reference Gamma = {gamma_target:.4f}")

    model = EulerPINN(gamma=gamma_target).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, tag


def plot_comparison_and_fields(m, p, t, alpha=0.0):
    """
    Loads PINN, reads XFOIL reference file, and generates 3 plots:
    1. Surface Cp Comparison (PINN vs XFOIL)
    2. 2D Velocity Field with Streamlines
    3. 2D Pressure Field
    """
    model, tag = load_trained_model(m, p, t, alpha)
    if model is None:
        return

    # --- 1. Load XFOIL Reference Data ---
    cp_file = f"cp_naca{tag}_alpha{alpha:.1f}.txt"
    x_xf, cp_xf, cl_xf = parse_xfoil_cp_file(cp_file)

    # --- 2. Extract PINN Surface Predictions ---
    xb_t, yb_t, _, _, boundary_xy = generate_naca_boundary(300, m, p, t)

    with torch.no_grad():
        u_b, v_b, p_b = model(xb_t, yb_t)
        u_b = u_b.cpu().numpy().flatten()
        v_b = v_b.cpu().numpy().flatten()
        p_b = p_b.cpu().numpy().flatten()

    # Calculate Surface Cp from PINN Velocity: Cp = 1 - (V/V_inf)^2
    v_mag_b2 = u_b ** 2 + v_b ** 2
    cp_pinn_velocity = 1.0 - v_mag_b2
    # PINN pressure-based Cp: Cp = 2 * p (Euler non-dimensional pressure)
    cp_pinn_pressure = 2.0 * p_b

    x_pinn = xb_t.cpu().numpy().flatten()

    # --- 3. Plot 1: Surface Cp Comparison ---
    plt.figure(figsize=(9, 5.5))

    # Plot XFOIL reference if loaded
    if x_xf is not None:
        plt.plot(x_xf, -cp_xf, '-', color='orange', linewidth=2.5, label='XFOIL (Reference)')

    # Plot PINN Bernoulli velocity prediction
    plt.plot(x_pinn, -cp_pinn_velocity, 'o', color='blue', markersize=3, label='PINN (Bernoulli: $1 - V^2$)')
    # Plot PINN directly output pressure prediction
    plt.plot(x_pinn, -cp_pinn_pressure, 's', color='cyan', markersize=1.5, alpha=0.7, label='PINN (Network $P$ output)')

    plt.gca().invert_yaxis()  # Standard aerospace representation: negative Cp is plotted up
    plt.xlabel('Chord position (x/c)', fontsize=11)
    plt.ylabel('Pressure Coefficient ($-C_p$)', fontsize=11)
    plt.title(f'Surface Pressure Distribution Comparison - NACA {tag}', fontsize=12, fontweight='semibold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='best', fontsize=10)
    plt.tight_layout()
    plt.show()

    # --- 4. Evaluate Field Data for 2D Maps ---
    print("Evaluating 2D field mesh...")
    nx, ny = 250, 250
    x_range = np.linspace(-0.5, 1.5, nx)
    y_range = np.linspace(-0.75, 0.75, ny)
    X, Y = np.meshgrid(x_range, y_range)

    # Find points located inside the airfoil boundary to mask them out
    exterior_mask = is_exterior(X.flatten(), Y.flatten(), boundary_xy).reshape(nx, ny)

    X_tensor = torch.tensor(X, dtype=torch.float32).view(-1, 1).to(device)
    Y_tensor = torch.tensor(Y, dtype=torch.float32).view(-1, 1).to(device)

    with torch.no_grad():
        u_f, v_f, p_f = model(X_tensor, Y_tensor)
        u_grid = u_f.cpu().numpy().reshape(nx, ny)
        v_grid = v_f.cpu().numpy().reshape(nx, ny)
        p_grid = p_f.cpu().numpy().reshape(nx, ny)
        vel_mag_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)

    # Apply boundary mask (setting solid airfoil interior to NaN)
    vel_mag_masked = np.copy(vel_mag_grid)
    vel_mag_masked[~exterior_mask] = np.nan

    p_masked = np.copy(p_grid)
    p_masked[~exterior_mask] = np.nan

    # --- 5. Plot 2: Velocity Field with Streamlines ---
    fig, ax = plt.subplots(figsize=(10, 5))
    contour_v = ax.contourf(X, Y, vel_mag_masked, levels=80, cmap='turbo')

    # Draw streamlines over the velocity contour field
    ax.streamplot(X, Y, u_grid, v_grid, color='black', linewidth=0.7, density=1.5, arrowsize=0.8)

    # Fill the physical airfoil shape
    ax.fill(boundary_xy[0], boundary_xy[1], color='lightgray', edgecolor='black', linewidth=1.5, zorder=10)

    ax.set_title(f'Continuous 2D Velocity Field & Streamlines - NACA {tag}', fontsize=12, fontweight='semibold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    fig.colorbar(contour_v, label='Velocity Magnitude |V| / V_inf')
    plt.tight_layout()
    plt.show()

    # --- 6. Plot 3: Pressure Field ---
    fig, ax = plt.subplots(figsize=(10, 5))
    contour_p = ax.contourf(X, Y, p_masked, levels=80, cmap='coolwarm')

    # Fill the airfoil shape
    ax.fill(boundary_xy[0], boundary_xy[1], color='lightgray', edgecolor='black', linewidth=1.5, zorder=10)

    ax.set_title(f'Continuous 2D Pressure Field - NACA {tag}', fontsize=12, fontweight='semibold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    fig.colorbar(contour_p, label='Static Pressure Perturbation (P)')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Update these values to match the NACA profiles you trained
    plot_comparison_and_fields(m=0.0, p=0.0, t=0.12, alpha=0.0)  # NACA 0012
    plot_comparison_and_fields(m=0.02, p=0.4, t=0.12, alpha=0.0)  # NACA 2412