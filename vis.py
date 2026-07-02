import torch
import numpy as np
import matplotlib.pyplot as plt
import naca_pinn
from naca_pinn import ViscousPINN, generate_naca_boundary

device = naca_pinn.device


def load_xfoil_cp(filename):
    """Parses XFOIL CP file ignoring text headers safely."""
    x_val, cp_val = [], []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    x_val.append(float(parts[0]))
                    cp_val.append(float(parts[-1]))
                except ValueError:
                    continue
    return np.array(x_val), np.array(cp_val)


def load_xfoil_dump(filename):
    """Parses XFOIL boundary layer dump file safely."""
    x_val, cf_val = [], []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 7:
                try:
                    # Column 1 is x, Column 6 is Cf
                    x_val.append(float(parts[1]))
                    cf_val.append(float(parts[6]))
                except ValueError:
                    continue
    return np.array(x_val), np.array(cf_val)


def plot_viscous_validation(model_path, cp_path, dump_path, Re=1000.0):
    # 1. Load trained PINN onto correct device
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Get high-res boundary points with Normals for Cf computation
    x_bnd, y_bnd, nx, ny, _ = generate_naca_boundary(num_points=600, m=0.0, p=0.0, t=0.12)
    x_bnd.requires_grad_(True)
    y_bnd.requires_grad_(True)

    # Forward pass
    u, v, p = model(x_bnd, y_bnd)

    # Extract Cp from PINN
    cp_pinn = 2.0 * p.detach().cpu().numpy().flatten()

    # Compute velocity gradients at the wall for Cf
    u_x = torch.autograd.grad(u, x_bnd, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y_bnd, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, x_bnd, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y_bnd, torch.ones_like(v), create_graph=True)[0]

    # Tangent unit vectors (tx, ty) derived from outward normals
    tx, ty = ny, -nx

    # Compute normal derivatives of tangential velocity components
    du_dn = u_x * nx + u_y * ny
    dv_dn = v_x * nx + v_y * ny
    dut_dn = du_dn * tx + dv_dn * ty

    # Cf = 2 * (1 / Re) * d(u_t)/dn
    cf_pinn = 2.0 * (1.0 / Re) * dut_dn.detach().cpu().numpy().flatten()

    x_pinn = x_bnd.detach().cpu().numpy().flatten()
    y_pinn = y_bnd.detach().cpu().numpy().flatten()

    # Filter for upper surface plotting
    upper_mask = y_pinn >= 0
    sort_idx = np.argsort(x_pinn[upper_mask])

    x_plot_pinn = x_pinn[upper_mask][sort_idx]
    cp_plot_pinn = cp_pinn[upper_mask][sort_idx]
    cf_plot_pinn = cf_pinn[upper_mask][sort_idx]

    # 3. Load ground truth XFOIL data
    x_xfoil_cp, cp_xfoil = load_xfoil_cp(cp_path)
    x_xfoil_dump, cf_xfoil = load_xfoil_dump(dump_path)

    # 4. Generate Two-Panel Layout Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # Top Subplot: Pressure Coefficient (Cp) Validation
    ax1.plot(x_xfoil_cp, cp_xfoil, 'ko', markersize=4, label='XFOIL Ground Truth')
    ax1.plot(x_plot_pinn, cp_plot_pinn, 'r-', linewidth=2, label='Viscous PINN Prediction')
    ax1.invert_yaxis()  # Standard aerodynamic convention
    ax1.set_ylabel('Pressure Coefficient ($C_p$)', fontsize=12)
    ax1.set_title(f'NACA 0012 Aerodynamic Validation at Re = {int(Re)}', fontsize=14)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Bottom Subplot: Skin Friction Coefficient (Cf) Validation
    # Filter XFOIL dump for upper surface (usually the first half of the file rows)
    half_len = len(x_xfoil_dump) // 2
    ax2.plot(x_xfoil_dump[:half_len], cf_xfoil[:half_len], 'ko', markersize=4, label='XFOIL Ground Truth')
    ax2.plot(x_plot_pinn, cf_plot_pinn, 'b-', linewidth=2, label='Viscous PINN Prediction')
    ax2.set_xlabel('Chord Position ($x/c$)', fontsize=12)
    ax2.set_ylabel('Skin Friction Coefficient ($C_f$)', fontsize=12)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_viscous_validation(
        model_path='data/viscous_pinn_0012_Re1000.pth',
        cp_path='xfoil_cp_0012.txt',
        dump_path='xfoil_dump_0012.txt',
        Re=1000.0
    )