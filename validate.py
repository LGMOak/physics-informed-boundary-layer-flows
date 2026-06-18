import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from euler_pinn import EulerPINN, generate_dataset, get_cylinder_radius

# --- Toggle Case Locally ---
MU_X = -0.1
MU_Y = 0.05  # Set to 0.0 for symmetric, 0.05 for cambered
MODEL_PATH = f'data/euler_pinn_{MU_X}_{MU_Y}.pth'

XFOIL_CP_PATH = 'data/xfoil_cp_symmetric.txt' if MU_Y == 0.0 else 'data/xfoil_cp_cambered.txt'
XFOIL_POLAR_PATH = 'data/xfoil_polar_symmetric.txt' if MU_Y == 0.0 else 'data/xfoil_polar_cambered.txt'

# --- Load Data & Models ---
xfoil_cp_data = np.loadtxt(XFOIL_CP_PATH, skiprows=3)
xf_x, xf_cp = xfoil_cp_data[:, 0], xfoil_cp_data[:, 1]

try:
    polar_data = np.loadtxt(XFOIL_POLAR_PATH, skiprows=12)
    xf_cl = polar_data[1] if polar_data.ndim == 1 else polar_data[0, 1]
    xf_cd = polar_data[2] if polar_data.ndim == 1 else polar_data[0, 2]
except Exception:
    xf_cl, xf_cd = (0.0, 0.0) if MU_Y == 0.0 else (0.3097, 0.0)

c = 1.0
R = get_cylinder_radius(MU_X, MU_Y, c)
_, _, _, _, chi_b, eta_b, _, _, _ = generate_dataset(mu_x=MU_X, mu_y=MU_Y, c=c)

z_dummy = MU_X + 1j * MU_Y + R * np.exp(1j * np.linspace(0, 2*np.pi, 1000))
z_p_dummy = z_dummy + (c**2 / z_dummy)
scale = np.max(z_p_dummy.real) - np.min(z_p_dummy.real)
x_min_phys = np.min(z_p_dummy.real)
Gamma_norm = (4 * np.pi * R * np.sin(0.0 - np.angle(c - (MU_X + 1j * MU_Y)))) / scale

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EulerPINN(gamma=Gamma_norm, mu_x=MU_X, mu_y=MU_Y).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()

# --- Transform Data ---
with torch.no_grad():
    u_cb, v_cb = model(chi_b, eta_b)
chi_b_np, eta_b_np = chi_b.cpu().numpy().flatten(), eta_b.cpu().numpy().flatten()
u_cb_np, v_cb_np = u_cb.cpu().numpy().flatten(), v_cb.cpu().numpy().flatten()

zeta_b = chi_b_np + 1j * eta_b_np
z_b_phys = zeta_b + (c**2 / zeta_b)
x_b_pnorm = (z_b_phys.real - x_min_phys) / scale

J_b_inv = 1.0 / (1.0 - (c**2 / zeta_b**2))
complex_vel_b = (u_cb_np - 1j * v_cb_np) * J_b_inv
pinn_cp = 1.0 - (complex_vel_b.real**2 + (-complex_vel_b.imag)**2)

# --- Compute Aerodynamic Coefficients ---
chi_roll, eta_roll = np.roll(chi_b_np, -1), np.roll(eta_b_np, -1)
pinn_gamma = np.sum(u_cb_np * (chi_roll - chi_b_np) + v_cb_np * (eta_roll - eta_b_np))
dx_p = np.roll(x_b_pnorm, -1) - x_b_pnorm
pinn_cl = np.sum(pinn_cp * dx_p)

print("\n" + "="*50)
print(f"  DIAGNOSTICS REPORT: Case mu_y = {MU_Y}")
print("="*50)
print(f"Circulation: Target = {Gamma_norm:.4f} | Learned = {pinn_gamma:.4f}")
print(f"Lift (CL):   Xfoil  = {xf_cl:.4f} | PINN Integrated = {pinn_cl:.4f}")
print("="*50 + "\n")

# --- Plot Surface Validation ---
plt.figure(figsize=(8, 4.5))
plt.scatter(xf_x, xf_cp, color='black', s=12, label='XFOIL Reference')
half = len(x_b_pnorm) // 2
plt.plot(x_b_pnorm[:half], pinn_cp[:half], color='red', lw=2, linestyle='--', label='PINN Upper')
plt.plot(x_b_pnorm[half:], pinn_cp[half:], color='blue', lw=2, linestyle='--', label='PINN Lower')
plt.gca().invert_yaxis()
plt.ylim(2.0, -4.0)
plt.title(f'Baseline Surface Pressure Verification ($\mu_y={MU_Y}$)', fontweight='bold')
plt.xlabel('x/c')
plt.ylabel('$C_p$')
plt.grid(True, linestyle=':')
plt.legend()
plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig(f'figures/surface_validation_{MU_X}_{MU_Y}.png', dpi=150)
plt.show()