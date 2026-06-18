import torch
import torch.nn as nn
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x) ** 2 + mu_y ** 2)

def generate_dataset(num_bnd=1000, num_coll=12000, num_ff=1000, ff_radius=5.0, mu_x=-0.1, mu_y=0.0, c=1.0):
    """
    Generates all training points strictly in the computational zeta-plane
    """
    R = get_cylinder_radius(mu_x=mu_x, mu_y=mu_y, c=c)

    # Cylinder Boundary (Surface of the circle)
    theta = np.linspace(0, 2 * np.pi, num_bnd, endpoint=False)
    chi_b = mu_x + R * np.cos(theta)
    eta_b = mu_y + R * np.sin(theta)

    # Unit normal vectors pointing outward
    n_chi_b = np.cos(theta)
    n_eta_b = np.sin(theta)

    # non-uniform collocation points
    target_glob = num_coll // 3
    target_near = num_coll - target_glob

    # Global far field box in computational space
    chi_glob = np.random.uniform(-6.0, 6.0, target_glob * 2)
    eta_glob = np.random.uniform(-6.0, 6.0, target_glob * 2)

    # Dense sampling right near the cylinder surface
    r_near = np.random.uniform(R, R + 0.5, target_near * 2)
    theta_near = np.random.uniform(0, 2 * np.pi, target_near * 2)
    chi_near = mu_x + r_near * np.cos(theta_near)
    eta_near = mu_y + r_near * np.sin(theta_near)

    chi_guess = np.concatenate([chi_glob, chi_near])
    eta_guess = np.concatenate([eta_glob, eta_near])

    # Filter out points that fall inside the cylinder
    r_check = np.sqrt((chi_guess - mu_x) ** 2 + (eta_guess - mu_y) ** 2)
    valid_mask = (r_check > R) & (r_check < ff_radius + 1.0)

    chi_c = chi_guess[valid_mask][:num_coll]
    eta_c = eta_guess[valid_mask][:num_coll]

    # Concentric Far-Field Region
    rings = [(1.5 * ff_radius, 300), (2.0 * ff_radius, 500), (3.0 * ff_radius, num_ff)]
    ff_points = []
    for r, n in rings:
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ff_points.append((mu_x + r * np.cos(t), mu_y + r * np.sin(t)))

    chi_ff = np.concatenate([p[0] for p in ff_points])
    eta_ff = np.concatenate([p[1] for p in ff_points])

    to_tensor = lambda array: torch.tensor(array, dtype=torch.float32).view(-1, 1).to(device)

    return (
        to_tensor(chi_c), to_tensor(eta_c),
        to_tensor(chi_ff), to_tensor(eta_ff),
        to_tensor(chi_b), to_tensor(eta_b), to_tensor(n_chi_b), to_tensor(n_eta_b),
        R
    )

class EulerPINN(nn.Module):
    def __init__(self, gamma=0.0, mu_x=-0.1, mu_y=0.0):
        super().__init__()
        self.register_buffer('gamma', torch.tensor(gamma, dtype=torch.float32))
        self.mu_x = mu_x
        self.mu_y = mu_y

        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 2)
        )

    def forward(self, chi, eta):
        # Coordinates relative to the cylinder center (z0 = mu_x + i*mu_y)
        dx = chi - self.mu_x
        dy = eta - self.mu_y
        r2 = dx ** 2 + dy ** 2 + 1e-8

        # Complex Potential Vortex field on the computational circle
        u_vortex = -(self.gamma / (2 * np.pi)) * dy / r2
        v_vortex = (self.gamma / (2 * np.pi)) * dx / r2

        # learns the perturbation field
        raw = self.net(torch.cat([chi, eta], dim=1))
        u_comp = 1.0 + u_vortex + raw[:, 0:1]
        v_comp = 0.0 + v_vortex + raw[:, 1:2]
        return u_comp, v_comp

def compute_pde_residuals(model, chi, eta):
    chi.requires_grad_(True)
    eta.requires_grad_(True)

    u_c, v_c = model(chi, eta)

    u_chi = torch.autograd.grad(u_c, chi, torch.ones_like(u_c), create_graph=True)[0]
    u_eta = torch.autograd.grad(u_c, eta, torch.ones_like(u_c), create_graph=True)[0]
    v_chi = torch.autograd.grad(v_c, chi, torch.ones_like(v_c), create_graph=True)[0]
    v_eta = torch.autograd.grad(v_c, eta, torch.ones_like(v_c), create_graph=True)[0]

    # Continuity & Irrotationality in computational coordinates
    continuity = u_chi + v_eta
    irrotational = v_chi - u_eta

    return continuity ** 2 + irrotational ** 2

def compute_loss(model, chi_c, eta_c, chi_ff, eta_ff, chi_b, eta_b, n_chi_b, n_eta_b, Gamma_t, lam=1.0):
    loss_pde = torch.mean(compute_pde_residuals(model, chi_c, eta_c))

    # No-Penetration Condition on the perfect circle manifold
    u_b, v_b = model(chi_b, eta_b)
    loss_slip = torch.mean((u_b * n_chi_b + v_b * n_eta_b) ** 2)

    # Far-Field Boundary Evaluation
    u_f, v_f = model(chi_ff, eta_ff)
    dx_ff = chi_ff - model.mu_x
    dy_ff = eta_ff - model.mu_y
    r2_ff = dx_ff ** 2 + dy_ff ** 2 + 1e-8

    u_ff_t = 1.0 - (Gamma_t / (2 * torch.pi)) * dy_ff / r2_ff
    v_ff_t = (Gamma_t / (2 * torch.pi)) * dx_ff / r2_ff
    loss_ff = torch.mean((u_f - u_ff_t) ** 2 + (v_f - v_ff_t) ** 2)

    # Global Circulation Line Integral around the cylinder manifold
    chi_roll = torch.roll(chi_b, -1, 0)
    eta_roll = torch.roll(eta_b, -1, 0)
    Gamma_c = torch.sum(u_b * (chi_roll - chi_b) + v_b * (eta_roll - eta_b))
    loss_circ = (Gamma_c - Gamma_t)**2

    # Standard fixed weighting baseline (to let gradient conflicts display explicitly)
    loss_bc = 1.0 * loss_slip + 1.0 * loss_ff + 1.0 * loss_circ

    return loss_pde + lam * loss_bc, loss_pde, loss_bc


def train(mu_x=-0.1, mu_y=0.0):
    c = 1.0
    R = get_cylinder_radius(mu_x, mu_y, c)
    alpha = 0.0

    # Theoretical target circulation calculation
    Gamma_phys = 4 * np.pi * R * np.sin(alpha - np.angle(c - (mu_x + 1j * mu_y)))

    chi_c, eta_c, chi_ff, eta_ff, chi_b, eta_b, n_chi_b, n_eta_b, R_comp = \
        generate_dataset(num_bnd=1000, num_coll=12000, num_ff=1000, mu_x=mu_x, mu_y=mu_y, c=c)

    # Scale calculation for circulation normalization matching physical limits
    z_bnd_dummy = mu_x + 1j * mu_y + R * np.exp(1j * np.linspace(0, 2 * np.pi, 200))
    z_phys_dummy = z_bnd_dummy + (c ** 2 / z_bnd_dummy)
    scale = np.max(z_phys_dummy.real) - np.min(z_phys_dummy.real)
    Gamma_norm = Gamma_phys / scale
    Gamma_t = torch.tensor(Gamma_norm, dtype=torch.float32).to(device)

    print(f"\n--- Training in Computational Domain: mu_x={mu_x} mu_y={mu_y} ---")
    print(f"  Cylinder Radius R: {R_comp:.4f} | Target Computational Γ*: {Gamma_norm:.4f}")

    model = EulerPINN(gamma=Gamma_norm, mu_x=mu_x, mu_y=mu_y).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    os.makedirs('data', exist_ok=True)

    epochs = 2000
    lam = 1.0

    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss, loss_pde, loss_bc = compute_loss(
            model, chi_c, eta_c, chi_ff, eta_ff, chi_b, eta_b, n_chi_b, n_eta_b, Gamma_t, lam)
        loss.backward()
        optimiser.step()

        if epoch % 500 == 0:
            # Monitor surface parameters natively
            u_b, v_b = model(chi_b, eta_b)
            slip_err = (u_b * n_chi_b + v_b * n_eta_b).abs().mean().item()
            chi_roll = torch.roll(chi_b, -1, 0)
            eta_roll = torch.roll(eta_b, -1, 0)
            Gamma_c = torch.sum(u_b * (chi_roll - chi_b) + v_b * (eta_roll - eta_b)).item()

            print(f"  Epoch {epoch:5d} | Loss: {loss.item():.6f} | pde: {loss_pde.item():.6f} | "
                  f"slip: {slip_err:.5f} | Γ_c: {Gamma_c:.4f} vs Γ_t: {Gamma_norm:.4f}")

    path = f'data/euler_pinn_{mu_x}_{mu_y}.pth'
    torch.save(model.state_dict(), path)
    print(f"  Saved computational weights successfully to {path}")

if __name__ == "__main__":
    train(mu_x=-0.1, mu_y=0.0)   # Symmetric case
    train(mu_x=-0.1, mu_y=0.05)  # Cambered case