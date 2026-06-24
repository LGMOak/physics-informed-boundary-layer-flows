import torch
import torch.nn as nn
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")


def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x) ** 2 + mu_y ** 2)


def generate_foil_boundary(num_points=1000, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Generates the physical airfoil boundary and exact normal vectors."""
    R = get_cylinder_radius(mu_x, mu_y, c)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    z0 = mu_x + 1j * mu_y
    zeta = z0 + R * np.exp(1j * theta)

    # Physical coordinates
    z = zeta + (c ** 2 / zeta)
    x, y = z.real, z.imag

    # analytic normal vectors
    dz_dzeta = 1.0 - (c ** 2 / zeta ** 2)
    dzeta_dtheta = 1j * R * np.exp(1j * theta)
    dz_dtheta = dz_dzeta * dzeta_dtheta

    # Tangent vector is dz/dtheta. Normal is rotated 90 degrees (-i)
    normal_complex = -1j * dz_dtheta
    nx = normal_complex.real
    ny = normal_complex.imag

    # Normalise
    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-8
    nx, ny = nx / mag, ny / mag

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x), to_tensor(y), to_tensor(nx), to_tensor(ny)


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0):
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)
    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y
    return np.abs(zeta - zeta_0) > (R + 1e-5)


def generate_collocation_points(n_points=12000, ff_radius=6.0, mu_x=-0.1, mu_y=0.0, c=1.0):
    """radial uniform exterior sampling on disk minus foil inerior"""
    n_draw = int(n_points * 1.25) # oversample slightly
    r = ff_radius * np.sqrt(np.random.uniform(0.0, 1.0, n_draw))
    theta = np.random.uniform(0, 2*np.pi, n_draw)
    x_rand = r * np.cos(theta)
    y_rand = r * np.sin(theta)

    mask = is_exterior(x_rand, y_rand, mu_x, mu_y, c)
    x_ext = x_rand[mask][:n_points]
    y_ext = y_rand[mask][:n_points]

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_ext), to_tensor(y_ext)


def generate_farfield(n_points=1000, radius=6):
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x), to_tensor(y)


class EulerPINN(nn.Module):
    def __init__(self, gamma=0.0, input_dim=2, hidden_dim=64, output_dim=3, num_layers=5):
        super().__init__()
        self.register_buffer('gamma', torch.tensor(gamma, dtype=torch.float32))

        self.phi = nn.Tanh()

        self.m_gate = nn.Linear(input_dim, hidden_dim)
        self.n_gate = nn.Linear(input_dim, hidden_dim)
        self.h_init = nn.Linear(input_dim, hidden_dim)

        self.z_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.last_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, y):
        inputs = torch.cat([x, y], dim=1)

        # Generate spatial attention masks
        m = self.phi(self.m_gate(inputs))
        n = self.phi(self.n_gate(inputs))
        h = self.phi(self.h_init(inputs))

        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1.0 - z) * m + z * n

        raw = self.last_layer(h)

        # Map to physical variables
        u_out = 1.0 + raw[:, 0:1]
        v_out = 0.0 + raw[:, 1:2]
        p_out = 0.0 + raw[:, 2:3]
        return u_out, v_out, p_out


def compute_pde_residuals(model, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)
    u, v, p = model(x, y)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x), grad(u, y)
    v_x, v_y = grad(v, x), grad(v, y)
    p_x, p_y = grad(p, x), grad(p, y)

    continuity = u_x + v_y
    irrotational = v_x - u_y
    mom_x = u * u_x + v * u_y + p_x
    mom_y = u * v_x + v * v_y + p_y

    return continuity ** 2 + irrotational ** 2 + mom_x ** 2 + mom_y ** 2


def compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t):
    # 1. PDEs
    loss_pde = torch.mean(compute_pde_residuals(model, x_coloc, y_coloc))

    # 2. Slip Condition
    u_b, v_b, _ = model(x_bnd, y_bnd)
    loss_slip = torch.mean((u_b * nx_bnd + v_b * ny_bnd) ** 2)

    # 3. Far-Field (Vortex Decay)
    u_f, v_f, p_f = model(x_ff, y_ff)
    r2_ff = x_ff ** 2 + y_ff ** 2 + 1e-8
    u_ff_t = 1.0 - (Gamma_t / (2 * torch.pi)) * y_ff / r2_ff
    v_ff_t = (Gamma_t / (2 * torch.pi)) * x_ff / r2_ff
    p_ff_t = 0.5 - 0.5 * (u_ff_t ** 2 + v_ff_t ** 2)

    loss_ff = torch.mean((u_f - u_ff_t) ** 2 + (v_f - v_ff_t) ** 2 + (p_f - p_ff_t) ** 2)

    # 4. Global Circulation
    dx = torch.roll(x_bnd, -1, 0) - x_bnd
    dy = torch.roll(y_bnd, -1, 0) - y_bnd

    # trapezoidal
    u_avg = 0.5 * (u_b + torch.roll(u_b, -1, 0))
    v_avg = 0.5 * (v_b + torch.roll(v_b, -1, 0))
    Gamma_pred = torch.sum(u_avg * dx + v_avg * dy)

    loss_circ = (Gamma_pred - Gamma_t) ** 2 * 0.1

    return loss_pde + loss_slip + loss_ff + loss_circ


def sample_points(model, x_coloc, y_coloc, mu_x, mu_y, c,
                   n_replace=1500, n_candidate_pool=20000, ff_radius=6.0,
                   protected_frac=0.5):
    """
    Sample points with a protected reserve to retain distribution and convergence
    """
    model.eval()
    n_total = x_coloc.shape[0]
    n_protected = int(n_total * protected_frac)

    # Score the current adaptive fraction
    x_adapt = x_coloc[n_protected:].clone().requires_grad_(True)
    y_adapt = y_coloc[n_protected:].clone().requires_grad_(True)
    current_res = compute_pde_residuals(model, x_adapt, y_adapt).detach().squeeze()

    # Candidate pool spans the domain
    n_draw = int(n_candidate_pool * 1.25)
    r_rand = ff_radius * np.sqrt(np.random.uniform(0.0, 1.0, n_draw))
    theta_rand = np.random.uniform(0.0, 2 * np.pi, n_draw)
    x_rand = r_rand * np.cos(theta_rand)
    y_rand = r_rand * np.sin(theta_rand)
    mask = is_exterior(x_rand, y_rand, mu_x, mu_y, c)

    x_cand = torch.tensor(x_rand[mask][:n_candidate_pool], dtype=torch.float32).view(-1, 1).to(device)
    y_cand = torch.tensor(y_rand[mask][:n_candidate_pool], dtype=torch.float32).view(-1, 1).to(device)

    x_cand_g = x_cand.clone().requires_grad_(True)
    y_cand_g = y_cand.clone().requires_grad_(True)
    cand_res = compute_pde_residuals(model, x_cand_g, y_cand_g).detach().squeeze()

    n_adapt = n_total - n_protected
    n_keep = n_adapt - n_replace
    keep_idx = torch.argsort(current_res)[:n_keep]
    add_idx = torch.argsort(cand_res, descending=True)[:n_replace]

    x_protected = x_coloc[:n_protected]
    y_protected = y_coloc[:n_protected]

    x_new = torch.cat([x_protected, x_coloc[n_protected:][keep_idx], x_cand[add_idx]], dim=0)
    y_new = torch.cat([y_protected, y_coloc[n_protected:][keep_idx], y_cand[add_idx]], dim=0)

    model.train()
    return x_new.detach(), y_new.detach()


def train(mu_x=-0.1, mu_y=0.0):
    c = 1.0
    alpha = 0.0
    R = get_cylinder_radius(mu_x, mu_y, c)
    z0 = mu_x + 1j * mu_y

    Gamma_analytical = 4 * np.pi * R * np.sin(alpha + np.angle(1.0 - z0))
    Gamma_t = torch.tensor(Gamma_analytical, dtype=torch.float32).to(device)

    print(f"\n--- Training Physical Domain: mu_x={mu_x} mu_y={mu_y} ---")
    print(f"  Target Gamma: {Gamma_analytical:.4f}")

    x_bnd, y_bnd, nx_bnd, ny_bnd = generate_foil_boundary(1000, mu_x, mu_y, c)
    x_ff, y_ff = generate_farfield(1000)
    x_coloc, y_coloc = generate_collocation_points(12000, mu_x=mu_x, mu_y=mu_y, c=c)

    protected_frac = 0.5
    n_protected = int(x_coloc.shape[0] * protected_frac)

    model = EulerPINN(gamma=Gamma_analytical).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 3000
    sample_start = 1500
    sample_interval = 500

    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t)
        loss.backward()
        optimiser.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f}")

        if sample_start <= epoch < epochs and epoch % sample_interval == 0:
            x_coloc, y_coloc = sample_points(model, x_coloc, y_coloc, mu_x, mu_y, c, n_replace=1000,
                                             protected_frac=protected_frac)

    print("Starting L-BFGS...")
    optimiser_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1000, line_search_fn="strong_wolfe")

    def closure():
        optimiser_lbfgs.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t)
        loss.backward()
        return loss

    optimiser_lbfgs.step(closure)

    final_loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t)
    print(f"L-BFGS Final Loss: {final_loss.item():.6f}")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/euler_pinn_{mu_x}_{mu_y}.pth')

    np.savez(f'data/coloc_points_{mu_x}_{mu_y}.npz',
             x=x_coloc.detach().cpu().numpy().flatten(),
             y=y_coloc.detach().cpu().numpy().flatten(),
             n_protected=n_protected)
    print(f"Saved final collocation points: data/coloc_points_{mu_x}_{mu_y}.npz")


if __name__ == "__main__":
    train(mu_x=-0.1, mu_y=0.0)
    train(mu_x=-0.1, mu_y=0.05)