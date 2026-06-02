import torch
import torch.nn as nn
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")


# Geometry and Collocation Data Generation
def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x) ** 2 + mu_y ** 2)


def generate_foil_boundary(n_foils=100, points=100, c=1.0):
    """
    Airfoil surface in the z-plane via Joukowsky mapping.
    Also computes the outward-facing normal vectors.
    """
    mu_x = np.random.uniform(-0.15, -0.01, n_foils)
    mu_y = np.random.uniform(-0.10, 0.10, n_foils)

    mu_x_exp = np.repeat(mu_x, points)
    mu_y_exp = np.repeat(mu_y, points)

    R = np.sqrt((c - mu_x_exp) ** 2 + mu_y_exp ** 2)
    z0 = mu_x_exp + 1j * mu_y_exp

    theta = np.tile(np.linspace(0, 2 * np.pi, points, endpoint=False), n_foils)

    zeta = z0 + R * np.exp(1j * theta)
    z = zeta + (c ** 2 / zeta)

    # Calculate normals
    dzeta_dtheta = 1j * R * np.exp(1j * theta)
    dz_dzeta = 1.0 - (c ** 2 / zeta ** 2)
    dz_dtheta = dz_dzeta * dzeta_dtheta

    tx, ty = dz_dtheta.real, dz_dtheta.imag
    mag = np.sqrt(tx ** 2 + ty ** 2) + 1e-6
    nx, ny = ty / mag, -tx / mag

    mu_tensor = torch.tensor(np.column_stack((mu_x_exp, mu_y_exp)), dtype=torch.float32).to(device)
    xy_tensor = torch.tensor(np.column_stack((z.real, z.imag)), dtype=torch.float32).to(device)
    n_tensor = torch.tensor(np.column_stack((nx, ny)), dtype=torch.float32).to(device)

    return mu_tensor, xy_tensor, n_tensor


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Returns True if (x,y) lies strictly outside the airfoil"""
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)

    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y
    return np.abs(zeta - zeta_0) > (R + 1e-5)


def generate_collocation_points(n_points=10000, c=1.0):
    """Samples points strictly in the exterior fluid domain"""
    # Sample parameters
    mu_x = np.random.uniform(-0.15, -0.01, n_points)
    mu_y = np.random.uniform(-0.10, 0.10, n_points)

    x_guess = np.random.uniform(-6.0, 6.0, n_points)
    y_guess = np.random.uniform(-6.0, 6.0, n_points)

    # check exterior
    Z = x_guess + 1j * y_guess
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)

    R = np.sqrt((c - mu_x) ** 2 + mu_y ** 2)
    zeta_0 = mu_x + 1j * mu_y

    # Filter points that fell inside their respective airfoils
    valid = np.abs(zeta - zeta_0) > (R + 1e-5)

    mu_tensor = torch.tensor(np.column_stack((mu_x[valid], mu_y[valid])), dtype=torch.float32).to(device)
    xy_tensor = torch.tensor(np.column_stack((x_guess[valid], y_guess[valid])),
                             dtype=torch.float32).requires_grad_(True).to(device)

    return mu_tensor, xy_tensor


def generate_farfield(num_points=1000, radius=6.0):
    """Far-field boundary points."""
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x_f = radius * np.cos(theta)
    y_f = radius * np.sin(theta)

    x_f = torch.tensor(x_f, dtype=torch.float32).view(-1, 1).to(device)
    y_f = torch.tensor(y_f, dtype=torch.float32).view(-1, 1).to(device)
    return x_f, y_f


class EulerDeepONet(nn.Module):
    def __init__(self, branch_dim=64, trunk_dim=64, p_dim=25):
        super().__init__()
        self.p_dim = p_dim

        # Branch takes [mu_x, mu_y]
        self.branch = nn.Sequential(
            nn.Linear(2, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, branch_dim), nn.Tanh(),
            nn.Linear(branch_dim, p_dim * 3)  # Output enough latent features for u, v, and p
        )

        # Trunk takes [x, y]
        self.trunk = nn.Sequential(
            nn.Linear(2, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim), nn.Tanh(),
            nn.Linear(trunk_dim, p_dim * 3)
        )

        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, mu, xy):
        b = self.branch(mu).view(-1, 3, self.p_dim)
        t = self.trunk(xy).view(-1, 3, self.p_dim)

        output = torch.sum(b * t, dim=2) + self.bias

        # Add the freestream perturbation constraint
        u_out = 1.0 + output[:, 0:1]
        v_out = 0.0 + output[:, 1:2]
        p_out = 0.0 + output[:, 2:3]

        return u_out, v_out, p_out


def compute_pde_residuals(model, mu, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)

    xy = torch.cat([x, y], dim=1)

    u, v, p = model(mu, xy)

    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, torch.ones_like(v), create_graph=True)[0]
    p_x = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, torch.ones_like(p), create_graph=True)[0]

    # Continuity & Irrotationality
    continuity = u_x + v_y
    irrotational = v_x - u_y

    # Euler Momentum (rho = 1.0)
    mom_x = u * u_x + v * u_y + p_x
    mom_y = u * v_x + v * v_y + p_y

    return continuity ** 2 + irrotational ** 2 + mom_x ** 2 + mom_y ** 2

def train():
    model = EulerDeepONet().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9998)

    # Colocation data
    mu_coloc, xy_coloc = generate_collocation_points(n_points=6000)
    x_coloc = xy_coloc[:, 0:1].clone().detach().requires_grad_(True)
    y_coloc = xy_coloc[:, 1:2].clone().detach().requires_grad_(True)

    # boundary data
    mu_bnd, xy_bnd, n_bnd = generate_foil_boundary(n_foils=100, points=100)
    nx_bnd, ny_bnd = n_bnd[:, 0:1], n_bnd[:, 1:2]

    # far-field data
    x_ff, y_ff = generate_farfield(num_points=1000, radius=6.0)
    xy_ff = torch.cat([x_ff, y_ff], dim=1)

    # generate airfoils
    mu_x_ff = torch.empty(1000, 1).uniform_(-0.15, -0.01)
    mu_y_ff = torch.empty(1000, 1).uniform_(-0.10, 0.10)
    mu_ff = torch.cat([mu_x_ff, mu_y_ff], dim=1).to(device)

    # Kutta Condition
    mu_x_te = torch.empty(100, 1).uniform_(-0.15, -0.01)
    mu_y_te = torch.empty(100, 1).uniform_(-0.10, 0.10)
    mu_te = torch.cat([mu_x_te, mu_y_te], dim=1).to(device)

    # trailing edge always at (2,0)
    xy_te = torch.tensor([[2.0, 0.0]], dtype=torch.float32).to(device).repeat(100, 1)

    os.makedirs('data', exist_ok=True)

    epochs = 4000
    for epoch in range(epochs + 1):
        optimiser.zero_grad()

        # Physics Loss
        res_sq = compute_pde_residuals(model, mu_coloc, x_coloc, y_coloc)
        loss_pde = torch.mean(res_sq)

        # Boundary slip loss
        u_b, v_b, _ = model(mu_bnd, xy_bnd)
        normal_velocity = u_b * nx_bnd + v_b * ny_bnd
        loss_slip = torch.mean(normal_velocity ** 2)

        # Far-field Boundary Loss
        u_f, v_f, p_f = model(mu_ff, xy_ff)
        loss_ff = torch.mean((u_f - 1.0) ** 2 + v_f ** 2 + p_f ** 2)

        # Kutta Condition
        _, v_kutta, _ = model(mu_te, xy_te)
        loss_kutta = torch.mean(v_kutta ** 2)

        # Total Loss
        total_loss = loss_pde + loss_slip + loss_ff + loss_kutta

        total_loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Total: {total_loss.item():.5f} | "
                  f"PDE: {loss_pde.item():.5f} | Slip: {loss_slip.item():.5f} | "
                  f"Far-field: {loss_ff.item():.5f} | Kutta: {loss_kutta.item():.5f}")

    # L-BFGS Optimisation Stage
    optimiser_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=1000,
        history_size=50,
        line_search_fn="strong_wolfe"
    )

    lbfgs_iter = [0]

    def closure():
        optimiser_lbfgs.zero_grad()
        loss_pde = torch.mean(compute_pde_residuals(model, mu_coloc, x_coloc, y_coloc))

        u_b, v_b, _ = model(mu_bnd, xy_bnd)
        loss_slip = torch.mean((u_b * nx_bnd + v_b * ny_bnd) ** 2)

        u_f, v_f, p_f = model(mu_ff, xy_ff)
        loss_ff = torch.mean((u_f - 1.0) ** 2 + v_f ** 2 + p_f ** 2)

        _, v_kutta, _ = model(mu_te, xy_te)
        loss_kutta = torch.mean(v_kutta ** 2)

        total_loss = loss_pde + loss_slip + loss_ff + loss_kutta
        total_loss.backward()

        lbfgs_iter[0] += 1
        if lbfgs_iter[0] % 200 == 0:
            print(f"L-BFGS Iter: {lbfgs_iter[0]:4d} | Total Loss: {total_loss.item():.6f}")
        return total_loss

    optimiser_lbfgs.step(closure)


    save_path = 'data/euler_deeponet.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    train()