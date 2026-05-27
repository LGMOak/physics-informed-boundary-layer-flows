import torch
import torch.nn as nn
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")


# -----------------------------------------------------------------------------
# 1. Geometry and Collocation Data Generation
# -----------------------------------------------------------------------------

def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x) ** 2 + mu_y ** 2)


def generate_foil_boundary_with_normals(num_points=500, mu_x=-0.1, mu_y=0.0, c=1.0):
    """
    Airfoil surface in the z-plane via Joukowsky mapping.
    Also computes the outward-facing normal vectors.
    """
    R = get_cylinder_radius(mu_x, mu_y, c)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)

    # Cylinder plane
    zeta = (mu_x + R * np.cos(theta)) + 1j * (mu_y + R * np.sin(theta))

    # Joukowsky transform (physical plane)
    z = zeta + (c ** 2 / zeta)
    x, y = z.real, z.imag

    # Compute tangent and normal vectors via central differences
    dx = np.gradient(x)
    dy = np.gradient(y)
    ds = np.sqrt(dx ** 2 + dy ** 2)

    # Normal vector pointing outward into the fluid
    nx = dy / ds
    ny = -dx / ds

    # Convert to PyTorch tensors
    x_b = torch.tensor(x, dtype=torch.float32).view(-1, 1).to(device)
    y_b = torch.tensor(y, dtype=torch.float32).view(-1, 1).to(device)
    nx_b = torch.tensor(nx, dtype=torch.float32).view(-1, 1).to(device)
    ny_b = torch.tensor(ny, dtype=torch.float32).view(-1, 1).to(device)

    return x_b, y_b, nx_b, ny_b


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0, epsilon=0.05):
    """Returns True if (x,y) lies strictly outside the airfoil + epsilon."""
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)

    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y
    return np.abs(zeta - zeta_0) > (R + epsilon)


def generate_collocation_points(n_near=5000, n_mid=2000, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Samples points strictly in the exterior fluid domain"""

    def sample_exterior(n_required, bounds):
        xlo, xhi, ylo, yhi = bounds
        x_guess = np.random.uniform(xlo, xhi, n_required * 3)
        y_guess = np.random.uniform(ylo, yhi, n_required * 3)

        valid_mask = is_exterior(x_guess, y_guess, mu_x, mu_y, c)
        x_valid = x_guess[valid_mask][:n_required]
        y_valid = y_guess[valid_mask][:n_required]
        return x_valid, y_valid

    x_near, y_near = sample_exterior(n_near, [-3.0, 3.0, -2.0, 2.0])
    x_mid, y_mid = sample_exterior(n_mid, [-6.0, 6.0, -6.0, 6.0])

    x_t = torch.tensor(np.concatenate([x_near, x_mid]), dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(np.concatenate([y_near, y_mid]), dtype=torch.float32).view(-1, 1).to(device)
    return x_t, y_t


def generate_farfield(num_points=1000, radius=6.0):
    """Far-field boundary points."""
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x_f = radius * np.cos(theta)
    y_f = radius * np.sin(theta)

    x_f = torch.tensor(x_f, dtype=torch.float32).view(-1, 1).to(device)
    y_f = torch.tensor(y_f, dtype=torch.float32).view(-1, 1).to(device)
    return x_f, y_f


# -----------------------------------------------------------------------------
# 2. Neural Network
# -----------------------------------------------------------------------------

class EulerPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3)
        )

    def forward(self, x, y):
        # Predict perturbation and add to freestream assumption
        raw = self.net(torch.cat([x, y], dim=1))
        u_out = 1.0 + raw[:, 0:1]
        v_out = 0.0 + raw[:, 1:2]
        p_out = 0.0 + raw[:, 2:3]
        return u_out, v_out, p_out


# -----------------------------------------------------------------------------
# 3. Physics & Loss Computation
# -----------------------------------------------------------------------------

def compute_pde_residuals(model, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)

    u, v, p = model(x, y)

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


# -----------------------------------------------------------------------------
# 4. Training Loop
# -----------------------------------------------------------------------------

def train():
    model = EulerPINN().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9998)

    # Pre-compute fixed datasets
    x_coloc, y_coloc = generate_collocation_points(n_near=5000, n_mid=2000)
    x_ff, y_ff = generate_farfield(num_points=1000, radius=6.0)
    x_bnd, y_bnd, nx_bnd, ny_bnd = generate_foil_boundary_with_normals(num_points=1000)

    # Kutta Condition point (Trailing Edge cusp approximation for c=1.0)
    x_te = torch.tensor([[2.0]], dtype=torch.float32).to(device)
    y_te = torch.tensor([[0.0]], dtype=torch.float32).to(device)

    # Ensure output directory exists
    os.makedirs('data', exist_ok=True)

    epochs = 3000
    for epoch in range(epochs + 1):
        optimiser.zero_grad()

        # 1. PDE Loss (Interior Physics)
        res_sq = compute_pde_residuals(model, x_coloc, y_coloc)
        loss_pde = torch.mean(res_sq)

        # 2. Boundary Slip Loss (V · n = 0)
        u_b, v_b, _ = model(x_bnd, y_bnd)
        normal_velocity = u_b * nx_bnd + v_b * ny_bnd
        loss_slip = torch.mean(normal_velocity ** 2)

        # 3. Far-field Boundary Loss (raw network outputs should go to 0)
        u_f, v_f, p_f = model(x_ff, y_ff)
        loss_ff = torch.mean((u_f - 1.0) ** 2 + v_f ** 2 + p_f ** 2)

        # 4. Kutta Condition (Flow leaves trailing edge smoothly)
        _, v_kutta, _ = model(x_te, y_te)
        loss_kutta = torch.mean(v_kutta ** 2)

        # Total Loss - Notice weights are balanced to 1.0 initially to prevent fighting
        total_loss = loss_pde + loss_slip + loss_ff + loss_kutta

        total_loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Total: {total_loss.item():.5f} | "
                  f"PDE: {loss_pde.item():.5f} | Slip: {loss_slip.item():.5f} | "
                  f"Far-field: {loss_ff.item():.5f} | Kutta: {loss_kutta.item():.5f}")

    # Stage 2: L-BFGS Optimization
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

        loss_pde = torch.mean(compute_pde_residuals(model, x_coloc, y_coloc))

        u_b, v_b, _ = model(x_bnd, y_bnd)
        loss_slip = torch.mean((u_b * nx_bnd + v_b * ny_bnd) ** 2)

        u_f, v_f, p_f = model(x_ff, y_ff)
        loss_ff = torch.mean((u_f - 1.0) ** 2 + v_f ** 2 + p_f ** 2)

        _, v_kutta, _ = model(x_te, y_te)
        loss_kutta = torch.mean(v_kutta ** 2)

        total_loss = loss_pde + loss_slip + loss_ff + loss_kutta
        total_loss.backward()

        lbfgs_iter[0] += 1
        if lbfgs_iter[0] % 200 == 0:
            print(f"L-BFGS Iter: {lbfgs_iter[0]:4d} | Total Loss: {total_loss.item():.6f} | "
                  f"PDE: {loss_pde.item():.6f} | Slip: {loss_slip.item():.6f}")

        return total_loss

    optimiser_lbfgs.step(closure)

    save_path = 'data/euler_pinn.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    train()