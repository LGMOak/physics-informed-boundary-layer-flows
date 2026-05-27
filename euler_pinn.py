import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x)**2 + mu_y**2)

def generate_foil_boundary(num_points=500, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Airfoil surface in the z-plane via Joukowsky mapping."""
    R = get_cylinder_radius(mu_x, mu_y, c)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)

    # Cylinder plane
    zeta = (mu_x + R * np.cos(theta)) + 1j * (mu_y + R * np.sin(theta))

    # Joukowsky transform (physical plane)
    z = zeta + (c**2 / zeta)

    return z.real, z.imag


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0, epsilon=0.05):
    """
    Returns True if the (x,y) point lies strictly outside the airfoil.
    Evaluated by mapping back to the cylinder plane.
    """
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)

    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y

    # Distance from cylinder center must be greater than Radius + epsilon-tolerance
    return np.abs(zeta - zeta_0) > (R + epsilon)


def generate_collocation_points(n_near=5000, n_mid=2000, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Samples points strictly in the exterior fluid domain"""

    def sample_exterior(n_required, bounds):
        xlo, xhi, ylo, yhi = bounds
        # Generate a massive batch all at once
        x_guess = np.random.uniform(xlo, xhi, n_required * 3)
        y_guess = np.random.uniform(ylo, yhi, n_required * 3)

        # Apply exterior mask
        valid_mask = is_exterior(x_guess, y_guess, mu_x, mu_y, c)

        # Filter and slice exactly the amount needed
        x_valid = x_guess[valid_mask][:n_required]
        y_valid = y_guess[valid_mask][:n_required]
        return x_valid, y_valid

    # Sample domains
    x_near, y_near = sample_exterior(n_near, [-3.0, 3.0, -2.0, 2.0])
    x_mid, y_mid = sample_exterior(n_mid, [-6.0, 6.0, -6.0, 6.0])

    x_t = torch.tensor(np.concatenate([x_near, x_mid]), dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(np.concatenate([y_near, y_mid]), dtype=torch.float32).view(-1, 1).to(device)

    return x_t, y_t

def generate_farfield(num_points=1000, radius=6.0):
    """Far-field enforcement on a circle."""
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x_f = radius * np.cos(theta)
    y_f = radius * np.sin(theta)

    x_f = torch.tensor(x_f, dtype=torch.float32).view(-1, 1).to(device)
    y_f = torch.tensor(y_f, dtype=torch.float32).view(-1, 1).to(device)

    return x_f, y_f

class EulerPINN(nn.Module):
    """
    output: u,v,p
    """
    def __init__(self, c=1.0, mu_x=-0.1, mu_y=0.0):
        super().__init__()
        self.c = c
        self.mu_x = mu_x
        self.mu_y = mu_y
        self.R = get_cylinder_radius(mu_x, mu_y, c)

        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3)
        )

    def compute_sdf(self, x, y):
        """
        Signed distance approximation using the cylinder pre-image.
        d > 0 exterior, d < 0 interior.
        """
        Z_real = x
        Z_imag = y

        Z_sq_real = Z_real ** 2 - Z_imag ** 2 - 4 * self.c ** 2
        Z_sq_imag = 2 * Z_real * Z_imag

        # Complex square root (using magnitude and phase)
        mag = torch.sqrt(Z_sq_real ** 2 + Z_sq_imag ** 2 + 1e-8)
        angle = torch.atan2(Z_sq_imag, Z_sq_real)
        root_real = torch.sqrt(mag) * torch.cos(angle / 2)
        root_imag = torch.sqrt(mag) * torch.sin(angle / 2)

        zp_real, zp_imag = 0.5 * (Z_real + root_real), 0.5 * (Z_imag + root_imag)
        zm_real, zm_imag = 0.5 * (Z_real - root_real), 0.5 * (Z_imag - root_imag)

        # Select exterior root
        mag_p = zp_real ** 2 + zp_imag ** 2
        mag_m = zm_real ** 2 + zm_imag ** 2

        zeta_real = torch.where(mag_p >= mag_m, zp_real, zm_real)
        zeta_imag = torch.where(mag_p >= mag_m, zp_imag, zm_imag)

        # Distance is distance from cylinder centre subtract radius
        dist = torch.sqrt((zeta_real - self.mu_x) ** 2 + (zeta_imag - self.mu_y) ** 2) - self.R
        return dist

    def forward(self, x, y):
        x = x.requires_grad_(True)
        y= y.requires_grad_(True)

        # compute sdf and normal vectors
        d = self.compute_sdf(x, y)
        d_x = torch.autograd.grad(d, x, torch.ones_like(d), create_graph=True)[0]
        d_y = torch.autograd.grad(d, y, torch.ones_like(d), create_graph=True)[0]

        mag = torch.sqrt(d_x ** 2 + d_y ** 2 + 1e-8)
        nx, ny = d_x / mag, d_y / mag

        # learn perturbations
        raw = self.net(torch.cat([x, y], dim=1))
        u_raw = 1.0 + raw[:, 0:1]
        v_raw = 0.0 + raw[:, 1:2]
        p_out = 0.0 + raw[:, 2:3]

        # smoothly drop off
        mask = torch.tanh(d / 0.3)
        Vn = u_raw * nx + v_raw * ny

        u_out = u_raw - (1.0 - mask) * Vn * nx
        v_out = v_raw - (1.0 - mask) * Vn * ny

        return u_out, v_out, p_out


def compute_residuals(model, x, y):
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


def train():
    model = EulerPINN(c=1.0, mu_x=-0.1, mu_y=0.0).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9998)

    # Collocation and Far-field points
    x_coloc, y_coloc = generate_collocation_points(n_near=5000, n_mid=2000)
    x_ff, y_ff = generate_farfield(num_points=1000, radius=6.0)

    # Kutta Condition point (Trailing Edge cusp)
    x_te = torch.tensor([[2.0]], dtype=torch.float32).to(device)
    y_te = torch.tensor([[0.0]], dtype=torch.float32).to(device)

    epochs = 3000
    for epoch in range(epochs + 1):
        optimiser.zero_grad()

        u, v, p = model(x_coloc, y_coloc)

        # Physics Loss
        res_sq = compute_residuals(model, x_coloc, y_coloc)
        loss_pde = torch.mean(res_sq)

        # Far-field Boundary Loss
        out_ff = model.net(torch.cat([x_ff, y_ff], dim=1))
        loss_ff = torch.mean(out_ff ** 2)

        # Kutta Condition (Flow must leave parallel to x-axis v = 0)
        _, v_kutta, _ = model(x_te, y_te)
        loss_kutta = torch.mean(v_kutta ** 2)

        loss_pressure = torch.mean((p - 0.5 * (1.0 - (u ** 2 + v ** 2))) ** 2)

        total_loss = loss_pde + 10.0 * loss_ff + loss_kutta + 10.0 * loss_pressure

        total_loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Total: {total_loss.item():.6f} | "
                  f"PDE: {loss_pde.item():.6f} | Far-field: {loss_ff.item():.6f} |"
                  f" Kutta: {loss_kutta.item():.6f} | Pressure: {loss_pressure.item():.6f}")

    # Stage 2 L-BFGS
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

        u, v, p = model(x_coloc, y_coloc)

        loss_pde = torch.mean(compute_residuals(model, x_coloc, y_coloc))
        out_ff = model.net(torch.cat([x_ff, y_ff], dim=1))
        loss_ff = torch.mean(out_ff ** 2)
        _, v_kutta, _ = model(x_te, y_te)
        loss_kutta = torch.mean(v_kutta ** 2)
        loss_pressure= torch.mean((p - 0.5 * (1.0 - (u ** 2 + v ** 2))) ** 2)

        total_loss = loss_pde + 10.0 * loss_ff + loss_kutta + 10.0 * loss_pressure
        total_loss.backward()

        lbfgs_iter[0] += 1
        if lbfgs_iter[0] % 250 == 0:
            print(f"L-BFGS Iter: {lbfgs_iter[0]:4d} | Total Loss: {total_loss.item():.6f} | PDE: {loss_pde.item():.6f}")

        return total_loss

    optimiser_lbfgs.step(closure)

    save_path = 'data/euler_pinn.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    train()
