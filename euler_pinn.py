import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

def generate_foil_boundary(num_points=400, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Generates the (x,y) coordinates and normal vectors for the airfoil."""
    R = np.sqrt((c - mu_x)**2 + mu_y**2)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)

    # Cylinder plane
    zeta = (mu_x + R * np.cos(theta)) + 1j * (mu_y + R * np.sin(theta))

    # Joukowsky transform (physical plane)
    z = zeta + (c**2 / zeta)
    x_b = z.real
    y_b = z.imag

    # normal vector
    dz_dzeta = 1.0 - (c**2 / zeta**2)
    dzeta_dtheta = 1j * R * np.exp(1j * theta)
    T_z = dz_dzeta * dzeta_dtheta

    n_x = T_z.imag
    n_y = -T_z.real

    # normalise
    magnitude = np.sqrt(n_x**2 + n_y**2)
    n_x = n_x / (magnitude + 1e-9)
    n_y = n_y / (magnitude + 1e-9)

    return x_b, y_b, n_x, n_y

def generate_ambient_boundary(num_points=400, length=5.0):
    """Generates a rectangular wind tunnel: Inlet, Outlet, Top/Bottom walls."""
    y_inlet = np.linspace(-length, length, num_points)
    x_inlet = np.full_like(y_inlet, -length)

    y_outlet = np.linspace(-length, length, num_points)
    x_outlet = np.full_like(y_outlet, length)

    x_walls = np.linspace(-length, length, num_points)
    y_top = np.full_like(x_walls, length)
    y_bottom = np.full_like(x_walls, -length)

    x_tb = np.concatenate([x_walls, x_walls])
    y_tb = np.concatenate([y_top, y_bottom])

    return x_inlet, y_inlet, x_outlet, y_outlet, x_tb, y_tb

def generate_field(num_points=400, radius=10.0):
    """Generates points in freestream velocity field"""
    theta = np.linspace(0, 2 * np.pi, num_points)
    x_f = radius * np.cos(theta)
    y_f = radius * np.sin(theta)

    return x_f, y_f

class EulerPINN(nn.Module):
    """
    Inputs: x, y
    Outputs: u, v, p
    """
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
        xy = torch.cat([x, y], dim=1)
        out = self.net(xy)

        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3]

        return u, v, p

def compute_residuals(model, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)

    u, v, p = model(x, y)

    # First derivatives
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, torch.ones_like(v), create_graph=True)[0]
    p_x = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, torch.ones_like(p), create_graph=True)[0]

    # Euler Equations (density rho = 1.0)
    continuity = u_x + v_y
    x_momentum = u * u_x + v * u_y + p_x
    y_momentum = u * v_x + v * v_y + p_y

    # irrotation condition
    irrotationality = v_x - u_y

    return continuity, x_momentum, y_momentum, irrotationality

def train():
    model = EulerPINN().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9995)

    # Data pipeline
    # Collocation points
    # Generate points between x in [-5, 5], y in [-5, 5] (excluding the airfoil interior)
    x_coloc = torch.empty(5000, 1).uniform_(-5.0, 5.0).to(device)
    y_coloc = torch.empty(5000, 1).uniform_(-5.0, 5.0).to(device)

    # airfoil boundary points
    x_b, y_b, nx, ny = generate_foil_boundary()
    x_b = torch.tensor(x_b, dtype=torch.float32).view(-1, 1).to(device)
    y_b = torch.tensor(y_b, dtype=torch.float32).view(-1, 1).to(device)
    n_x = torch.tensor(nx, dtype=torch.float32).view(-1, 1).to(device)
    n_y = torch.tensor(ny, dtype=torch.float32).view(-1, 1).to(device)

    # ambient flow direction
    x_in, y_in, x_out, y_out, x_tb, y_tb = generate_ambient_boundary(length=5.0)

    x_in = torch.tensor(x_in, dtype=torch.float32).view(-1, 1).to(device)
    y_in = torch.tensor(y_in, dtype=torch.float32).view(-1, 1).to(device)

    x_out = torch.tensor(x_out, dtype=torch.float32).view(-1, 1).to(device)
    y_out = torch.tensor(y_out, dtype=torch.float32).view(-1, 1).to(device)

    x_tb = torch.tensor(x_tb, dtype=torch.float32).view(-1, 1).to(device)
    y_tb = torch.tensor(y_tb, dtype=torch.float32).view(-1, 1).to(device)

    epochs = 10000
    for epoch in range(epochs + 1):
        optimiser.zero_grad()

        # PDE Loss (interior)
        cont, x_mom, y_mom, irrot = compute_residuals(model, x_coloc, y_coloc)
        loss_pde = torch.mean(cont ** 2 + x_mom ** 2 + y_mom ** 2 + irrot ** 2)

        # Slip Boundary Loss (airfoil surface)
        u_b, v_b, _ = model(x_b, y_b)
        slip_velocity = u_b * n_x + v_b * n_y  # Dot product V . n
        loss_slip = torch.mean(slip_velocity ** 2)

        # Inlet Loss (Force fluid in)
        u_in, v_in, _ = model(x_in, y_in)
        loss_inlet = torch.mean((u_in - 1.0) ** 2 + (v_in - 0.0) ** 2)

        # Outlet Loss (Reference pressure to 0)
        _, _, p_out = model(x_out, y_out)
        loss_outlet = torch.mean((p_out - 0.0) ** 2)

        # Floor/Ceiling Loss (Keep it horizontal)
        u_tb, v_tb, _ = model(x_tb, y_tb)
        loss_walls = torch.mean((u_tb - 1.0) ** 2 + (v_tb - 0.0) ** 2)

        loss_ambient = loss_inlet + loss_outlet + loss_walls

        # Total Loss
        total_loss = loss_pde + 10.0 * loss_slip + 10.0 * loss_ambient

        total_loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:5d} | Total: {total_loss.item():.6f} | "
                f"PDE: {loss_pde.item():.6f} | Slip: {loss_slip.item():.6f} | Ambient: {loss_ambient.item():.6f}")

    save_path = 'data/euler_pinn.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    train()
