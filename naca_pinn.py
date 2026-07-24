import torch
import torch.nn as nn
import numpy as np
import os
import shapely
from shapely.geometry import Polygon

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

def naca_camber_thickness(x, m, p, t):
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m > 0 and p > 0:
        front = x <= p
        back = x > p
        yc[front] = (m / p ** 2) * (2 * p * x[front] - x[front] ** 2)
        yc[back] = (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x[back] - x[back] ** 2)
        dyc[front] = (2 * m / p ** 2) * (p - x[front])
        dyc[back] = (2 * m / (1 - p) ** 2) * (p - x[back])
    return yc, dyc, yt

def generate_naca_polygon(num_points=600, m=0.0, p=0.0, t=0.12, c=1.0):
    beta = np.linspace(0, np.pi, num_points)
    x = (1 - np.cos(beta)) / 2
    yc, dyc, yt = naca_camber_thickness(x, m, p, t)
    theta = np.arcsin(dyc)

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    xb = np.concatenate([xu, xl[::-1][1:-1]]) * c
    yb = np.concatenate([yu, yl[::-1][1:-1]]) * c
    xb = np.append(xb, xb[0])
    yb = np.append(yb, yb[0])

    coords = np.column_stack((xb, yb))
    airfoil_poly = Polygon(coords)

    to_tensor = lambda arr: torch.tensor(arr[:-1], dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(xb), to_tensor(yb), airfoil_poly


def generate_collocation_points(airfoil_poly):
    def get_points_in_box(n, x_min, x_max, y_min, y_max):
        x = np.random.uniform(x_min, x_max, int(n * 1.5))
        y = np.random.uniform(y_min, y_max, int(n * 1.5))
        pts = shapely.points(x, y)
        mask = ~shapely.contains(airfoil_poly, pts)
        return x[mask][:n], y[mask][:n]

    # Background 10,000 points over the domain
    x_bg, y_bg = get_points_in_box(10000, -3.0, 5.0, -3.0, 3.0)

    # Wake Zone 10,000 points trailing the airfoil
    x_wake, y_wake = get_points_in_box(10000, 1.0, 5.0, -0.3, 0.3)

    # Near-surface points
    x_wall, y_wall = get_points_in_box(10000, -0.5, 1.5, -0.3, 0.3)

    # Labels for visualisation (0=bg, 1=wake)
    labels = np.concatenate([np.zeros(10000), np.ones(10000), np.full(10000, 2)])

    x_val = np.concatenate([x_bg, x_wake, x_wall])
    y_val = np.concatenate([y_bg, y_wake, y_wall])

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_val), to_tensor(y_val), labels

def generate_outer_boundaries(n_points=1000, x_min=-3.0, x_max=5.0, y_min=-3.0, y_max=3.0):
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    n = n_points // 4

    x_in = np.full(n, x_min)
    y_in = np.random.uniform(y_min, y_max, n)

    x_ceil = np.random.uniform(x_min, x_max, n)
    y_ceil = np.full(n, y_max)
    x_floor = np.random.uniform(x_min, x_max, n)
    y_floor = np.full(n, y_min)

    x_out = np.full(n, x_max)
    y_out = np.random.uniform(y_min, y_max, n)

    return (to_tensor(x_in), to_tensor(y_in), to_tensor(x_ceil), to_tensor(y_ceil),
            to_tensor(x_floor), to_tensor(y_floor), to_tensor(x_out), to_tensor(y_out))

class ViscousPINN(nn.Module):
    def __init__(self, Re, input_dim=2, hidden_dim=128, output_dim=3, num_layers=6):
        super().__init__()
        self.register_buffer('Re', torch.tensor(Re, dtype=torch.float32))
        self.phi = nn.Tanh()

        self.m_gate = nn.Linear(input_dim, hidden_dim)
        self.n_gate = nn.Linear(input_dim, hidden_dim)
        self.h_init = nn.Linear(input_dim, hidden_dim)

        self.z_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.last_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, y):
        inputs = torch.cat([x, y], dim=1)

        m = self.phi(self.m_gate(inputs))
        n = self.phi(self.n_gate(inputs))
        h = self.phi(self.h_init(inputs))

        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1.0 - z) * m + z * n

        raw = self.last_layer(h)
        u = 1.0 + raw[:, 0:1]
        v = 0.0 + raw[:, 1:2]
        p = 0.0 + raw[:, 2:3]

        return u, v, p


def compute_pde_residuals(model, x, y):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)

    u, v, p = model(x, y)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x), grad(u, y)
    v_x, v_y = grad(v, x), grad(v, y)
    p_x, p_y = grad(p, x), grad(p, y)

    u_xx, u_yy = grad(u_x, x), grad(u_y, y)
    v_xx, v_yy = grad(v_x, x), grad(v_y, y)

    inv_Re = 1.0 / model.Re

    # Navier-Stokes
    continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)

    return continuity ** 2 + mom_x ** 2 + mom_y ** 2


def compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out, x_bnd, y_bnd):
    loss_pde = torch.mean(compute_pde_residuals(model, x_coloc, y_coloc))

    # Airfoil (No-Slip)
    u_b, v_b, _ = model(x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2)

    # Inlet
    u_in, v_in, _ = model(x_in, y_in)
    loss_inlet = torch.mean((u_in - 1.0) ** 2 + v_in ** 2)

    # Ceiling & Floor (Freestream)
    u_c, v_c, _ = model(x_ceil, y_ceil)
    u_f, v_f, _ = model(x_floor, y_floor)
    loss_slip = torch.mean((u_c - 1.0) ** 2 + v_c ** 2 + (u_f - 1.0) ** 2 + v_f ** 2)

    # Outlet (Neumann Velocity, Dirichlet Pressure)
    x_out = x_out.clone().requires_grad_(True)
    y_out = y_out.clone().requires_grad_(True)
    u_o, v_o, p_o = model(x_out, y_out)

    u_o_x = torch.autograd.grad(u_o, x_out, torch.ones_like(u_o), create_graph=True)[0]
    v_o_x = torch.autograd.grad(v_o, x_out, torch.ones_like(v_o), create_graph=True)[0]
    loss_out = torch.mean(p_o ** 2 + u_o_x ** 2 + v_o_x ** 2)

    loss_bc = loss_wall + loss_inlet + loss_slip + loss_out

    return loss_pde + (10.0 * loss_bc)

def sample_points(model, x_coloc, y_coloc, labels, airfoil_poly, n_add=500, n_candidate_pool=10000):
    """
    Probabilistic point sampling based on residual
    """
    model.eval()

    # Generate a purely uniform candidate pool over the entire wind tunnel
    n_draw = int(n_candidate_pool * 1.5)
    x = np.random.uniform(-3.0, 5.0, n_draw)
    y = np.random.uniform(-3.0, 3.0, n_draw)
    pts = shapely.points(x, y)
    mask = ~shapely.contains(airfoil_poly, pts)

    x_cand = torch.tensor(x[mask][:n_candidate_pool], dtype=torch.float32).view(-1, 1).to(device)
    y_cand = torch.tensor(y[mask][:n_candidate_pool], dtype=torch.float32).view(-1, 1).to(device)

    # Evaluate residuals on the candidate pool
    res = compute_pde_residuals(model, x_cand, y_cand).detach().squeeze()

    probs = res / (res.sum() + 1e-9)
    add_idx = torch.multinomial(probs, n_add, replacement=False)

    x_new = torch.cat([x_coloc, x_cand[add_idx]], dim=0)
    y_new = torch.cat([y_coloc, y_cand[add_idx]], dim=0)

    labels_new = np.concatenate([labels, np.full(n_add, 3)])

    model.train()
    return x_new, y_new, labels_new

def train(m=0.0, p=0.0, t=0.12, Re=200.0):
    c = 1.0
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\nTraining Viscous NACA {tag}, Re={Re:.0f}")

    # Generate static points
    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(1000, m, p, t, c)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(4000)
    x_coloc, y_coloc, labels = generate_collocation_points(airfoil_poly)

    model = ViscousPINN(Re=Re).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9996)
    epochs = 10000

    rad_start_epoch = 2000
    rad_interval = 1000
    n_add_per_rad = 500
    rad_stop_epoch = 6000

    print("Phase 1: Adam...")
    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out, x_bnd,
                            y_bnd)
        loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f}")

        if rad_start_epoch <= epoch <= rad_stop_epoch and epoch % rad_interval == 0:
            x_coloc, y_coloc, labels = sample_points(
                model, x_coloc, y_coloc, labels, airfoil_poly,
                n_add=n_add_per_rad,
                n_candidate_pool=20000
            )
            print(f"RAR Added {n_add_per_rad} high-error points. New dataset size: {x_coloc.shape[0]}")

    print("\nPhase 2: L-BFGS...")
    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=1000, line_search_fn="strong_wolfe")

    def closure():
        lbfgs_optim.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out, x_bnd,
                            y_bnd)
        loss.backward()
        return loss

    lbfgs_optim.step(closure)

    final_loss = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out,
                              x_bnd, y_bnd)
    print(f"Training Complete! Final Loss: {final_loss.item():.6f}")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/viscous_pinn_{tag}_Re{int(Re)}.pth')

    np.savez(f'data/coloc_points_{tag}_Re{int(Re)}.npz',
             x=x_coloc.detach().cpu().numpy().flatten(),
             y=y_coloc.detach().cpu().numpy().flatten(),
             labels=labels)

if __name__ == "__main__":
    train(m=0.0, p=0.0, t=0.12, Re=200.0)

    train(m=0.02, p=0.4, t=0.12, Re=200.0)