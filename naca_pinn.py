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
    """
    Standard NACA 4-digit series camber line yc(x), slope dyc/dx, and half-thickness yt(x)
    :param x: position
    :param m: maximum camber
    :param p: position of maximum camber
    :param t: maximum thickness
    """
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                  + 0.2843 * x ** 3 - 0.1015 * x ** 4)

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
    """
    Generates airfoil points
    """
    # beta in [0 pi] covers leading edge to trailing edge entirely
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

    # close loops
    xb = np.append(xb, xb[0])
    yb = np.append(yb, yb[0])

    # normal vector
    tx = np.gradient(xb)
    ty = np.gradient(yb)
    nx, ny = -ty, tx
    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-8
    nx, ny = nx / mag, ny / mag

    # Shapely polygon
    coords = np.column_stack((xb, yb))
    airfoil_poly = Polygon(coords)

    to_tensor = lambda arr: torch.tensor(arr[:-1], dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(xb), to_tensor(yb), to_tensor(nx), to_tensor(ny), airfoil_poly, (xb, yb, nx, ny)

def generate_collocation_points(n_points, airfoil_poly, x_min=-3.0, x_max=5.0, y_min=-3.0, y_max=3.0):
    """
    Uniform sampling minus inside airfoil
    """
    n_draw = int(n_points * 1.3)

    x = np.random.uniform(x_min, x_max, n_draw)
    y = np.random.uniform(y_min, y_max, n_draw)

    pts = shapely.points(x, y)
    mask = ~shapely.contains(airfoil_poly, pts)

    x_val, y_val = x[mask][:n_points], y[mask][:n_points]
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_val), to_tensor(y_val)

def generate_outer_boundaries(n_points=1500, x_min=-3.0, x_max=5.0, y_min=-3.0, y_max=3.0):
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)

    n = n_points // 4

    # Inlet, ceiling, floor enforce u=1 and v=0 (called freestream)
    x_in = np.full(n, x_min)
    y_in = np.random.uniform(y_min, y_max, n)

    # x_ceil = np.random.uniform(x_min, x_max, n)
    # y_ceil = np.full(n, y_max)
    #
    # x_floor = np.random.uniform(x_min, x_max, n)
    # y_floor = np.full(n, y_min)

    # freestream boundaries together
    # x_fs = np.concatenate([x_in, x_ceil, x_floor])
    # y_fs = np.concatenate([y_in, y_ceil, y_floor])

    # Outlet enforce p=0
    x_out = np.full(n, x_max)
    y_out = np.random.uniform(y_min, y_max, n)

    return to_tensor(x_in), to_tensor(y_in), to_tensor(x_out), to_tensor(y_out)


def torch_naca_distance(x, y, m=0.0, p=0.0, t=0.12):
    """
    Differentiable distance function for NACA airfoil.
    """
    xc = torch.clamp(x, 0.0, 1.0)

    # Thickness
    yt = 5 * t * (0.2969 * torch.sqrt(xc + 1e-8) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4)

    # Camber
    yc = torch.zeros_like(xc)
    if m > 0 and p > 0:
        front_mask = (xc <= p).float()
        back_mask = (xc > p).float()

        yc_front = (m / p ** 2) * (2 * p * xc - xc ** 2)
        yc_back = (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * xc - xc ** 2)

        yc = front_mask * yc_front + back_mask * yc_back

    y_upper = yc + yt
    y_lower = yc - yt

    # Distance to upper and lower surfaces
    d_upper = torch.abs(y - y_upper)
    d_lower = torch.abs(y - y_lower)
    d_body = torch.min(d_upper, d_lower)

    # Distances for points past the leading/trailing edges
    d_le = torch.sqrt(x ** 2 + y ** 2)
    d_te = torch.sqrt((x - 1.0) ** 2 + y ** 2)

    D = torch.where(x < 0, d_le, torch.where(x > 1, d_te, d_body))
    return D

class ViscousPINN(nn.Module):
    def __init__(self, Re, m=0.0, p=0.0, t=0.12,
                 input_dim=2, hidden_dim=64, output_dim=2, num_layers=5):
        super().__init__()
        self.register_buffer('Re', torch.tensor(Re, dtype=torch.float32))
        self.m = m
        self.p = p
        self.t = t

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

        psi_out = y + raw[:, 0:1]
        p_out = 0.0 + raw[:, 1:2]
        return psi_out, p_out

def get_velocity_pressure(model, x, y):
    """Retrieve the velocity components u,v and pressure p from the stream function"""
    x.requires_grad_(True)
    y.requires_grad_(True)
    psi, p = model(x, y)

    u = torch.autograd.grad(psi, y, torch.ones_like(psi), create_graph=True)[0]
    v = -torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]

    return psi, u, v, p

def compute_pde_residuals(model, x, y):
    """
    Steady incompressible Navier-Stokes residuals.
    """
    psi, u, v, p = get_velocity_pressure(model, x, y)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x), grad(u, y)
    v_x, v_y = grad(v, x), grad(v, y)
    p_x, p_y = grad(p, x), grad(p, y)

    u_xx = grad(u_x, x)
    u_yy = grad(u_y, y)
    v_xx = grad(v_x, x)
    v_yy = grad(v_y, y)

    inv_Re = 1.0 / model.Re

    # continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)

    return mom_x ** 2 + mom_y ** 2


def compute_loss_terms(model, x_coloc, y_coloc, x_bnd, y_bnd, x_fs, y_fs, x_out, y_out):
    loss_pde = torch.mean(compute_pde_residuals(model, x_coloc, y_coloc))

    # Wall no-slip
    psi_b, u_b, v_b, _ = get_velocity_pressure(model, x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2 + psi_b ** 2)

    # Freestream (inlet)
    _, u_fs, v_fs, _ = get_velocity_pressure(model, x_fs, y_fs)
    loss_fs = torch.mean((u_fs - 1.0) ** 2 + v_fs ** 2)

    # Outlet (zero pressure)
    _, _, _, p_out = get_velocity_pressure(model, x_out, y_out)
    loss_out = torch.mean(p_out ** 2)

    loss_outer = loss_fs + loss_out

    return loss_pde, loss_wall, loss_outer, loss_fs, loss_out

def compute_loss(model, x_coloc, y_coloc, x_bnd, y_bnd, x_fs, y_fs, x_out, y_out, weights):

    loss_pde, loss_wall, loss_outer, loss_fs, loss_out = compute_loss_terms(
        model, x_coloc, y_coloc, x_bnd, y_bnd, x_fs, y_fs, x_out, y_out)

    total = weights['pde'] * loss_pde + weights['wall'] * loss_wall + weights['ff'] * loss_outer
    return total, loss_pde, loss_wall, loss_outer, loss_fs, loss_out


def update_loss_weights(model, loss_pde, loss_wall, loss_ff, weights, alpha=0.9):
    params = list(model.parameters())

    def max_grad(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        vals = [g.abs().max() for g in grads if g is not None]
        return torch.stack(vals).max() if vals else torch.tensor(0.0, device=loss.device)

    def mean_grad(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        vals = [g.abs().flatten() for g in grads if g is not None]
        return torch.cat(vals).mean() if vals else torch.tensor(1e-8, device=loss.device)

    with torch.no_grad():
        max_pde = max_grad(loss_pde)

    mean_wall = mean_grad(loss_wall)
    mean_ff = mean_grad(loss_ff)

    lambda_wall_hat = (max_pde / (mean_wall + 1e-8)).item()
    lambda_ff_hat = (max_pde / (mean_ff + 1e-8)).item()

    # exponential moving average
    new_w_wall = alpha * weights['wall'] + (1 - alpha) * lambda_wall_hat
    new_w_ff = alpha * weights['ff'] + (1 - alpha) * lambda_ff_hat

    weights['wall'] = min(new_w_wall, 200.0)
    weights['ff'] = min(new_w_ff, 200.0)
    # weights['pde'] stays fixed at 1.0 as the reference scale
    return weights


def sample_points(model, airfoil_poly, n_new=1000, n_candidates=20000,
                   x_min=-3.0, x_max=5.0, y_min=-3.0, y_max=3.0):
    """Residual Adaptive Refinement resampling points. Tensor of highest residual-error points"""
    model.eval()

    # Generate uniform candidates
    x_cand_raw = np.random.uniform(x_min, x_max, n_candidates)
    y_cand_raw = np.random.uniform(y_min, y_max, n_candidates)

    # Mask out inside the airfoil
    pts = shapely.points(x_cand_raw, y_cand_raw)
    mask = ~shapely.contains(airfoil_poly, pts)

    x_cand = torch.tensor(x_cand_raw[mask], dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    y_cand = torch.tensor(y_cand_raw[mask], dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)

    # Find the worst errors
    cand_res = compute_pde_residuals(model, x_cand, y_cand).detach().squeeze()
    add_idx = torch.argsort(cand_res, descending=True)[:n_new]

    model.train()
    return x_cand[add_idx].detach(), y_cand[add_idx].detach()


def train(m=0.0, p=0.0, t=0.12, Re=1000.0, num_boundary=400):
    c = 1.0

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"Training viscous NACA {tag}, Re={Re:.0f}")

    x_bnd, y_bnd, nx_bnd, ny_bnd, airfoil_poly, geom_data = generate_naca_polygon(num_boundary, m, p, t, c)

    x_fs, y_fs, x_out, y_out = generate_outer_boundaries(1000)
    x_core, y_core = generate_collocation_points(6000, airfoil_poly)

    # empty RAR points initialisation
    x_rar = torch.empty(0, 1).to(device)
    y_rar = torch.empty(0, 1).to(device)

    model = ViscousPINN(Re=Re, m=m, p=p, t=t).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.999)

    epochs = 3000
    reweigh_iter = 100
    resample_iter = 500
    resample_burnin = 300
    resample_cutoff = 3500 # let model converge


    weights = {'pde': 1.0, 'wall': 10, 'ff': 10}

    for epoch in range(epochs + 1):
        optimiser.zero_grad()

        x_coloc = torch.cat([x_core, x_rar], dim=0)
        y_coloc = torch.cat([y_core, y_rar], dim=0)

        total_loss, loss_pde, loss_wall, loss_outer, loss_fs, loss_out = compute_loss(
            model, x_coloc, y_coloc, x_bnd, y_bnd, x_fs, y_fs, x_out, y_out, weights
        )

        # need_reweight = epoch > 0 and epoch % reweigh_iter == 0
        total_loss.backward()
        #
        # if need_reweight:
        #     weights = update_loss_weights(model, loss_pde, loss_wall, loss_outer, weights)

        optimiser.step()
        scheduler.step()

        if resample_burnin < epoch < resample_cutoff and epoch % resample_iter == 0:
            x_rar, y_rar = sample_points(model, airfoil_poly)

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:5d} | Total: {total_loss.item():.6f}"
                f"\nPDE: {loss_pde.item():.6f} | Wall: {loss_wall.item():.6f} | Outer: {loss_outer.item():.6f}"
                f"\nFS Loss: {loss_fs.item():.6f} | Outlet Loss: {loss_out.item():.6f}"
                f"\nw_wall: {weights['wall']:.2f} | w_ff: {weights['ff']:.2f}\n"
            )

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/viscous_pinn_{tag}_Re{int(Re)}.pth')
    print(f"Saved: data/viscous_pinn_{tag}_Re{int(Re)}.pth")

    np.savez(f'data/coloc_points_{tag}_Re{int(Re)}.npz',
             x=x_coloc.detach().cpu().numpy().flatten(),
             y=y_coloc.detach().cpu().numpy().flatten(),
             n_protected=int(x_coloc.shape[0] * 0.5))


if __name__ == "__main__":
    train(m=0.0, p=0.0, t=0.12, Re=1000.0)

    # train(m=0.02, p=0.4, t=0.12, Re=1000.0)