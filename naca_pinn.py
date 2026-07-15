import torch
import torch.nn as nn
import numpy as np
import os
import shapely
from shapely.geometry import Polygon
from scipy.spatial import cKDTree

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

def generate_near_wall_points(n_bound, geom_data, airfoil_poly, Re, c=1.0,
                              x_min=-3.0, x_max=5.0, y_min=-3.0, y_max=3.0, offset_scale=0.5):
    """Heuristic for sampling points within boundary layer based on Blasius boundary layer thickness.
    n_bound refers to discretisation of airfoil"""
    xb, yb, nx, ny = geom_data

    xb_r = np.repeat(xb, n_bound)
    yb_r = np.repeat(yb, n_bound)
    nx_r = np.repeat(nx, n_bound)
    ny_r = np.repeat(ny, n_bound)

    x_clamped = np.clip(xb_r, 1e-3, None)
    Re_x = Re * x_clamped / c
    delta = 5.0 * x_clamped / np.sqrt(Re_x)

    # tail decay
    s = delta * np.random.exponential(scale=offset_scale, size=xb_r.shape)

    x_new = xb_r + s * nx_r
    y_new = yb_r + s * ny_r

    pts = shapely.points(x_new, y_new)
    mask = (~shapely.contains(airfoil_poly, pts)) & \
           (x_new > x_min) & (x_new < x_max) & (y_new > y_min) & (y_new < y_max)

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_new[mask]), to_tensor(y_new[mask])


def generate_wake_points(n_points, airfoil_poly, x_min=1.0, x_max=5.0, y_min=-0.5, y_max=0.5):
    """
    Densely sample the wake region behind the trailing edge.
    """
    x = np.random.uniform(x_min, x_max, n_points)
    y = np.random.uniform(y_min, y_max, n_points)

    pts = shapely.points(x, y)
    mask = ~shapely.contains(airfoil_poly, pts)

    x_val, y_val = x[mask], y[mask]
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)

    return to_tensor(x_val), to_tensor(y_val)

def compute_sdf_weight(x, y, xb, yb, w_max=5.0, epsilon=0.1):
    """
    Spatial weighting using geometric distance to the airfoil surface.
    Weight decays exponentially from w_max at the wall to 1.0 in the far-field.
    """
    x_np = x.detach().cpu().numpy().flatten()
    y_np = y.detach().cpu().numpy().flatten()

    xb_np = xb.detach().cpu().numpy().flatten()
    yb_np = yb.detach().cpu().numpy().flatten()

    # Quickly find the shortest distance to the boundary
    tree = cKDTree(np.column_stack([xb_np, yb_np]))
    dist, _ = tree.query(np.column_stack([x_np, y_np]))

    # Exponential decay
    weight = 1.0 + (w_max - 1.0) * np.exp(-dist / epsilon)

    return torch.tensor(weight, dtype=torch.float32).view(-1, 1).to(x.device)

def generate_outer_boundaries(n_points=1000, x_min=-3.0, x_max=5.0, y_min=-3.0, y_max=3.0):
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)

    n = n_points // 4

    # Inlet enforce u=1 and v=0 (called freestream)
    x_in = np.full(n, x_min)
    y_in = np.random.uniform(y_min, y_max, n)

    # Ceiling, floor enforce v=0
    x_ceil = np.random.uniform(x_min, x_max, n)
    y_ceil = np.full(n, y_max)

    x_floor = np.random.uniform(x_min, x_max, n)
    y_floor = np.full(n, y_min)

    # Outlet enforce p=0
    x_out = np.full(n, x_max)
    y_out = np.random.uniform(y_min, y_max, n)

    return (to_tensor(x_in), to_tensor(y_in),
            to_tensor(x_ceil), to_tensor(y_ceil),
            to_tensor(x_floor), to_tensor(y_floor),
            to_tensor(x_out), to_tensor(y_out))

class ViscousPINN(nn.Module):
    def __init__(self, Re, m=0.0, p=0.0, t=0.12, alpha=0.0,
                 input_dim=2, hidden_dim=128, output_dim=2, num_layers=8):
        super().__init__()
        # non-learnable known parameters
        self.register_buffer('Re', torch.tensor(Re, dtype=torch.float32))
        self.register_buffer('m', torch.tensor(m, dtype=torch.float32))
        self.register_buffer('p', torch.tensor(p, dtype=torch.float32))
        self.register_buffer('t', torch.tensor(t, dtype=torch.float32))
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))

        self.phi = nn.Tanh()
        self.m_gate = nn.Linear(input_dim, hidden_dim)
        self.n_gate = nn.Linear(input_dim, hidden_dim)
        self.h_init = nn.Linear(input_dim, hidden_dim)
        self.z_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.last_layer = nn.Linear(hidden_dim, output_dim)

        torch.nn.init.zeros_(self.last_layer.weight)
        torch.nn.init.zeros_(self.last_layer.bias)

    def background_flow(self, x, y, alpha):
        """Rotated freestream stream function"""
        return y * torch.cos(alpha) - x * torch.sin(alpha)

    def forward(self, x, y):
        inputs = torch.cat([x, y], dim=1)
        m = self.phi(self.m_gate(inputs))
        n = self.phi(self.n_gate(inputs))
        h = self.phi(self.h_init(inputs))
        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1.0 - z) * m + z * n
        raw = self.last_layer(h)

        # calculate baseline freestream
        psi_bg = self.background_flow(x, y, self.alpha)

        # learn perturbation from freestream
        psi_out = psi_bg + raw[:, 0:1]
        p_out = raw[:, 1:2]

        return psi_out, p_out

def get_velocity_pressure(model, x, y):
    """Retrieve the velocity components u,v and pressure p from the stream function"""
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    psi, p = model(x, y)

    u = torch.autograd.grad(psi, y, torch.ones_like(psi), create_graph=True)[0]
    v = -torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]

    return psi, u, v, p

def compute_pde_residuals(model, x, y):
    """
    Steady incompressible Navier-Stokes residuals.
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)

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


def compute_loss_terms(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out,
                       x_bnd, y_bnd, sdf_weights):
    pde_res = compute_pde_residuals(model, x_coloc, y_coloc)
    loss_pde = torch.mean(sdf_weights * pde_res)

    # Wall no-slip
    psi_b, u_b, v_b, _ = get_velocity_pressure(model, x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2 + psi_b ** 2)

    # Freestream (inlet far-field)
    _, u_in, v_in, _ = get_velocity_pressure(model, x_in, y_in)
    loss_inlet = torch.mean((u_in - 1.0) ** 2 + v_in ** 2)

    # Ceiling/floor slip conditions
    _, _, v_ceil, _ = get_velocity_pressure(model, x_ceil, y_ceil)
    _, _, v_floor, _ = get_velocity_pressure(model, x_floor, y_floor)
    loss_slip = torch.mean(v_ceil ** 2) + torch.mean(v_floor ** 2)

    # combine
    loss_fs = loss_inlet + loss_slip

    # Outlet (zero pressure)
    _, _, _, p_out = get_velocity_pressure(model, x_out, y_out)
    loss_out = torch.mean(p_out ** 2)

    return loss_pde, loss_wall, loss_fs, loss_out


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

    x_cand = torch.tensor(x_cand_raw[mask], dtype=torch.float32).view(-1, 1).to(device)
    y_cand = torch.tensor(y_cand_raw[mask], dtype=torch.float32).view(-1, 1).to(device)

    # Find the worst errors
    cand_res = compute_pde_residuals(model, x_cand, y_cand).detach().squeeze()
    add_idx = torch.argsort(cand_res, descending=True)[:n_new]

    model.train()
    return x_cand[add_idx].detach(), y_cand[add_idx].detach()


def train(m=0.0, p=0.0, t=0.12, alpha=0.0, Re=1000.0, num_boundary=400):
    c = 1.0

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"Training viscous NACA {tag}, Re={Re:.0f}")

    x_bnd, y_bnd, nx_bnd, ny_bnd, airfoil_poly, geom_data = generate_naca_polygon(num_boundary, m, p, t, c)

    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(1000)
    x_core, y_core = generate_collocation_points(6000, airfoil_poly)
    x_wall_band, y_wall_band = generate_near_wall_points(6, geom_data, airfoil_poly, Re=Re, c=c)
    x_wake, y_wake = generate_wake_points(3000, airfoil_poly)


    x_core = torch.cat([x_core, x_wall_band, x_wake], dim=0)
    y_core = torch.cat([y_core, y_wall_band, y_wake], dim=0)

    # distance-based weights for interior residuals
    sdf_weight_core = compute_sdf_weight(x_core, y_core, x_bnd, y_bnd)

    # empty RAR points initialisation
    x_rar = torch.empty(0, 1).to(device)
    y_rar = torch.empty(0, 1).to(device)
    sdf_weight_rar = torch.empty(0, 1).to(device)
    print(f"fixed distance-based weight: {sdf_weight_core.shape[0]} points")


    model = ViscousPINN(Re=Re, m=m, p=p, t=t, alpha=alpha).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9999)

    # initialise weights for learning rate annealing
    w_wall = 10.0
    w_fs = 10.0
    w_out = 1.0
    alpha_ema = 0.1

    epochs = 20000

    resample_iter = 1000
    resample_burnin = 2000
    resample_cutoff = 16000

    print("Starting Phase 1: Adam Optimisation...")
    for epoch in range(epochs + 1):
        x_coloc = torch.cat([x_core, x_rar], dim=0)
        y_coloc = torch.cat([y_core, y_rar], dim=0)
        weight_coloc = torch.cat([sdf_weight_core, sdf_weight_rar], dim=0)

        loss_pde, loss_wall, loss_fs, loss_out = compute_loss_terms(
            model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out,
            x_bnd, y_bnd, weight_coloc
        )

        # Gradient annealing algorithm
        if epoch % 10 == 0 and epoch > 0:
            # PDE gradients
            optimiser.zero_grad()
            loss_pde.backward(retain_graph=True)
            grad_pde = model.last_layer.weight.grad.clone()

            # wall gradients
            optimiser.zero_grad()
            loss_wall.backward(retain_graph=True)
            grad_wall = model.last_layer.weight.grad.clone()

            # loss balancing
            max_pde = torch.max(torch.abs(grad_pde))
            mean_wall = torch.mean(torch.abs(grad_wall))
            hat_w_wall = max_pde / (mean_wall + 1e-8)

            w_wall = (1.0 - alpha_ema) * w_wall + alpha_ema * hat_w_wall.item()

        optimiser.zero_grad()
        total_loss = loss_pde + (w_wall * loss_wall) + (w_fs * loss_fs) + (w_out * loss_out)
        total_loss.backward()
        optimiser.step()
        scheduler.step()

        # Residual Adaptive Refinement (RAR)
        if resample_burnin < epoch < resample_cutoff and epoch % resample_iter == 0:
            print(f"RAR Triggered at Epoch {epoch}")
            x_new, y_new = sample_points(model, airfoil_poly, n_new=1000)
            x_rar = torch.cat([x_rar, x_new], dim=0)
            y_rar = torch.cat([y_rar, y_new], dim=0)

            # Compute weights for the newly added RAR points
            sdf_weight_rar = compute_sdf_weight(x_rar, y_rar, x_bnd, y_bnd)

        if epoch % 500 == 0:
            print(
                f"Adam Epoch {epoch:5d} | Total: {total_loss.item():.6f}"
                f" | PDE: {loss_pde.item():.6f} | Wall: {loss_wall.item():.6f}"
                f" | w_wall: {w_wall:.2f} | w_fs: {w_fs:.2f} | w_wall: {w_out:.2f}"
            )

    print("\nStarting Phase 2: L-BFGS Optimization...")

    # L-BFGS strictly targets network weights, not the self-adaptive lambda
    lbfgs_optim = torch.optim.LBFGS(
        model.parameters(),
        lr=0.5,
        max_iter=5000,
        max_eval=6250,
        history_size=50,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe"
    )

    lbfgs_iter = 0

    def closure():
        nonlocal lbfgs_iter
        lbfgs_optim.zero_grad()

        # Use the final assembled collocation grid from Phase 1
        x_coloc = torch.cat([x_core, x_rar], dim=0)
        y_coloc = torch.cat([y_core, y_rar], dim=0)
        weight_coloc = torch.cat([sdf_weight_core, sdf_weight_rar], dim=0)

        loss_pde, loss_wall, loss_fs, loss_out = compute_loss_terms(
            model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out,
            x_bnd, y_bnd, weight_coloc
        )

        total_loss = loss_pde + (w_wall * loss_wall) + (w_fs * loss_fs) + (w_out * loss_out)
        total_loss.backward()

        lbfgs_iter += 1
        if lbfgs_iter % 100 == 0:
            print(f"L-BFGS Iter {lbfgs_iter:5d} | Total: {total_loss.item():.6f} | PDE: {loss_pde.item():.6f}")

        return total_loss

    lbfgs_optim.step(closure)
    print("Training Complete!")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/viscous_pinn_{tag}_Re{int(Re)}.pth')
    print(f"Saved: data/viscous_pinn_{tag}_Re{int(Re)}.pth")

    np.savez(f'data/coloc_points_{tag}_Re{int(Re)}.npz',
             x=x_coloc.detach().cpu().numpy().flatten(),
             y=y_coloc.detach().cpu().numpy().flatten(),
             sdf_weight=weight_coloc.detach().cpu().numpy().flatten(),
             n_protected=int(x_coloc.shape[0] * 0.5))

if __name__ == "__main__":
    train(m=0.0, p=0.0, t=0.12, Re=200)

    # train(m=0.02, p=0.4, t=0.12, Re=1000.0)