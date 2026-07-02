import torch
import torch.nn as nn
import numpy as np
import os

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

def generate_naca_boundary(num_points=600, m=0.0, p=0.0, t=0.12, c=1.0):
    """
    Closed boundary polyline plus outward normals from finite differences
    """
    n_half = num_points // 2

    beta = np.linspace(0, 2 * np.pi)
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

    tx = np.gradient(xb)
    ty = np.gradient(yb)
    nx, ny = ty, -tx
    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-8
    nx, ny = nx / mag, ny / mag

    to_tensor = lambda arr: torch.tensor(arr[:-1], dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(xb), to_tensor(yb), to_tensor(nx), to_tensor(ny), (xb, yb)

def is_exterior(x, y, boundary_xy):
    """
    Vectorised point-in-polygon via ray casting against boundary polyline.
    """
    xb, yb = boundary_xy

    x1, y1 = xb[:-1], yb[:-1]
    x2, y2 = xb[1:], yb[1:]

    xq = x[:, None]
    yq = y[:, None]

    cond = ((y1 <= yq) & (y2 > yq)) | ((y2 <= yq) & (y1 > yq))
    with np.errstate(divide='ignore', invalid='ignore'):
        x_int = x1 + (yq - y1) / (y2 - y1 + 1e-300) * (x2 - x1)
    crosses = cond & (xq < x_int)
    inside = (np.sum(crosses, axis=1) % 2) == 1

    return ~inside

def signed_distance(x, y, boundary_xy):
    """
    minimum distance from each query point to the
    boundary polyline (point-to-segment, vectorised), signed positive
    in the exterior (fluid domain) and negative inside the body.
    """
    xb, yb = boundary_xy
    x1, y1 = xb[:-1], yb[:-1]
    x2, y2 = xb[1:], yb[1:]

    xq = x[:, None]
    yq = y[:, None]

    ex, ey = x2 - x1, y2 - y1
    seg_len2 = ex ** 2 + ey ** 2 + 1e-30

    tproj = ((xq - x1) * ex + (yq - y1) * ey) / seg_len2
    tproj = np.clip(tproj, 0.0, 1.0)

    cx = x1 + tproj * ex
    cy = y1 + tproj * ey

    dist2 = (xq - cx) ** 2 + (yq - cy) ** 2
    dist = np.sqrt(np.min(dist2, axis=1))

    sign = np.where(is_exterior(x, y, boundary_xy), 1.0, -1.0)
    return sign * dist

def generate_farfield(n_points=10000, radius=6):
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x), to_tensor(y)

def generate_collocation_points(n_points, boundary_xy, ff_radius=6.0,
                                near_body_frac=0.4, near_body_band=0.05):
    xb, yb = boundary_xy
    n_bulk = int(n_points * (1 - near_body_frac))
    n_band = n_points - n_bulk

    n_draw = int(n_bulk * 1.5)
    r = ff_radius * np.sqrt(np.random.uniform(0.0, 1.0, n_draw))
    theta = np.random.uniform(0, 2 * np.pi, n_draw)
    x_rand = r * np.cos(theta)
    y_rand = r * np.sin(theta)
    mask = is_exterior(x_rand, y_rand, (xb, yb))
    x_bulk = x_rand[mask][:n_bulk]
    y_bulk = y_rand[mask][:n_bulk]

    tx = np.gradient(xb)
    ty = np.gradient(yb)
    nx, ny = ty, -tx
    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-8
    nx, ny = nx / mag, ny / mag

    idx = np.random.randint(0, len(xb), n_band)
    offsets = near_body_band * np.random.uniform(0.0, 1.0, n_band)
    x_band = xb[idx] + nx[idx] * offsets
    y_band = yb[idx] + ny[idx] * offsets
    band_mask = is_exterior(x_band, y_band, (xb, yb))
    x_band, y_band = x_band[band_mask], y_band[band_mask]

    x_all = np.concatenate([x_bulk, x_band])[:n_points]
    y_all = np.concatenate([y_bulk, y_band])[:n_points]

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_all), to_tensor(y_all)


class ViscousPINN(nn.Module):
    def __init__(self, Re, input_dim=2, hidden_dim=64, output_dim=3, num_layers=5):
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
        u_out = 1.0 + raw[:, 0:1]
        v_out = 0.0 + raw[:, 1:2]
        p_out = 0.0 + raw[:, 2:3]
        return u_out, v_out, p_out

def compute_pde_residuals(model, x, y):
    """
    Steady incompressible Navier-Stokes residuals.
    """
    x.requires_grad_(True)
    y.requires_grad_(True)
    u, v, p = model(x, y)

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

    continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)

    return continuity ** 2 + mom_x ** 2 + mom_y ** 2


def compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd):
    loss_pde = torch.mean(compute_pde_residuals(model, x_coloc, y_coloc))

    u_b, v_b, _ = model(x_bnd, y_bnd)
    loss_noslip = torch.mean(u_b ** 2 + v_b ** 2)

    u_f, v_f, p_f = model(x_ff, y_ff)
    loss_ff = torch.mean((u_f - 1.0) ** 2 + v_f ** 2 + p_f ** 2)

    return loss_pde + loss_noslip + loss_ff


def sample_points(model, x_coloc, y_coloc, boundary_xy, n_replace=1000, n_candidate_pool=20000,
                 ff_radius=6.0, protected_frac=0.5):
    """Residual Adaptive Refinement resampling points"""
    model.eval()
    n_total = x_coloc.shape[0]
    n_protected = int(n_total * protected_frac)

    x_adapt = x_coloc[n_protected:].clone().requires_grad_(True)
    y_adapt = y_coloc[n_protected:].clone().requires_grad_(True)
    current_res = compute_pde_residuals(model, x_adapt, y_adapt).detach().squeeze()

    n_draw = int(n_candidate_pool * 1.5)
    r_rand = ff_radius * np.sqrt(np.random.uniform(0.0, 1.0, n_draw))
    theta_rand = np.random.uniform(0.0, 2 * np.pi, n_draw)
    x_rand = r_rand * np.cos(theta_rand)
    y_rand = r_rand * np.sin(theta_rand)
    mask = is_exterior(x_rand, y_rand, boundary_xy)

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


def train(m=0.0, p=0.0, t=0.12, Re=1000.0, num_boundary=400):
    c = 1.0

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\nTraining viscous NACA {tag}, Re={Re:.0f}")

    x_bnd, y_bnd, nx_bnd, ny_bnd, boundary_xy = generate_naca_boundary(num_boundary, m, p, t, c)

    x_ff, y_ff = generate_farfield(1000)
    x_coloc, y_coloc = generate_collocation_points(12000, boundary_xy)

    protected_frac = 0.5

    model = ViscousPINN(Re=Re).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 3000
    sample_start = 1500
    sample_interval = 500

    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd)
        loss.backward()
        optimiser.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f}")

        if sample_start <= epoch < epochs and epoch % sample_interval == 0:
            x_coloc, y_coloc = sample_points(model, x_coloc, y_coloc, boundary_xy,
                                             n_replace=1000, protected_frac=protected_frac)

    print("Starting L-BFGS...")
    optimiser_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1000, line_search_fn="strong_wolfe")

    def closure():
        optimiser_lbfgs.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd)
        loss.backward()
        return loss

    optimiser_lbfgs.step(closure)

    final_loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd)
    print(f"L-BFGS Final Loss: {final_loss.item():.6f}")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/viscous_pinn_{tag}_Re{int(Re)}.pth')
    print(f"Saved: data/viscous_pinn_{tag}_Re{int(Re)}.pth")


if __name__ == "__main__":
    train(m=0.0, p=0.0, t=0.12, Re=1000.0)