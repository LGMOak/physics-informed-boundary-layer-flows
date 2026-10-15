import torch
import torch.nn as nn
import numpy as np
import os
import shapely
from shapely.geometry import Polygon
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import itertools

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

Re = 200.0
m, p, t = 0.0, 0.0, 0.12
WALL_P_WEIGHT = 5.0
SHEAR_WEIGHT = 10.0

X_MIN, X_MAX = -2.0, 5.0
Y_MIN, Y_MAX = -3.0, 3.0
FLOOR_PROB = 0.20

# Training schedule defaults
SEED = 101
LR_FLOOR = 1e-5
N_COLOC_PER_ALPHA = 80000
PDE_ALPHA_STEP = 0.5
HELD_OUT = (-3.0, 3.0)
HELD_OUT_HALF_WIDTH = 0.75
RESIDUAL_WEIGHT_MIN, RESIDUAL_WEIGHT_MAX = 0.3, 3.0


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

    xb = np.concatenate([xu, xl[::-1][:-1]]) * c
    yb = np.concatenate([yu, yl[::-1][:-1]]) * c
    xb = np.append(xb, xb[0])
    yb = np.append(yb, yb[0])

    coords = np.column_stack((xb, yb))
    airfoil_poly = Polygon(coords)

    to_tensor = lambda arr: torch.tensor(arr[:-1], dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(xb), to_tensor(yb), airfoil_poly


def generate_collocation_points(n_points, airfoil_poly, alpha_rad=0.0,
                                x_min=X_MIN, x_max=X_MAX, y_min=Y_MIN, y_max=Y_MAX,
                                near_body_scale=0.25, wake_y_scale=1.25,
                                wake_x_center=1.0, wake_x_scale_down=2.5, wake_x_scale_up=2.5,
                                floor_prob=FLOOR_PROB, oversample=3.0, max_rounds=25):
    cos_a, sin_a = np.cos(alpha_rad), np.sin(alpha_rad)

    accepted_x, accepted_y = [], []
    n_have = 0
    rounds = 0

    while n_have < n_points and rounds < max_rounds:
        n_draw = int((n_points - n_have) * oversample) + 200
        x = np.random.uniform(x_min, x_max, n_draw)
        y = np.random.uniform(y_min, y_max, n_draw)
        pts = shapely.points(x, y)

        inside_mask = shapely.contains(airfoil_poly, pts)
        dist = shapely.distance(airfoil_poly, pts)
        near_body_prob = np.exp(-dist / near_body_scale)

        dx = x - wake_x_center
        d_wake = cos_a * dx + sin_a * y
        y_perp = -sin_a * dx + cos_a * y
        scale = np.where(d_wake >= 0, wake_x_scale_down, wake_x_scale_up)
        wake_prob = (np.exp(-np.abs(y_perp) / wake_y_scale) *
                     np.exp(-(d_wake / scale) ** 2))

        accept_prob = np.maximum(np.maximum(near_body_prob, wake_prob), floor_prob)

        u = np.random.uniform(0, 1, n_draw)
        keep = (~inside_mask) & (u < accept_prob)

        accepted_x.append(x[keep])
        accepted_y.append(y[keep])
        n_have += keep.sum()
        rounds += 1

    x_all = np.concatenate(accepted_x)[:n_points]
    y_all = np.concatenate(accepted_y)[:n_points]

    if len(x_all) < n_points:
        raise RuntimeError(f"Only collected {len(x_all)}/{n_points} points.")

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_all), to_tensor(y_all)


def generate_collocation_points_per_alpha(n_points_per_alpha, airfoil_poly, alphas_rad, **kwargs):
    alphas_np = alphas_rad.detach().cpu().numpy().flatten() if torch.is_tensor(alphas_rad) else np.asarray(
        alphas_rad).flatten()
    x_blocks, y_blocks, a_blocks = [], [], []
    for a in alphas_np:
        x_a, y_a = generate_collocation_points(n_points_per_alpha, airfoil_poly, alpha_rad=float(a), **kwargs)
        x_blocks.append(x_a)
        y_blocks.append(y_a)
        a_blocks.append(torch.full_like(x_a, float(a)))
    return torch.cat(a_blocks, dim=0), torch.cat(x_blocks, dim=0), torch.cat(y_blocks, dim=0)


def generate_outer_boundaries(n_points=1000, x_min=X_MIN, x_max=X_MAX, y_min=Y_MIN, y_max=Y_MAX):
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    x_len, y_len = x_max - x_min, y_max - y_min
    perimeter = 2 * (x_len + y_len)

    n_vert = int(n_points * y_len / perimeter)
    n_horiz = int(n_points * x_len / perimeter)

    x_in = np.full(n_vert, x_min)
    y_in = np.random.uniform(y_min, y_max, n_vert)
    x_out = np.full(n_vert, x_max)
    y_out = np.random.uniform(y_min, y_max, n_vert)

    x_ceil = np.random.uniform(x_min, x_max, n_horiz)
    y_ceil = np.full(n_horiz, y_max)
    x_floor = np.random.uniform(x_min, x_max, n_horiz)
    y_floor = np.full(n_horiz, y_min)

    return (to_tensor(x_in), to_tensor(y_in), to_tensor(x_ceil), to_tensor(y_ceil),
            to_tensor(x_floor), to_tensor(y_floor), to_tensor(x_out), to_tensor(y_out))


def tensor_product(spatial_x, spatial_y, param_array):
    N = spatial_x.shape[0]
    M = param_array.shape[0]
    x_flat = spatial_x.repeat(M, 1)
    y_flat = spatial_y.repeat(M, 1)
    p_flat = param_array.repeat_interleave(N, dim=0)
    return p_flat, x_flat, y_flat


def load_cfd_data(alphas_deg=[-6.0, -3.0, 0.0, 3.0, 6.0]):
    targets = {}
    xb, yb, _ = generate_naca_polygon(600)
    xb, yb = xb.cpu().numpy().ravel(), yb.cpu().numpy().ravel()
    x2, y2 = np.roll(xb, -1), np.roll(yb, -1)
    dx, dy = x2 - xb, y2 - yb
    ds = np.hypot(dx, dy)
    nx, ny = dy / ds, -dx / ds
    nx, ny = -nx, -ny
    xm, ym = 0.5 * (xb + x2), 0.5 * (yb + y2)

    # Only drop the blunt trailing edge flat face for general points
    keep = xm < 0.998
    xm, ym, nx, ny = xm[keep], ym[keep], nx[keep], ny[keep]

    # Create a separate mask for where shear is valid (drops LE stagnation and blunt TE)
    shear_valid = (xm >= 0.02) & (xm <= 0.99)

    for a_deg in alphas_deg:
        data = np.loadtxt(f"results/surface_alpha_{int(a_deg)}.csv", delimiter=",", skiprows=1)
        x_cfd, y_cfd, cp_cfd, tx_cfd, ty_cfd = data.T

        cp, tx, ty = np.zeros_like(xm), np.zeros_like(xm), np.zeros_like(xm)
        for is_top in [True, False]:
            m = (ym >= 0) if is_top else (ym < 0)
            m_cfd = (y_cfd >= 0) if is_top else (y_cfd < 0)

            order = np.argsort(x_cfd[m_cfd])
            cp[m] = np.interp(xm[m], x_cfd[m_cfd][order], cp_cfd[m_cfd][order])
            tx[m] = np.interp(xm[m], x_cfd[m_cfd][order], tx_cfd[m_cfd][order])
            ty[m] = np.interp(xm[m], x_cfd[m_cfd][order], ty_cfd[m_cfd][order])

        to_t = lambda arr: torch.tensor(arr, dtype=torch.float32, device=device).view(-1, 1)
        a_t = torch.full_like(to_t(xm), float(np.deg2rad(a_deg)))

        targets[a_deg] = (a_t, to_t(xm).requires_grad_(True), to_t(ym).requires_grad_(True),
                          to_t(nx), to_t(ny), to_t(cp), to_t(tx), to_t(ty),
                          torch.tensor(shear_valid, dtype=torch.bool, device=device).view(-1, 1))

    return targets


class ViscousOperator(nn.Module):
    def __init__(self, alpha_min_deg=-6.0, alpha_max_deg=6.0, Re=200.0,
                 trunk_dim=128, branch_dim=32, p_dim=128, trunk_layers=8):
        super().__init__()
        self.phi = nn.Tanh()
        self.Re = Re
        self.alpha_min = np.deg2rad(alpha_min_deg)
        self.alpha_max = np.deg2rad(alpha_max_deg)

        self.m_gate = nn.Linear(3, trunk_dim)
        self.n_gate = nn.Linear(3, trunk_dim)
        self.h_init = nn.Linear(3, trunk_dim)
        self.z_layers = nn.ModuleList([nn.Linear(trunk_dim, trunk_dim) for _ in range(trunk_layers)])

        self.trunk_out_u = nn.Linear(trunk_dim, p_dim)
        self.trunk_out_v = nn.Linear(trunk_dim, p_dim)
        self.trunk_out_p = nn.Linear(trunk_dim, p_dim)

        self.branch_u = self._build_branch(branch_dim, p_dim)
        self.branch_v = self._build_branch(branch_dim, p_dim)
        self.branch_p = self._build_branch(branch_dim, p_dim)

        self.bias_u = nn.Parameter(torch.zeros(1))
        self.bias_v = nn.Parameter(torch.zeros(1))
        self.bias_p = nn.Parameter(torch.zeros(1))

    def _build_branch(self, hidden_dim, out_dim):
        return nn.Sequential(
            nn.Linear(1, hidden_dim), self.phi,
            nn.Linear(hidden_dim, hidden_dim), self.phi,
            nn.Linear(hidden_dim, hidden_dim), self.phi,
            nn.Linear(hidden_dim, out_dim)
        )

    def normalise_alpha(self, alpha):
        return 2.0 * (alpha - self.alpha_min) / (self.alpha_max - self.alpha_min) - 1.0

    def forward(self, alpha, x, y):
        alpha_scaled = self.normalise_alpha(alpha)
        cos_neg_a = torch.cos(-alpha)
        sin_neg_a = torch.sin(-alpha)
        x_rot = x * cos_neg_a - y * sin_neg_a
        y_rot = x * sin_neg_a + y * cos_neg_a

        inputs = torch.cat([x_rot, y_rot, alpha_scaled], dim=1)
        m = self.phi(self.m_gate(inputs))
        n = self.phi(self.n_gate(inputs))
        h = self.phi(self.h_init(inputs))
        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1.0 - z) * m + z * n

        t_u = self.trunk_out_u(h)
        t_v = self.trunk_out_v(h)
        t_p = self.trunk_out_p(h)

        b_u = self.branch_u(alpha_scaled)
        b_v = self.branch_v(alpha_scaled)
        b_p = self.branch_p(alpha_scaled)

        raw_u = torch.sum(b_u * t_u, dim=1, keepdim=True) + self.bias_u
        raw_v = torch.sum(b_v * t_v, dim=1, keepdim=True) + self.bias_v
        raw_p = torch.sum(b_p * t_p, dim=1, keepdim=True) + self.bias_p

        cos_pos_a = torch.cos(alpha)
        sin_pos_a = torch.sin(alpha)
        u_unrot = raw_u * cos_pos_a - raw_v * sin_pos_a
        v_unrot = raw_u * sin_pos_a + raw_v * cos_pos_a

        u = torch.cos(alpha) + u_unrot
        v = torch.sin(alpha) + v_unrot
        p = 0.0 + raw_p

        return u, v, p


def compute_pde_residuals(model, alpha, x, y):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)

    u, v, p = model(alpha, x, y)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x), grad(u, y)
    v_x, v_y = grad(v, x), grad(v, y)
    p_x, p_y = grad(p, x), grad(p, y)
    u_xx, u_yy = grad(u_x, x), grad(u_y, y)
    v_xx, v_yy = grad(v_x, x), grad(v_y, y)

    inv_Re = 1.0 / model.Re
    continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)

    return continuity, mom_x, mom_y


def compute_loss(model, aoa_coloc, x_coloc, y_coloc,
                 alpha_in, x_in, y_in,
                 alpha_tb, x_tb, y_tb,
                 alpha_out, x_out, y_out,
                 alpha_bnd, x_bnd, y_bnd,
                 cfd_targets=None, fixed_weights=None):
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, aoa_coloc, x_coloc, y_coloc)

    if fixed_weights is not None:
        coloc_weights = fixed_weights
    else:
        with torch.no_grad():
            r_mag = torch.sqrt(res_cont.detach() ** 2 + res_mom_x.detach() ** 2 + res_mom_y.detach() ** 2 + 1e-8)
            w_raw = r_mag / (torch.mean(r_mag) + 1e-8)
            coloc_weights = torch.clamp(w_raw, min=RESIDUAL_WEIGHT_MIN, max=RESIDUAL_WEIGHT_MAX)

    loss_cont = F.huber_loss(res_cont, torch.zeros_like(res_cont), delta=1.0, reduction='none')
    loss_mom_x = F.huber_loss(res_mom_x, torch.zeros_like(res_mom_x), delta=1.0, reduction='none')
    loss_mom_y = F.huber_loss(res_mom_y, torch.zeros_like(res_mom_y), delta=1.0, reduction='none')
    loss_pde = torch.mean(coloc_weights * (loss_cont + loss_mom_x + loss_mom_y))

    u_b, v_b, _ = model(alpha_bnd, x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2)

    u_in, v_in, _ = model(alpha_in, x_in, y_in)
    loss_inlet = torch.mean((u_in - torch.cos(alpha_in)) ** 2 + (v_in - torch.sin(alpha_in)) ** 2)

    u_s, v_s, _ = model(alpha_tb, x_tb, y_tb)
    loss_horizon = torch.mean((u_s - torch.cos(alpha_tb)) ** 2 + (v_s - torch.sin(alpha_tb)) ** 2)

    x_out = x_out.clone().requires_grad_(True)
    y_out = y_out.clone().requires_grad_(True)
    u_o, v_o, p_o = model(alpha_out, x_out, y_out)
    u_o_x = torch.autograd.grad(u_o, x_out, torch.ones_like(u_o), create_graph=True)[0]
    v_o_x = torch.autograd.grad(v_o, x_out, torch.ones_like(v_o), create_graph=True)[0]
    loss_out = torch.mean(p_o ** 2 + u_o_x ** 2 + v_o_x ** 2)

    loss_data = torch.tensor(0.0, device=device)
    loss_shear = torch.tensor(0.0, device=device)

    if cfd_targets is not None:
        for a_tensor, x_c, y_c, nx, ny, cp_true, tx_true, ty_true, shear_mask in cfd_targets.values():
            u_pred, v_pred, p_pred = model(a_tensor, x_c, y_c)

            # Pressure is supervised across ALL points (including LE)
            loss_data += torch.mean((p_pred - 0.5 * cp_true) ** 2)

            # Compute shear predictions
            u_x = torch.autograd.grad(u_pred, x_c, torch.ones_like(u_pred), create_graph=True)[0]
            u_y = torch.autograd.grad(u_pred, y_c, torch.ones_like(u_pred), create_graph=True)[0]
            v_x = torch.autograd.grad(v_pred, x_c, torch.ones_like(v_pred), create_graph=True)[0]
            v_y = torch.autograd.grad(v_pred, y_c, torch.ones_like(v_pred), create_graph=True)[0]

            inv_Re = 1.0 / model.Re
            tx_pred = inv_Re * (2 * u_x * nx + (u_y + v_x) * ny)
            ty_pred = inv_Re * ((u_y + v_x) * nx + 2 * v_y * ny)

            tx_pred_masked = tx_pred[shear_mask]
            tx_true_masked = (0.5 * tx_true)[shear_mask]
            ty_pred_masked = ty_pred[shear_mask]
            ty_true_masked = (0.5 * ty_true)[shear_mask]

            loss_shear += torch.mean((tx_pred_masked - tx_true_masked) ** 2 + (ty_pred_masked - ty_true_masked) ** 2)

        loss_data = loss_data / len(cfd_targets)
        loss_shear = loss_shear / len(cfd_targets)

    loss_bc = loss_wall + loss_inlet + loss_horizon + loss_out
    total_loss = loss_pde + (5.0 * loss_bc) + (WALL_P_WEIGHT * loss_data) + (SHEAR_WEIGHT * loss_shear)

    terms = {"PDE": loss_pde.item(), "Wall": loss_wall.item(), "Data": loss_data.item(), "Shear": loss_shear.item()}
    return total_loss, terms


def train(m=0.0, p=0.0, t=0.12, Re=200.0, alpha_min_deg=-6.0, alpha_max_deg=6.0, init_ckpt=None, epochs=1500, lr=1e-3):
    c = 1.0
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\nTraining PI-DeepONet NACA {tag}, alpha range: [{alpha_min_deg:.0f}, {alpha_max_deg:.0f}]")

    grid_deg = np.arange(alpha_min_deg, alpha_max_deg + 1e-9, PDE_ALPHA_STEP)
    keep = np.ones_like(grid_deg, dtype=bool)
    for h in HELD_OUT:
        keep &= np.abs(grid_deg - h) >= HELD_OUT_HALF_WIDTH
    grid_deg = grid_deg[keep]
    alphas = torch.tensor(np.deg2rad(grid_deg), dtype=torch.float32).view(-1, 1).to(device)

    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(8000, m, p, t, c)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(30000)
    x_slip, y_slip = torch.cat([x_ceil, x_floor]), torch.cat([y_ceil, y_floor])

    a_coloc, x_coloc, y_coloc = generate_collocation_points_per_alpha(N_COLOC_PER_ALPHA, airfoil_poly, alphas)
    data_targets = load_cfd_data([-6.0, 0.0, 6.0])

    def create_loader(x, y, batch_size):
        dataset = TensorDataset(*tensor_product(x, y, alphas))
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    coloc_loader = DataLoader(TensorDataset(a_coloc, x_coloc, y_coloc), batch_size=50000, shuffle=True)
    bnd_loader = create_loader(x_bnd, y_bnd, batch_size=10000)
    inlet_loader = create_loader(x_in, y_in, batch_size=5000)
    slip_loader = create_loader(x_slip, y_slip, batch_size=5000)
    out_loader = create_loader(x_out, y_out, batch_size=5000)

    model = ViscousOperator(alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg, Re=Re).to(device)

    # Checkpoint loading block for warm-start
    if init_ckpt and os.path.exists(init_ckpt):
        model.load_state_dict(torch.load(init_ckpt, map_location=device))
        print(f"Warm-started from checkpoint: {init_ckpt}")

    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs, eta_min=LR_FLOOR)

    loss_history = []
    term_history = {'PDE': [], 'Wall': [], 'Data': [], 'Shear': []}

    best_loss, best_epoch, best_state = float('inf'), -1, None

    for epoch in range(epochs):
        bnd_iter = itertools.cycle(bnd_loader)
        inlet_iter = itertools.cycle(inlet_loader)
        slip_iter = itertools.cycle(slip_loader)
        out_iter = itertools.cycle(out_loader)

        epoch_loss = 0.0
        epoch_terms = {'PDE': 0.0, 'Wall': 0.0, 'Data': 0.0, 'Shear': 0.0}

        for a_c, x_c, y_c in coloc_loader:
            a_b, x_b, y_b = next(bnd_iter)
            a_i, x_i, y_i = next(inlet_iter)
            a_s, x_s, y_s = next(slip_iter)
            a_o, x_o, y_o = next(out_iter)

            optimiser.zero_grad()
            loss, terms = compute_loss(
                model, a_c, x_c, y_c, a_i, x_i, y_i, a_s, x_s, y_s,
                a_o, x_o, y_o, a_b, x_b, y_b, cfd_targets=data_targets
            )

            loss.backward()
            optimiser.step()
            epoch_loss += loss.item()
            for k in epoch_terms:
                epoch_terms[k] += terms[k]

        scheduler.step()
        n_batches = len(coloc_loader)
        loss_history.append(epoch_loss / n_batches)

        avg_loss_ep = epoch_loss / n_batches
        if avg_loss_ep < best_loss:
            best_loss, best_epoch = avg_loss_ep, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        for k in term_history:
            term_history[k].append(epoch_terms[k] / n_batches)

        if epoch % 10 == 0:
            current_lr = optimiser.param_groups[0]['lr']
            avg_loss = epoch_loss / n_batches
            print(f"Epoch {epoch:4d} | Avg Loss: {avg_loss:.6f} | LR: {current_lr:.2e} | "
                  f"PDE: {terms['PDE']:.5f} | Data: {terms['Data']:.5f} | Shear: {terms['Shear']:.5f}")

    os.makedirs('data', exist_ok=True)
    tag_name = tag + "_shear"
    torch.save(model.state_dict(), f'data/operator_last_{tag_name}.pth')
    model.load_state_dict(best_state)
    print(f"Restored best epoch {best_epoch} (avg loss {best_loss:.6f})")

    torch.save(model.state_dict(), f'data/operator_minibatch_{tag_name}.pth')
    np.save(f'data/loss_history_{tag_name}.npy', np.array(loss_history))
    np.savez(f'data/term_history_{tag_name}.npz', **{k: np.array(v) for k, v in term_history.items()})
    print("Training Complete. Model saved.")


if __name__ == "__main__":
    train(epochs=1000, lr=1e-3)
