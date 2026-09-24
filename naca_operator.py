import torch
import torch.nn as nn
import numpy as np
import os
import shapely
from shapely.geometry import Polygon
import torch.nn.functional as F
import pyvista as pv
from torch.utils.data import TensorDataset, DataLoader
import itertools

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

Re = 200.0
m, p, t = 0.0, 0.0, 0.12
WALL_P_WEIGHT = 5.0
RESIDUAL_WEIGHT_MIN, RESIDUAL_WEIGHT_MAX = 0.3, 3.0

VTK_FILES = {
    -6.0: "data/airfoil_alpha_-6_3112.vtk",
     0.0: "data/airfoil_alpha_0_3133.vtk",
     6.0: "data/airfoil_alpha_6_3093.vtk"
}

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
                                x_min=-5.0, x_max=8.0, y_min=-5.0, y_max=5.0,
                                near_body_scale=0.25, wake_y_scale=1.25,
                                wake_x_center=1.0, wake_x_scale_down=2.5, wake_x_scale_up=1.5,
                                floor_prob=0.15, oversample=3.0, max_rounds=25):
    """
    Monte-Carlo rejection collocation point sampling. Density decays smoothly with distance.

    Acceptance probability is max of two kernels
        - near surface kernel: exp(-dist_to_airfoil / near_body_scale)
        - wake kernel: exp(-|y_perp| / wake_y_scale) * exp(-(d_wake/scale)^2),
          scale = wake_x_scale_down downstream of wake_x_center, wake_x_scale_up upstream
    plus constant floor for background
    """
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
        raise RuntimeError(
            f"Only collected {len(x_all)}/{n_points} points after {max_rounds} rounds. "
            f"Raise oversample or max_rounds, or check floor_prob isn't too low."
        )

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_all), to_tensor(y_all)

def generate_collocation_points_per_alpha(n_points_per_alpha, airfoil_poly, alphas_rad,
                                          **kwargs):
    """
    Calls generate_collocation_points once per training alpha and
    concatenates the results, tagging each block with its alpha

    Returns (a_coloc, x_coloc, y_coloc), each shape (n_points_per_alpha * len(alphas_rad), 1).
    """
    alphas_np = alphas_rad.detach().cpu().numpy().flatten() if torch.is_tensor(alphas_rad) else np.asarray(alphas_rad).flatten()

    x_blocks, y_blocks, a_blocks = [], [], []
    for a in alphas_np:
        x_a, y_a = generate_collocation_points(n_points_per_alpha, airfoil_poly, alpha_rad=float(a), **kwargs)
        x_blocks.append(x_a)
        y_blocks.append(y_a)
        a_blocks.append(torch.full_like(x_a, float(a)))

    return torch.cat(a_blocks, dim=0), torch.cat(x_blocks, dim=0), torch.cat(y_blocks, dim=0)

def generate_outer_boundaries(n_points=1000, x_min=-5.0, x_max=8.0, y_min=-5.0, y_max=5.0):
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    x_len, y_len = x_max - x_min, y_max - y_min
    perimeter = 2 * (x_len + y_len)
    n_vert = int(n_points * y_len / perimeter)   # inlet + outlet each get this
    n_horiz = int(n_points * x_len / perimeter)  # ceil + floor each get this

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
    """N spatial points and M parameters, returns (N*M,1) tensors"""
    N = spatial_x.shape[0]
    M = param_array.shape[0]

    x_flat = spatial_x.repeat(M, 1)
    y_flat = spatial_y.repeat(M, 1)
    p_flat = param_array.repeat_interleave(N, dim=0)

    return p_flat, x_flat, y_flat


def load_wall_pressure_data(alpha_dict, n_sensors=None, tap_method='cosine'):
    cfd_targets = {}

    for alpha_deg, vtk_path in alpha_dict.items():
        if not os.path.exists(vtk_path):
            raise FileNotFoundError(f"Missing VTK file: {vtk_path}")

        mesh = pv.read(vtk_path)
        if 'p' not in mesh.point_data and 'p' in mesh.cell_data:
            mesh = mesh.cell_data_to_point_data()

        pts = mesh.points[:, :2]
        p_vals = np.asarray(mesh.point_data['p']).reshape(-1, 1)

        # Filter blunt TE base / numerical spikes
        clean_mask = (pts[:, 0] < 0.99)
        src_pts = pts[clean_mask]
        p_vals = p_vals[clean_mask]

        if n_sensors is not None:
            theta = np.arctan2(src_pts[:, 1], 0.5 - src_pts[:, 0])
            order = np.argsort(theta)
            src_pts, p_vals = src_pts[order], p_vals[order]

            if tap_method == 'linear':
                idx = np.linspace(0, len(p_vals) - 1, n_sensors, dtype=int)
                src_pts, p_vals = src_pts[idx], p_vals[idx]

            elif tap_method == 'cosine':
                top_mask = src_pts[:, 1] >= -1e-5
                bot_mask = src_pts[:, 1] < -1e-5
                top_pts, top_p = src_pts[top_mask], p_vals[top_mask]
                bot_pts, bot_p = src_pts[bot_mask], p_vals[bot_mask]

                n_top = n_sensors // 2
                n_bot = n_sensors - n_top

                beta_top = np.linspace(0, np.pi, n_top + 1)[1:]
                ideal_x_top = 0.5 * (1 - np.cos(beta_top))
                beta_bot = np.linspace(0, np.pi, n_bot + 1)[:-1]
                ideal_x_bot = 0.5 * (1 - np.cos(beta_bot))

                chosen_pts, chosen_p = [], []
                for x_target in ideal_x_top:
                    idx = np.argmin(np.abs(top_pts[:, 0] - x_target))
                    chosen_pts.append(top_pts[idx]); chosen_p.append(top_p[idx])
                for x_target in ideal_x_bot:
                    idx = np.argmin(np.abs(bot_pts[:, 0] - x_target))
                    chosen_pts.append(bot_pts[idx]); chosen_p.append(bot_p[idx])

                chosen_pts, chosen_p = np.array(chosen_pts), np.array(chosen_p)
                unique_pts, unique_idx = np.unique(chosen_pts, axis=0, return_index=True)
                src_pts, p_vals = unique_pts, chosen_p[unique_idx]
            else:
                raise ValueError(f"Unknown tap_method '{tap_method}', expected 'linear' or 'cosine'")

        x_clean, y_clean, p_clean = src_pts[:, 0:1], src_pts[:, 1:2], p_vals

        a_rad = np.deg2rad(alpha_deg)
        a_tensor = torch.full((len(x_clean), 1), a_rad, dtype=torch.float32).to(device)
        x_tensor = torch.tensor(x_clean, dtype=torch.float32, requires_grad=True).to(device)
        y_tensor = torch.tensor(y_clean, dtype=torch.float32, requires_grad=True).to(device)
        p_tensor = torch.tensor(p_clean, dtype=torch.float32).to(device)

        cfd_targets[a_rad] = (a_tensor, x_tensor, y_tensor, p_tensor)
        print(f"Loaded {len(p_clean)} clean CFD surface points for AoA = {alpha_deg:+.1f}°")

    return cfd_targets

class ViscousOperator(nn.Module):
    def __init__(self, alpha_min_deg=-6.0, alpha_max_deg=6.0, Re=200.0,
                 trunk_dim=128, branch_dim=32, p_dim=48, trunk_layers=8):
        super().__init__()
        self.phi = nn.Tanh()

        self.Re = Re
        self.alpha_min = np.deg2rad(alpha_min_deg)
        self.alpha_max = np.deg2rad(alpha_max_deg)

        # trunk network (spatial x,y)
        self.m_gate = nn.Linear(2, trunk_dim)
        self.n_gate = nn.Linear(2, trunk_dim)
        self.h_init = nn.Linear(2, trunk_dim)
        self.z_layers = nn.ModuleList([nn.Linear(trunk_dim, trunk_dim) for _ in range(trunk_layers)])

        # separate out u,v,p fields
        self.trunk_out_u = nn.Linear(trunk_dim, p_dim)
        self.trunk_out_v = nn.Linear(trunk_dim, p_dim)
        self.trunk_out_p = nn.Linear(trunk_dim, p_dim)

        # branch net (parameter Re)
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

        # input rotation
        cos_neg_a = torch.cos(-alpha)
        sin_neg_a = torch.sin(-alpha)
        x_rot = x * cos_neg_a - y * sin_neg_a
        y_rot = x * sin_neg_a + y * cos_neg_a

        # Trunk pass
        inputs = torch.cat([x_rot, y_rot], dim=1)
        m = self.phi(self.m_gate(inputs))
        n = self.phi(self.n_gate(inputs))
        h = self.phi(self.h_init(inputs))
        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1.0 - z) * m + z * n

        t_u = self.trunk_out_u(h)
        t_v = self.trunk_out_v(h)
        t_p = self.trunk_out_p(h)

        # Branch pass
        b_u = self.branch_u(alpha_scaled)
        b_v = self.branch_v(alpha_scaled)
        b_p = self.branch_p(alpha_scaled)

        raw_u = torch.sum(b_u * t_u, dim=1, keepdim=True) + self.bias_u
        raw_v = torch.sum(b_v * t_v, dim=1, keepdim=True) + self.bias_v
        raw_p = torch.sum(b_p * t_p, dim=1, keepdim=True) + self.bias_p

        # undo rotation
        cos_pos_a = torch.cos(alpha)
        sin_pos_a = torch.sin(alpha)
        u_unrot = raw_u * cos_pos_a - raw_v * sin_pos_a
        v_unrot = raw_u * sin_pos_a + raw_v * cos_pos_a

        # Background freestream reference frame changes
        u_inf = torch.cos(alpha)
        v_inf = torch.sin(alpha)

        u = u_inf + u_unrot
        v = v_inf + v_unrot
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

    # Use true Re for the physics equation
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

    # 2. Wall (No-Slip)
    u_b, v_b, _ = model(alpha_bnd, x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2)

    # 3. Outer Boundaries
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

    # 4. Exact CFD Surface Data Loss
    loss_data = torch.tensor(0.0, device=device)
    if cfd_targets is not None:
        for a_tensor, x_c, y_c, p_true in cfd_targets.values():
            _, _, p_pred = model(a_tensor, x_c, y_c)
            loss_data += torch.mean((p_pred - p_true) ** 2)
        loss_data = loss_data / len(cfd_targets)

    loss_bc = loss_wall + loss_inlet + loss_horizon + loss_out
    total_loss = loss_pde + (10.0 * loss_bc) + (WALL_P_WEIGHT * loss_data)

    terms = {"PDE": loss_pde.item(), "Wall": loss_wall.item(), "Data": loss_data.item()}
    return total_loss, terms

def train(m=0.0, p=0.0, t=0.12, Re=200.0, alpha_min_deg=-6.0, alpha_max_deg=6.0):
    c = 1.0
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\nTraining PI-DeepONet NACA {tag}, alpha range: [{alpha_min_deg:.0f}, {alpha_max_deg:.0f}]")

    # parameter sweep
    alphas = torch.linspace(np.deg2rad(alpha_min_deg), np.deg2rad(alpha_max_deg), 50).view(-1, 1).to(device)

    # Generate static points
    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(5000, m, p, t, c)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(15000)
    x_slip, y_slip = torch.cat([x_ceil, x_floor]), torch.cat([y_ceil, y_floor])

    a_coloc, x_coloc, y_coloc = generate_collocation_points_per_alpha(60000, airfoil_poly, alphas)

    data_targets = load_wall_pressure_data(VTK_FILES)

    def create_loader(x, y, batch_size):
        dataset = TensorDataset(*tensor_product(x, y, alphas))
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    coloc_loader = DataLoader(TensorDataset(a_coloc, x_coloc, y_coloc), batch_size=50000, shuffle=True)
    bnd_loader = create_loader(x_bnd, y_bnd, batch_size=5000)
    inlet_loader = create_loader(x_in, y_in, batch_size=5000)
    slip_loader = create_loader(x_slip, y_slip, batch_size=5000)
    out_loader = create_loader(x_out, y_out, batch_size=5000)

    model = ViscousOperator(alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg, Re=Re).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    epochs = 500

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs, eta_min=1e-6)
    loss_history = []
    term_history = {'PDE': [], 'Wall': [], 'Data': []}

    for epoch in range(epochs):
        bnd_iter = itertools.cycle(bnd_loader)
        inlet_iter = itertools.cycle(inlet_loader)
        slip_iter = itertools.cycle(slip_loader)
        out_iter = itertools.cycle(out_loader)

        epoch_loss = 0.0
        epoch_terms = {'PDE': 0.0, 'Wall': 0.0, 'Data': 0.0}

        for a_c, x_c, y_c in coloc_loader:
            a_b, x_b, y_b = next(bnd_iter)
            a_i, x_i, y_i = next(inlet_iter)
            a_s, x_s, y_s = next(slip_iter)
            a_o, x_o, y_o = next(out_iter)

            optimiser.zero_grad()
            loss, terms = compute_loss(
                model,
                a_c, x_c, y_c,
                a_i, x_i, y_i,
                a_s, x_s, y_s,
                a_o, x_o, y_o,
                a_b, x_b, y_b,
                cfd_targets=data_targets
            )

            loss.backward()
            optimiser.step()
            epoch_loss += loss.item()
            for k in epoch_terms:
                epoch_terms[k] += terms[k]

        scheduler.step()
        n_batches = len(coloc_loader)
        loss_history.append(epoch_loss / n_batches)

        for k in term_history:
            term_history[k].append(epoch_terms[k] / n_batches)

        if epoch % 10 == 0:
            current_lr = optimiser.param_groups[0]['lr']
            avg_loss = epoch_loss / n_batches
            print(f"Epoch {epoch:4d} | Avg Loss: {avg_loss:.6f} | LR: {current_lr:.2e} | "
                  f"PDE: {terms['PDE']:.5f} | Data: {terms['Data']:.5f} ")

    print("\nPhase 2: L-BFGS...")

    LBFGS_N = 200_000
    perm = torch.randperm(a_coloc.shape[0], device=device)[:LBFGS_N]
    a_fix, x_fix, y_fix = a_coloc[perm], x_coloc[perm], y_coloc[perm]

    # Wall/inlet/slip/outlet losses are first-order at most (cheap) -- use
    # the full static sets rather than subsampling those too.
    a_b_full, x_b_full, y_b_full = tensor_product(x_bnd, y_bnd, alphas)
    a_i_full, x_i_full, y_i_full = tensor_product(x_in, y_in, alphas)
    a_s_full, x_s_full, y_s_full = tensor_product(x_slip, y_slip, alphas)
    a_o_full, x_o_full, y_o_full = tensor_product(x_out, y_out, alphas)

    model.eval()
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, a_fix, x_fix, y_fix)
    with torch.no_grad():
        r_mag = torch.sqrt(res_cont.detach() ** 2 + res_mom_x.detach() ** 2 + res_mom_y.detach() ** 2 + 1e-8)
        frozen_weights = torch.clamp(r_mag / (torch.mean(r_mag) + 1e-8),
                                     min=RESIDUAL_WEIGHT_MIN, max=RESIDUAL_WEIGHT_MAX)
    model.train()

    print(f"L-BFGS frozen weight snapshot: min={frozen_weights.min().item():.2f} "
          f"max={frozen_weights.max().item():.2f} mean={frozen_weights.mean().item():.2f}")

    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=100,
                                    line_search_fn="strong_wolfe")

    def closure():
        lbfgs_optim.zero_grad()
        loss, _ = compute_loss(
            model, a_fix, x_fix, y_fix,
            a_i_full, x_i_full, y_i_full,
            a_s_full, x_s_full, y_s_full,
            a_o_full, x_o_full, y_o_full,
            a_b_full, x_b_full, y_b_full,
            cfd_targets=data_targets, fixed_weights=frozen_weights
        )
        loss.backward()
        closure.n_calls += 1
        return loss

    closure.n_calls = 0
    lbfgs_optim.step(closure)
    print(f"LBFGS closure evaluations: {closure.n_calls}")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/operator_minibatch_{tag}.pth')
    np.save(f'data/loss_history_{tag}.npy', np.array(loss_history))
    np.savez(f'data/term_history_{tag}.npz', **{k: np.array(v) for k, v in term_history.items()})

    print("Training Complete. Model saved.")


if __name__ == "__main__":

    train(m=0.0, p=0.0, t=0.12, Re=200.0, alpha_min_deg=-6.0, alpha_max_deg=6.0)