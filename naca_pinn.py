import torch
import torch.nn as nn
import numpy as np
import os
import shapely
from shapely.geometry import Polygon
import torch.nn.functional as F
import pyvista as pv

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

USE_REJECTION_SAMPLING = True
X_MIN, X_MAX = -2.0, 5.0
Y_MIN, Y_MAX = -3.0, 3.0
NEAR_BODY_SCALE = 0.25
WAKE_Y_SCALE = 1.25
WAKE_X_CENTRE = 1.0
WAKE_X_SCALE = 2.5
FLOOR_PROB = 0.20
WALL_P_Weight = 5.0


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


def generate_collocation_points_rejection(n_points, airfoil_poly, x_min=X_MIN, x_max=X_MAX, y_min=Y_MIN, y_max=Y_MAX,
                                          near_body_scale=NEAR_BODY_SCALE, wake_y_scale=WAKE_Y_SCALE,
                                          wake_x_centre=WAKE_X_CENTRE, wake_x_scale=WAKE_X_SCALE,
                                          oversample=3.0, max_rounds=25):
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
        wake_prob = (np.exp(-np.abs(y) / wake_y_scale) * np.exp(-((x - wake_x_centre) / wake_x_scale) ** 2))
        combined_features = np.maximum(near_body_prob, wake_prob)
        accept_prob = np.maximum(combined_features, FLOOR_PROB)
        u = np.random.uniform(0, 1, n_draw)
        keep = (~inside_mask) & (u < accept_prob)
        accepted_x.append(x[keep])
        accepted_y.append(y[keep])
        n_have += keep.sum()
        rounds += 1
    x_all = np.concatenate(accepted_x)[:n_points]
    y_all = np.concatenate(accepted_y)[:n_points]
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_all), to_tensor(y_all)


def generate_collocation_points(n_points, airfoil_poly, use_rejection=USE_REJECTION_SAMPLING, **kwargs):
    return generate_collocation_points_rejection(n_points, airfoil_poly, **kwargs)


def generate_outer_boundaries(n_points=1000, x_min=X_MIN, x_max=X_MAX, y_min=Y_MIN, y_max=Y_MAX):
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


def load_wall_pressure_values(vtk_path, n_sensors=None, te_x=0.995, cluster=1.5):
    mesh = pv.read(vtk_path)
    pts = mesh.cell_centers().points[:, :2]
    p = np.asarray(mesh.cell_data['p']).reshape(-1, 1)

    pts = np.round(pts, 8)
    pts, ui = np.unique(pts, axis=0, return_index=True)
    p = p[ui]

    # 2. Universal Trailing Edge Mask
    base = (pts[:, 0] > 0.999) & (np.abs(pts[:, 1]) < 1e-3)
    pts, p = pts[~base], p[~base]

    if n_sensors is not None:
        top = pts[:, 1] >= 0
        surfaces = [(pts[top], p[top]), (pts[~top], p[~top])]

        le = np.argmin(np.sum(pts ** 2, axis=1))
        chosen_pts, chosen_p = [pts[le]], [p[le]]

        n_rem = n_sensors - 1
        counts = [n_rem - n_rem // 2, n_rem // 2]

        for (spts, sp), n in zip(surfaces, counts):
            u = np.linspace(0, 1, n + 1)[1:] ** cluster
            x_targets = te_x * 0.5 * (1 - np.cos(np.pi * u))
            for xt in x_targets:
                i = np.argmin(np.abs(spts[:, 0] - xt))
                chosen_pts.append(spts[i])
                chosen_p.append(sp[i])

        pts, p = np.array(chosen_pts), np.array(chosen_p)
        pts, ui = np.unique(pts, axis=0, return_index=True)
        p = p[ui]
    else:
        theta = np.arctan2(pts[:, 1], 0.5 - pts[:, 0])
        order = np.argsort(theta)
        pts, p = pts[order], p[order]

    x_cfd = torch.tensor(pts[:, 0:1], dtype=torch.float32, requires_grad=True).to(device)
    y_cfd = torch.tensor(pts[:, 1:2], dtype=torch.float32, requires_grad=True).to(device)
    p_cfd = torch.tensor(p, dtype=torch.float32).to(device)
    print(f"Loaded {len(p)} unique OpenFOAM points for pressure boundary condition.")
    return x_cfd, y_cfd, p_cfd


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
    continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)
    return continuity, mom_x, mom_y


def compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out, x_bnd, y_bnd,
                 p_wall_target=None, return_terms=False, use_dynamic_weights=None, fixed_weights=None):
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, x_coloc, y_coloc)
    loss_cont = F.huber_loss(res_cont, torch.zeros_like(res_cont), delta=1.0, reduction='none')
    loss_mom_x = F.huber_loss(res_mom_x, torch.zeros_like(res_mom_x), delta=1.0, reduction='none')
    loss_mom_y = F.huber_loss(res_mom_y, torch.zeros_like(res_mom_y), delta=1.0, reduction='none')

    w_min, w_max, w_mean = 1.0, 1.0, 1.0
    if fixed_weights is not None:
        coloc_weights = fixed_weights
        w_min = coloc_weights.min().item()
        w_max = coloc_weights.max().item()
        w_mean = coloc_weights.mean().item()
        loss_cont = torch.mean(coloc_weights * loss_cont)
        loss_mom_x = torch.mean(coloc_weights * loss_mom_x)
        loss_mom_y = torch.mean(coloc_weights * loss_mom_y)
    elif use_dynamic_weights:
        with torch.no_grad():
            r_mag = torch.sqrt(res_cont.detach() ** 2 + res_mom_x.detach() ** 2 + res_mom_y.detach() ** 2 + 1e-8)
            w_raw = r_mag / (torch.mean(r_mag) + 1e-8)
            coloc_weights = torch.clamp(w_raw, min=0.3, max=3.0)
            w_min = coloc_weights.min().item()
            w_max = coloc_weights.max().item()
            w_mean = coloc_weights.mean().item()
        loss_cont = torch.mean(coloc_weights * loss_cont)
        loss_mom_x = torch.mean(coloc_weights * loss_mom_x)
        loss_mom_y = torch.mean(coloc_weights * loss_mom_y)
    else:
        loss_cont = torch.mean(loss_cont)
        loss_mom_x = torch.mean(loss_mom_x)
        loss_mom_y = torch.mean(loss_mom_y)

    loss_pde = loss_cont + loss_mom_x + loss_mom_y
    u_b, v_b, p_b = model(x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2)

    # 3. Dynamic Weight Scaling
    if p_wall_target is not None:
        x_cfd, y_cfd, p_cfd_target = p_wall_target
        _, _, p_pred = model(x_cfd, y_cfd)
        loss_wall_p = torch.mean((p_pred - p_cfd_target) ** 2)
        n_pts = p_cfd_target.shape[0]
        current_p_weight = WALL_P_Weight if n_pts < 20 else WALL_P_Weight * (13.0 / n_pts)
    else:
        loss_wall_p = torch.tensor(0.0, device=device)
        current_p_weight = 0.0

    u_in, v_in, _ = model(x_in, y_in)
    loss_inlet = torch.mean((u_in - 1.0) ** 2 + v_in ** 2)
    u_c, v_c, _ = model(x_ceil, y_ceil)
    u_f, v_f, _ = model(x_floor, y_floor)
    loss_slip = torch.mean((u_c - 1.0) ** 2 + v_c ** 2 + (u_f - 1.0) ** 2 + v_f ** 2)
    x_out = x_out.clone().requires_grad_(True)
    y_out = y_out.clone().requires_grad_(True)
    u_o, v_o, p_o = model(x_out, y_out)
    u_o_x = torch.autograd.grad(u_o, x_out, torch.ones_like(u_o), create_graph=True)[0]
    v_o_x = torch.autograd.grad(v_o, x_out, torch.ones_like(v_o), create_graph=True)[0]
    loss_out = torch.mean(p_o ** 2 + u_o_x ** 2 + v_o_x ** 2)

    loss_bc = loss_wall + loss_inlet + loss_slip + loss_out
    total_loss = loss_pde + (5.0 * loss_bc) + (current_p_weight * loss_wall_p)

    if return_terms:
        terms = {
            "Cont": loss_cont.item(), "MomX": loss_mom_x.item(), "MomY": loss_mom_y.item(),
            "Wall": loss_wall.item(), "Inlet": loss_inlet.item(), "Outlet": loss_out.item(),
            "WallP": loss_wall_p.item() if p_wall_target is not None else 0.0,
            "w_min": w_min, "w_max": w_max, "w_mean": w_mean
        }
        return total_loss, terms
    return total_loss


def train(m=0.0, p=0.0, t=0.12, Re=200.0, sensors=None, use_rejection=USE_REJECTION_SAMPLING):
    c = 1.0

    seed = 101
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 1. Properly route Unsupervised vs Semi-Supervised
    if sensors == 0:
        sensor_tag = "unsupervised"
        p_wall_target = None
    else:
        sensor_tag = "full" if sensors is None else f"sparse_{sensors}"
        OPENFOAM_SURFACE = f"data/airfoil_{'3497' if m == 0.0 else '3715'}.vtk"
        p_wall_target = load_wall_pressure_values(OPENFOAM_SURFACE, n_sensors=sensors)

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    run_tag = f"{tag}_Re{int(Re)}_{sensor_tag}_coverage"
    print(f"\nTraining Viscous NACA {tag}, Re={Re:.0f}  | sensors={sensor_tag}")

    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(1000, m, p, t, c)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(4000)
    x_coloc, y_coloc = generate_collocation_points(55000, airfoil_poly, use_rejection=use_rejection)

    model = ViscousPINN(Re=Re, hidden_dim=128, num_layers=6).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=1500,
                                                           threshold=1e-4, min_lr=1e-6)

    best_loss, best_epoch, best_state = float('inf'), 0, None
    print("Phase 1: Adam...")
    for epoch in range(20001):
        optimiser.zero_grad()
        loss, terms = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out,
                                   y_out, x_bnd, y_bnd, p_wall_target=p_wall_target, return_terms=True,
                                   use_dynamic_weights=True)
        loss.backward()

        loss_val = loss.item()
        if loss_val < best_loss:
            best_loss, best_epoch = loss_val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        optimiser.step()
        scheduler.step(loss_val)
        if epoch % 1000 == 0:
            print(f"Epoch {epoch:5d} | Loss: {loss_val:.6f} | Best: {best_loss:.6f} @ {best_epoch}")

    print(f"Restoring best Adam checkpoint: loss {best_loss:.6f} at epoch {best_epoch} (final was {loss_val:.6f})")
    model.load_state_dict(best_state)

    print("\nPhase 2: L-BFGS...")
    model.eval()
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, x_coloc, y_coloc)
    with torch.no_grad():
        r_mag = torch.sqrt(res_cont.detach() ** 2 + res_mom_x.detach() ** 2 + res_mom_y.detach() ** 2 + 1e-8)
        frozen_weights = torch.clamp(r_mag / (torch.mean(r_mag) + 1e-8), min=0.3, max=3.0)
    model.train()

    def eval_frozen():
        return compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out,
                            x_bnd, y_bnd, p_wall_target=p_wall_target, fixed_weights=frozen_weights)

    loss_before = eval_frozen().item()
    pre_lbfgs_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        lbfgs_optim.zero_grad()
        loss = eval_frozen()
        loss.backward()
        return loss

    lbfgs_optim.step(closure)

    loss_after = eval_frozen().item()
    print(f"L-BFGS: {loss_before:.6f} -> {loss_after:.6f}")
    if not np.isfinite(loss_after) or loss_after > loss_before:
        print("L-BFGS made things worse; reverting to pre-L-BFGS weights.")
        model.load_state_dict(pre_lbfgs_state)

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/viscous_pinn_{run_tag}.pth')
    print("Training Complete!")


if __name__ == "__main__":
    # NACA 0012 Comparison
    train(m=0.0, p=0.0, t=0.12, Re=200.0, use_rejection=True, sensors=0)    # Unsupervised
    train(m=0.0, p=0.0, t=0.12, Re=200.0, use_rejection=True, sensors=15)   # Sparse
    train(m=0.0, p=0.0, t=0.12, Re=200.0, use_rejection=True, sensors=None) # Full

    # NACA 2412 Comparison
    train(m=0.02, p=0.4, t=0.12, Re=200.0, use_rejection=True, sensors=0)    # Unsupervised
    train(m=0.02, p=0.4, t=0.12, Re=200.0, use_rejection=True, sensors=15)   # Sparse
    train(m=0.02, p=0.4, t=0.12, Re=200.0, use_rejection=True, sensors=None) # Full