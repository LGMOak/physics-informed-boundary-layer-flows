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

def generate_collocation_points(n_points, airfoil_poly,
                                x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0, near_body_scale=0.25, wake_y_scale=0.65,
                                wake_x_center=1.5, wake_x_scale=2.0, oversample=3.0, max_rounds=25):
    """
    Monte-Carlo rejection collocation point sampling. Density decays smoothly with distance.

    Acceptance probability is max of two kernels
        - near surface kernel: exp(-dist_to_airfoil / near_body_scale)
        - wake kernel: exp(-|y| / wake_y_scale) * exp(-((x - wake_x_center)/wake_x_scale)^2)
    plus constant floor for background
    """
    floor_prob = 0.10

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
        wake_prob = (np.exp(-np.abs(y) / wake_y_scale) *
                     np.exp(-((x - wake_x_center) / wake_x_scale) ** 2))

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


def generate_outer_boundaries(n_points=1000, x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0):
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

def sample_re_log_uniform(n, Re_min, Re_max):
    log_min = np.log(Re_min)
    log_max = np.log(Re_max)

    log_re = torch.empty(n, 1).uniform_(log_min, log_max).to(device)
    return torch.exp(log_re)

class ViscousOperator(nn.Module):
    def __init__(self, Re_min=200, Re_max=2000, trunk_dim=128, branch_dim=64, p_dim=64, trunk_layers=6):
        super().__init__()
        self.phi = nn.Tanh()

        self.Re_min = Re_min
        self.Re_max = Re_max

        # trunk network (spatial x,y)
        self.m_gate = nn.Linear(2, trunk_dim)
        self.n_gate = nn.Linear(2, trunk_dim)
        self.h_init = nn.Linear(2, trunk_dim)
        self.z_layers = nn.ModuleList([nn.Linear(trunk_dim, trunk_dim) for _ in range(trunk_layers)])
        self.trunk_out = nn.Linear(trunk_dim, p_dim)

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

    def normalise_Re(self, Re):
        log_re = torch.log(Re)

        log_min = torch.log(torch.tensor(self.Re_min, dtype=torch.float32, device=Re.device))
        log_max = torch.log(torch.tensor(self.Re_max, dtype=torch.float32, device=Re.device))

        return 2.0 * (log_re - log_min) / (log_max - log_min) - 1.0

    def forward(self, Re, x, y):
        # Normalise Re
        Re_scaled = self.normalise_Re(Re)

        # Trunk pass
        inputs = torch.cat([x, y], dim=1)
        m = self.phi(self.m_gate(inputs))
        n = self.phi(self.n_gate(inputs))
        h = self.phi(self.h_init(inputs))
        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1.0 - z) * m + z * n
        t = self.trunk_out(h)

        # Branch pass
        b_u = self.branch_u(Re_scaled)
        b_v = self.branch_v(Re_scaled)
        b_p = self.branch_p(Re_scaled)

        raw_u = torch.sum(b_u * t, dim=1, keepdim=True) + self.bias_u
        raw_v = torch.sum(b_v * t, dim=1, keepdim=True) + self.bias_v
        raw_p = torch.sum(b_p * t, dim=1, keepdim=True) + self.bias_p

        u = 1.0 + raw_u
        v = 0.0 + raw_v
        p = 0.0 + raw_p

        return u, v, p


def compute_pde_residuals(model, Re, x, y):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)

    u, v, p = model(Re, x, y)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x), grad(u, y)
    v_x, v_y = grad(v, x), grad(v, y)
    p_x, p_y = grad(p, x), grad(p, y)

    u_xx, u_yy = grad(u_x, x), grad(u_y, y)
    v_xx, v_yy = grad(v_x, x), grad(v_y, y)

    # Use true Re for the physics equation
    inv_Re = 1.0 / Re

    continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)

    return continuity, mom_x, mom_y


def compute_loss(model, Re_coloc, x_coloc, y_coloc,
                 Re_in, x_in, y_in,
                 Re_slip, x_ceil, y_ceil, x_floor, y_floor,
                 Re_out, x_out, y_out,
                 Re_bnd, x_bnd, y_bnd):
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, Re_coloc, x_coloc, y_coloc)
    pointwise = res_cont ** 2 + res_mom_x ** 2 + res_mom_y ** 2

    # with torch.no_grad():
    #     # Calculate the raw target weights for this epoch
    #     target_weights = pointwise.detach() + 1e-6
    #     target_weights = target_weights / torch.mean(target_weights)
    #     weights = torch.clamp(target_weights, min=0.2, max=20.0)
    #
    #     w_max = torch.max(weights).item()
    #     w_min = torch.min(weights).item()

    loss_pde = torch.mean(pointwise)

    # Airfoil (No-Slip)
    u_b, v_b, _ = model(Re_bnd, x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2)

    # Inlet
    u_in, v_in, _ = model(Re_in, x_in, y_in)
    loss_inlet = torch.mean((u_in - 1.0) ** 2 + v_in ** 2)

    # Ceiling & Floor (Dirichlet Freestream)
    u_c, v_c, _ = model(Re_slip, x_ceil, y_ceil)
    u_f, v_f, _ = model(Re_slip, x_floor, y_floor)
    loss_slip = torch.mean((u_c - 1.0) ** 2 + v_c ** 2 + (u_f - 1.0) ** 2 + v_f ** 2)

    # Outlet (Neumann Velocity, Dirichlet Pressure)
    x_out = x_out.clone().requires_grad_(True)
    y_out = y_out.clone().requires_grad_(True)
    u_o, v_o, p_o = model(Re_out, x_out, y_out)

    u_o_x = torch.autograd.grad(u_o, x_out, torch.ones_like(u_o), create_graph=True)[0]
    v_o_x = torch.autograd.grad(v_o, x_out, torch.ones_like(v_o), create_graph=True)[0]
    loss_out = torch.mean(p_o ** 2 + u_o_x ** 2 + v_o_x ** 2)

    loss_bc = loss_wall + loss_inlet + loss_slip + loss_out
    total_loss = loss_pde + (10.0 * loss_bc)

    terms = {"PDE": loss_pde.item(), "Wall": loss_wall.item(),
             "Inlet": loss_inlet.item(), "Outlet": loss_out.item()}

    return total_loss, terms

def sample_re_lhs(n, Re_min, Re_max):
    log_min = np.log(Re_min)
    log_max = np.log(Re_max)

    # Create discrete bins
    bin_edges = torch.linspace(log_min, log_max, steps=n + 1, device=device)
    bin_widths = bin_edges[1:] - bin_edges[:-1]

    # Sample uniformly within each bin
    random_offsets = torch.rand(n, device=device) * bin_widths
    log_re = bin_edges[:-1] + random_offsets

    # Shuffle to randomise which spatial point gets which Re
    log_re = log_re[torch.randperm(n, device=device)].view(-1, 1)

    return torch.exp(log_re)

def train(m=0.0, p=0.0, t=0.12, Re_min=200, Re_max=2000):
    c = 1.0
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\nTraining PI-DeepONet NACA {tag}, Re range: [{Re_min:.0f}, {Re_max:.0f}]")

    # Generate static points
    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(2000, m, p, t, c)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(8000)
    x_coloc, y_coloc = generate_collocation_points(80000, airfoil_poly)

    model = ViscousOperator(Re_min=Re_min, Re_max=Re_max).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimiser, T_0=4000, T_mult=2, eta_min=1e-6)
    # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.9999)
    epochs = 60000
    loss_history = []

    for epoch in range(epochs + 1):
        if (epoch % 100) == 0:
            # Latin hypercube Reynolds sampling
            Re_coloc = sample_re_lhs(x_coloc.shape[0], Re_min, Re_max)
            Re_bnd = sample_re_lhs(x_bnd.shape[0], Re_min, Re_max)
            Re_in = sample_re_lhs(x_in.shape[0], Re_min, Re_max)
            Re_slip = sample_re_lhs(x_ceil.shape[0], Re_min, Re_max)
            Re_out = sample_re_lhs(x_out.shape[0], Re_min, Re_max)

        optimiser.zero_grad()

        loss, terms = compute_loss(
            model,
            Re_coloc, x_coloc, y_coloc,
            Re_in, x_in, y_in,
            Re_slip, x_ceil, y_ceil, x_floor, y_floor,
            Re_out, x_out, y_out,
            Re_bnd, x_bnd, y_bnd
        )

        loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 10 == 0:
            loss_history.append(loss.item())

        if epoch % 1000 == 0:
            current_lr = optimiser.param_groups[0]['lr']
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f} | LR: {current_lr:.2e} | "
                  f"PDE: {terms['PDE']:.5f} | Wall: {terms['Wall']:.5f}")
        if (epoch + 1) % 1000 == 0:
            current_lr = optimiser.param_groups[0]['lr']
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f} | LR: {current_lr:.2e} | "
                  f"PDE: {terms['PDE']:.5f} | Wall: {terms['Wall']:.5f}")

    print("\nEvaluating Final Operator Loss across Re spectrum...")
    model.eval()

    # Create a fixed set of Re values to test
    test_res = torch.linspace(Re_min, Re_max, steps=6).to(device)
    total_val_loss = 0.0
    weight_data = {}

    for val_re in test_res:
        Re_coloc_val = torch.full((x_coloc.shape[0], 1), val_re.item(), device=device)
        Re_bnd_val = torch.full((x_bnd.shape[0], 1), val_re.item(), device=device)
        Re_in_val = torch.full((x_in.shape[0], 1), val_re.item(), device=device)
        Re_slip_val = torch.full((x_ceil.shape[0], 1), val_re.item(), device=device)
        Re_out_val = torch.full((x_out.shape[0], 1), val_re.item(), device=device)

        val_loss, val_terms = compute_loss(
            model,
            Re_coloc_val, x_coloc, y_coloc,
            Re_in_val, x_in, y_in,
            Re_slip_val, x_ceil, y_ceil, x_floor, y_floor,
            Re_out_val, x_out, y_out,
            Re_bnd_val, x_bnd, y_bnd
        )
        print(f"Re = {val_re.item():4.0f} | Loss: {val_loss.item():.6f} | PDE: {val_terms['PDE']:.5f}")
        total_val_loss += val_loss.item()

        re_key = f"Re_{int(val_re.item())}"

    print(f"\nAverage Validation Loss across spectrum: {total_val_loss / len(test_res):.6f}")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/viscous_operator_{tag}_Re{int(Re_min)}_{int(Re_max)}.pth')

    np.savez(f'data/col oc_points_{tag}_Re{int(Re_min)}_{int(Re_max)}.npz',
             x=x_coloc.detach().cpu().numpy().flatten(),
             y=y_coloc.detach().cpu().numpy().flatten())

    np.savez(f'data/attention_weights_{tag}_Re{int(Re_min)}_{int(Re_max)}.npz', **weight_data)

    np.save('data/loss_history.npy', np.array(loss_history))

if __name__ == "__main__":
    train(m=0.0, p=0.0, t=0.12, Re_min=200, Re_max=2000)

    # train(m=0.02, p=0.4, t=0.12, Re=200.0)
