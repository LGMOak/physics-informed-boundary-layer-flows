import torch
import torch.nn as nn
import numpy as np
import os
import warnings

# Suppress some compilation warnings for cleaner logs
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

# Enable TF32 for speedups on NVIDIA Ampere (A100) GPUs
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("TF32 Precision Enabled.")


# Geometry & Data Generation
def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x) ** 2 + mu_y ** 2)


def generate_foil_boundary(num_points=1000, mu_x=-0.1, mu_y=0.0, c=1.0):
    R = get_cylinder_radius(mu_x, mu_y, c)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    z0 = mu_x + 1j * mu_y
    zeta = z0 + R * np.exp(1j * theta)

    z = zeta + (c ** 2 / zeta)
    x, y = z.real, z.imag

    dz_dzeta = 1.0 - (c ** 2 / zeta ** 2)
    dzeta_dtheta = 1j * R * np.exp(1j * theta)
    dz_dtheta = dz_dzeta * dzeta_dtheta

    normal_complex = -1j * dz_dtheta
    nx = normal_complex.real
    ny = normal_complex.imag

    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-8
    nx, ny = nx / mag, ny / mag

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x), to_tensor(y), to_tensor(nx), to_tensor(ny)


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0):
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)
    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y
    return np.abs(zeta - zeta_0) > (R + 1e-5)


def generate_collocation_points(n_points=12000, ff_radius=6.0, mu_x=-0.1, mu_y=0.0, c=1.0):
    n_draw = int(n_points * 1.25)
    r = ff_radius * np.sqrt(np.random.uniform(0.0, 1.0, n_draw))
    theta = np.random.uniform(0, 2 * np.pi, n_draw)
    x_rand = r * np.cos(theta)
    y_rand = r * np.sin(theta)

    mask = is_exterior(x_rand, y_rand, mu_x, mu_y, c)
    x_ext = x_rand[mask][:n_points]
    y_ext = y_rand[mask][:n_points]

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_ext), to_tensor(y_ext)


def generate_farfield(num_points=1000, radius=6.0):
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x_f = radius * np.cos(theta)
    y_f = radius * np.sin(theta)

    x_f = torch.tensor(x_f, dtype=torch.float32).view(-1, 1).to(device)
    y_f = torch.tensor(y_f, dtype=torch.float32).view(-1, 1).to(device)
    return x_f, y_f


# Architecture
class ModifiedMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=6):
        super().__init__()
        self.phi = nn.GELU()
        self.u_gate = nn.Linear(input_dim, hidden_dim)
        self.v_gate = nn.Linear(input_dim, hidden_dim)
        self.h_init = nn.Linear(input_dim, hidden_dim)

        self.z_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.last_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        u = self.phi(self.u_gate(x))
        v = self.phi(self.v_gate(x))
        h = self.phi(self.h_init(x))
        for z_layer in self.z_layers:
            z = self.phi(z_layer(h))
            h = (1 - z) * u + z * v
        return self.last_layer(h)


class EulerDeepONet(nn.Module):
    def __init__(self, hidden_dim=128, p=128):
        super().__init__()
        self.p = p

        self.branch_net = ModifiedMLP(2, hidden_dim, p * 3, num_layers=5)
        self.trunk_net = ModifiedMLP(2, hidden_dim, p * 3, num_layers=5)
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, mu_branch, xy_trunk):
        B = mu_branch.shape[0]
        N = xy_trunk.shape[1]

        branch_out = self.branch_net(mu_branch)

        w_u = branch_out[:, :self.p]
        w_v = branch_out[:, self.p:2 * self.p]
        w_p = branch_out[:, 2 * self.p:]

        xy_flat = xy_trunk.reshape(-1, 2)
        trunk_out = self.trunk_net(xy_flat)
        trunk_out = trunk_out.reshape(B, N, 3 * self.p)

        t_u = trunk_out[:, :, :self.p]
        t_v = trunk_out[:, :, self.p:2 * self.p]
        t_p = trunk_out[:, :, 2 * self.p:]

        u_pred = torch.einsum('bp,bnp->bn', w_u, t_u) + self.bias[0]
        v_pred = torch.einsum('bp,bnp->bn', w_v, t_v) + self.bias[1]
        p_pred = torch.einsum('bp,bnp->bn', w_p, t_p) + self.bias[2]

        u_pred = 1.0 + u_pred

        return torch.stack([u_pred, v_pred, p_pred], dim=-1)


# Physics & Loss
def compute_pde_residuals(model, mu, xy):
    xy.requires_grad_(True)
    preds = model(mu, xy)

    u = preds[:, :, 0]
    v = preds[:, :, 1]
    p = preds[:, :, 2]

    def get_gradients(field, coords):
        return torch.autograd.grad(
            field, coords,
            grad_outputs=torch.ones_like(field),
            create_graph=True, retain_graph=True
        )[0]

    du_dxy = get_gradients(u, xy)
    u_x, u_y = du_dxy[:, :, 0], du_dxy[:, :, 1]

    dv_dxy = get_gradients(v, xy)
    v_x, v_y = dv_dxy[:, :, 0], dv_dxy[:, :, 1]

    dp_dxy = get_gradients(p, xy)
    p_x, p_y = dp_dxy[:, :, 0], dp_dxy[:, :, 1]

    continuity = u_x + v_y
    irrotational = v_x - u_y
    mom_x = u * u_x + v * u_y + p_x
    mom_y = u * v_x + v * v_y + p_y

    return continuity ** 2 + irrotational ** 2 + mom_x ** 2 + mom_y ** 2


def compute_loss(model, mu, xy_coloc, xy_bnd, normals_bnd, xy_ff, Gamma_t):
    loss_pde = torch.mean(compute_pde_residuals(model, mu, xy_coloc))

    preds_b = model(mu, xy_bnd)
    u_b, v_b = preds_b[:, :, 0], preds_b[:, :, 1]
    nx_b, ny_b = normals_bnd[:, :, 0], normals_bnd[:, :, 1]
    loss_slip = torch.mean((u_b * nx_b + v_b * ny_b) ** 2)

    preds_f = model(mu, xy_ff)
    u_f, v_f, p_f = preds_f[:, :, 0], preds_f[:, :, 1], preds_f[:, :, 2]

    x_f, y_f = xy_ff[:, :, 0], xy_ff[:, :, 1]
    r2_ff = x_f ** 2 + y_f ** 2 + 1e-8

    Gamma_exp = Gamma_t.unsqueeze(1)
    u_ff_t = 1.0 - (Gamma_exp / (2 * torch.pi)) * y_f / r2_ff
    v_ff_t = (Gamma_exp / (2 * torch.pi)) * x_f / r2_ff
    p_ff_t = 0.5 - 0.5 * (u_ff_t ** 2 + v_ff_t ** 2)

    loss_ff = torch.mean((u_f - u_ff_t) ** 2 + (v_f - v_ff_t) ** 2 + (p_f - p_ff_t) ** 2)

    # Batched Global Circulation (Kutta Condition)
    x_b, y_b = xy_bnd[:, :, 0], xy_bnd[:, :, 1]
    dx = torch.roll(x_b, shifts=-1, dims=1) - x_b
    dy = torch.roll(y_b, shifts=-1, dims=1) - y_b

    u_avg = 0.5 * (u_b + torch.roll(u_b, shifts=-1, dims=1))
    v_avg = 0.5 * (v_b + torch.roll(v_b, shifts=-1, dims=1))
    Gamma_pred = torch.sum(u_avg * dx + v_avg * dy, dim=1)

    loss_circ = 0.1 * torch.mean((Gamma_pred - Gamma_t) ** 2)

    return loss_pde + loss_slip + loss_ff + loss_circ


# Batched Adaptive Refinement
def sample_points_batched(model, mu_batch, xy_coloc_batch, c=1.0,
                          n_replace=1500, n_candidate_pool=20000,
                          ff_radius=6.0, protected_frac=0.5):
    model.eval()
    B = mu_batch.shape[0]
    N_total = xy_coloc_batch.shape[1]
    n_protected = int(N_total * protected_frac)
    n_keep = (N_total - n_protected) - n_replace

    xy_new_batch = xy_coloc_batch.clone()

    for i in range(B):
        mu_x, mu_y = mu_batch[i, 0].item(), mu_batch[i, 1].item()

        xy_adapt = xy_coloc_batch[i:i + 1, n_protected:, :].clone().requires_grad_(True)
        mu_single = mu_batch[i:i + 1, :]
        current_res = compute_pde_residuals(model, mu_single, xy_adapt).detach().squeeze()

        n_draw = int(n_candidate_pool * 1.25)
        r_rand = ff_radius * np.sqrt(np.random.uniform(0.0, 1.0, n_draw))
        theta_rand = np.random.uniform(0.0, 2 * np.pi, n_draw)
        x_rand = r_rand * np.cos(theta_rand)
        y_rand = r_rand * np.sin(theta_rand)
        mask = is_exterior(x_rand, y_rand, mu_x, mu_y, c)

        x_cand = torch.tensor(x_rand[mask][:n_candidate_pool], dtype=torch.float32).view(-1, 1).to(device)
        y_cand = torch.tensor(y_rand[mask][:n_candidate_pool], dtype=torch.float32).view(-1, 1).to(device)
        xy_cand = torch.cat([x_cand, y_cand], dim=1).unsqueeze(0)

        # residual tracking for candidates
        xy_cand_g = xy_cand.clone().requires_grad_(True)
        cand_res = compute_pde_residuals(model, mu_single, xy_cand_g).detach().squeeze()

        keep_idx = torch.argsort(current_res)[:n_keep]
        add_idx = torch.argsort(cand_res, descending=True)[:n_replace]

        xy_protected = xy_coloc_batch[i, :n_protected, :]
        xy_kept = xy_coloc_batch[i, n_protected:, :][keep_idx]
        xy_added = xy_cand[0, add_idx, :]

        xy_new_batch[i] = torch.cat([xy_protected, xy_kept, xy_added], dim=0)

    model.train()
    return xy_new_batch.detach()


def train():
    B = 32
    N_coloc = 10000
    N_bnd = 1000
    N_ff = 1000
    c = 1.0
    alpha = 0.0

    print(f"Generating dataset for {B} airfoils...")

    mu_batch = torch.zeros(B, 2).to(device)
    xy_coloc_batch = torch.zeros(B, N_coloc, 2).to(device)
    xy_bnd_batch = torch.zeros(B, N_bnd, 2).to(device)
    normals_bnd_batch = torch.zeros(B, N_bnd, 2).to(device)
    xy_ff_batch = torch.zeros(B, N_ff, 2).to(device)
    Gamma_batch = torch.zeros(B).to(device)

    for i in range(B):
        # Range bounded safely away from 0 to prevent gradient singularities
        mu_x = np.random.uniform(-0.20, -0.02)
        mu_y = np.random.uniform(0.0, 0.15)
        mu_batch[i, 0], mu_batch[i, 1] = mu_x, mu_y

        x_c, y_c = generate_collocation_points(N_coloc, mu_x=mu_x, mu_y=mu_y, c=c)
        xy_coloc_batch[i, :, 0], xy_coloc_batch[i, :, 1] = x_c.squeeze(), y_c.squeeze()

        x_b, y_b, nx, ny = generate_foil_boundary(N_bnd, mu_x, mu_y, c)
        xy_bnd_batch[i, :, 0], xy_bnd_batch[i, :, 1] = x_b.squeeze(), y_b.squeeze()
        normals_bnd_batch[i, :, 0], normals_bnd_batch[i, :, 1] = nx.squeeze(), ny.squeeze()

        x_f, y_f = generate_farfield(N_ff)
        xy_ff_batch[i, :, 0], xy_ff_batch[i, :, 1] = x_f.squeeze(), y_f.squeeze()

        R = get_cylinder_radius(mu_x, mu_y, c)
        z0 = mu_x + 1j * mu_y
        Gamma_batch[i] = 4 * np.pi * R * np.sin(alpha + np.angle(1.0 - z0))

    print("Dataset generated. Initialising DeepONet...")
    model = EulerDeepONet(hidden_dim=128, p=128).to(device)

    if device.type == "cuda":
        try:
            model = torch.compile(model)
            print("Model successfully compiled via Triton.")
        except Exception as e:
            print(f"Compilation skipped/failed: {e}")

    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 10000
    sample_start = 2000
    sample_interval = 2000

    print("Starting Adam Phase...")
    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss = compute_loss(model, mu_batch, xy_coloc_batch, xy_bnd_batch, normals_bnd_batch, xy_ff_batch, Gamma_batch)
        loss.backward()
        optimiser.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Adam Loss: {loss.item():.6f}")

        if sample_start <= epoch < epochs and epoch % sample_interval == 0:
            print(f"--> RAR: Resampling batched collocation points at epoch {epoch}...")
            xy_coloc_batch = sample_points_batched(model, mu_batch, xy_coloc_batch, c=c)

    print("Starting L-BFGS Phase...")
    optimiser_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=2000, line_search_fn="strong_wolfe")

    def closure():
        optimiser_lbfgs.zero_grad()
        loss = compute_loss(model, mu_batch, xy_coloc_batch, xy_bnd_batch, normals_bnd_batch, xy_ff_batch, Gamma_batch)
        loss.backward()
        return loss

    optimiser_lbfgs.step(closure)

    final_loss = compute_loss(model, mu_batch, xy_coloc_batch, xy_bnd_batch, normals_bnd_batch, xy_ff_batch,
                              Gamma_batch)
    print(f"L-BFGS Final Loss: {final_loss.item():.6f}")

    os.makedirs('data', exist_ok=True)

    state_dict = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
    torch.save(state_dict, 'data/euler_deeponet_a100.pth')

    print("Training complete and model saved.")


if __name__ == "__main__":
    train()