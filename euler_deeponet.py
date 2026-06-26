import torch
import torch.nn as nn
import math
import os
import warnings

# Suppress some compilation warnings for cleaner logs
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")

# Enable TF32 for speedups on A100 GPUs
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("TF32 Precision Enabled.")


# Geometry & Data Generation
def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return math.sqrt((c - mu_x) ** 2 + mu_y ** 2)


def generate_foil_boundary(num_points=1000, mu_x=-0.1, mu_y=0.0, c=1.0):
    R = get_cylinder_radius(mu_x, mu_y, c)
    # Generate points on GPU directly avoiding double ups
    theta = torch.linspace(0, 2 * math.pi * (1 - 1 / num_points), num_points, device=device)
    theta_c = theta.to(torch.complex64)

    z0 = complex(mu_x, mu_y)
    zeta = z0 + R * torch.exp(1j * theta_c)

    z = zeta + (c ** 2 / zeta)
    x, y = z.real.view(-1, 1), z.imag.view(-1, 1)

    dz_dzeta = 1.0 - (c ** 2 / zeta ** 2)
    dzeta_dtheta = 1j * R * torch.exp(1j * theta_c)
    dz_dtheta = dz_dzeta * dzeta_dtheta

    normal_complex = -1j * dz_dtheta
    nx, ny = normal_complex.real, normal_complex.imag

    mag = torch.sqrt(nx ** 2 + ny ** 2) + 1e-8
    nx, ny = (nx / mag).view(-1, 1), (ny / mag).view(-1, 1)

    return x.float(), y.float(), nx.float(), ny.float()


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0):
    Z = torch.complex(x, y)
    disc = torch.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = torch.where(torch.abs(zp) >= torch.abs(zm), zp, zm)

    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = complex(mu_x, mu_y)
    return torch.abs(zeta - zeta_0) > (R + 1e-5)


def generate_collocation_points(n_points=12000, ff_radius=6.0, mu_x=-0.1, mu_y=0.0, c=1.0):
    n_draw = int(n_points * 1.25)
    r = ff_radius * torch.sqrt(torch.rand(n_draw, device=device))
    theta = torch.rand(n_draw, device=device) * 2 * math.pi
    x_rand = r * torch.cos(theta)
    y_rand = r * torch.sin(theta)

    mask = is_exterior(x_rand, y_rand, mu_x, mu_y, c)

    x_ext = x_rand[mask][:n_points].view(-1, 1)
    y_ext = y_rand[mask][:n_points].view(-1, 1)
    return x_ext, y_ext


def generate_farfield(num_points=1000, radius=6.0):
    theta = torch.linspace(0, 2 * math.pi * (1 - 1 / num_points), num_points, device=device)
    x_f = (radius * torch.cos(theta)).view(-1, 1)
    y_f = (radius * torch.sin(theta)).view(-1, 1)
    return x_f, y_f

class StandardMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=5):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ModifiedMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=5):
        super().__init__()
        self.phi = nn.Tanh()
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
        self.branch_net = StandardMLP(2, hidden_dim, p * 3, num_layers=5)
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

        # Free-stream condition enforcement
        u_pred = 1.0 + u_pred

        return torch.stack([u_pred, v_pred, p_pred], dim=-1)


# Physics & Loss
def compute_pde_residuals(model, mu, xy):
    xy.requires_grad_(True)
    preds = model(mu, xy)

    u, v, p = preds[:, :, 0], preds[:, :, 1], preds[:, :, 2]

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
    u_ff_t = 1.0 - (Gamma_exp / (2 * math.pi)) * y_f / r2_ff
    v_ff_t = (Gamma_exp / (2 * math.pi)) * x_f / r2_ff
    p_ff_t = 0.5 - 0.5 * (u_ff_t ** 2 + v_ff_t ** 2)

    loss_ff = torch.mean((u_f - u_ff_t) ** 2 + (v_f - v_ff_t) ** 2 + (p_f - p_ff_t) ** 2)

    # Batched Global Circulation
    x_b, y_b = xy_bnd[:, :, 0], xy_bnd[:, :, 1]
    dx = torch.roll(x_b, shifts=-1, dims=1) - x_b
    dy = torch.roll(y_b, shifts=-1, dims=1) - y_b

    u_avg = 0.5 * (u_b + torch.roll(u_b, shifts=-1, dims=1))
    v_avg = 0.5 * (v_b + torch.roll(v_b, shifts=-1, dims=1))
    Gamma_pred = torch.sum(u_avg * dx + v_avg * dy, dim=1)

    loss_circ = 0.1 * torch.mean((Gamma_pred - Gamma_t) ** 2)

    return loss_pde + loss_slip + loss_ff + loss_circ


def generate_training_batch(B=256, N_coloc=2500, N_bnd=1000, N_ff=1000, c=1.0, alpha=0.0):
    mu_batch = torch.zeros(B, 2, device=device)
    xy_coloc_batch = torch.zeros(B, N_coloc, 2, device=device)
    xy_bnd_batch = torch.zeros(B, N_bnd, 2, device=device)
    normals_bnd_batch = torch.zeros(B, N_bnd, 2, device=device)
    xy_ff_batch = torch.zeros(B, N_ff, 2, device=device)
    Gamma_batch = torch.zeros(B, device=device)

    for i in range(B):
        # Uniform sampling for mu_x and mu_y
        mu_x = torch.empty(1).uniform_(-0.20, -0.02).item()
        mu_y = torch.empty(1).uniform_(0.0, 0.15).item()
        mu_batch[i, 0], mu_batch[i, 1] = mu_x, mu_y

        x_c, y_c = generate_collocation_points(N_coloc, mu_x=mu_x, mu_y=mu_y, c=c)
        xy_coloc_batch[i, :, 0], xy_coloc_batch[i, :, 1] = x_c.squeeze(), y_c.squeeze()

        x_b, y_b, nx, ny = generate_foil_boundary(N_bnd, mu_x, mu_y, c)
        xy_bnd_batch[i, :, 0], xy_bnd_batch[i, :, 1] = x_b.squeeze(), y_b.squeeze()
        normals_bnd_batch[i, :, 0], normals_bnd_batch[i, :, 1] = nx.squeeze(), ny.squeeze()

        x_f, y_f = generate_farfield(N_ff)
        xy_ff_batch[i, :, 0], xy_ff_batch[i, :, 1] = x_f.squeeze(), y_f.squeeze()

        R = get_cylinder_radius(mu_x, mu_y, c)
        z0_angle = torch.tensor(1.0 - complex(mu_x, mu_y)).angle().item()
        Gamma_batch[i] = 4 * math.pi * R * math.sin(alpha + z0_angle)

    return mu_batch, xy_coloc_batch, xy_bnd_batch, normals_bnd_batch, xy_ff_batch, Gamma_batch


def sample_points_rad(model, mu_batch, xy_coloc_batch, c=1.0, replace_frac=0.15, n_candidate_pool=20000,
                      ff_radius=6.0, protec_frac=0.5):
    """Residual-based Adaptive Distribution (RAD)"""
    model.eval()
    B = mu_batch.shape[0]
    N_total = xy_coloc_batch.shape[1]

    n_protected = int(N_total * protec_frac)
    n_replace = int(N_total * replace_frac)
    n_keep = (N_total - n_protected) - n_replace

    xy_new_batch = xy_coloc_batch.clone()

    for i in range(B):
        mu_x, mu_y = mu_batch[i, 0].item(), mu_batch[i, 1].item()

        xy_adapt = xy_coloc_batch[i:i + 1, n_protected:, :].clone().requires_grad_(True)
        mu_single = mu_batch[i:i + 1, :]
        current_res = compute_pde_residuals(model, mu_single, xy_adapt).detach().squeeze()

        n_draw = int(n_candidate_pool * 1.25)
        r_rand = ff_radius * torch.sqrt(torch.rand(n_draw, device=device))
        theta_rand = torch.rand(n_draw, device=device) * 2 * math.pi
        x_rand = r_rand * torch.cos(theta_rand)
        y_rand = r_rand * torch.sin(theta_rand)

        mask = is_exterior(x_rand, y_rand, mu_x, mu_y, c)

        x_cand = x_rand[mask][:n_candidate_pool].view(-1, 1)
        y_cand = y_rand[mask][:n_candidate_pool].view(-1, 1)
        xy_cand = torch.cat([x_cand, y_cand], dim=1).unsqueeze(0)

        xy_cand_g = xy_cand.clone().requires_grad_(True)
        cand_res = compute_pde_residuals(model, mu_single, xy_cand_g).detach().squeeze()

        keep_idx = torch.argsort(current_res)[:n_keep]

        # Convert residuals to a probability distribution, add small epsilon for safety
        probabilities = (cand_res + 1e-6) / torch.sum(cand_res + 1e-6)

        # Sample based on probability distribution without replacement
        add_idx = torch.multinomial(probabilities, n_replace, replacement=False)

        xy_protected = xy_coloc_batch[i, :n_protected, :]
        xy_kept = xy_coloc_batch[i, n_protected:, :][keep_idx]
        xy_added = xy_cand[0, add_idx, :]

        xy_new_batch[i] = torch.cat([xy_protected, xy_kept, xy_added], dim=0)

    model.train()
    return xy_new_batch.detach()


def train():
    B = 256

    mu_batch, xy_coloc_batch, xy_bnd_batch, normals_bnd_batch, xy_ff_batch, Gamma_batch = generate_training_batch(B=B)

    # validation data set
    print("Generating fixed held-out validation set...")
    val_batch = generate_training_batch(B=128)

    model = EulerDeepONet(hidden_dim=128, p=96).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 40000
    mu_resample_interval = 1000
    sample_interval = 300
    val_interval = 500

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimiser, T_0=mu_resample_interval, eta_min=1e-5)

    best_val_loss = float('inf')
    os.makedirs('data', exist_ok=True)

    print("Starting Adam Phase with Partial Resampling and RAD")
    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss = compute_loss(model, mu_batch, xy_coloc_batch, xy_bnd_batch, normals_bnd_batch, xy_ff_batch, Gamma_batch)
        loss.backward()
        optimiser.step()
        scheduler.step()

        if epoch % 500 == 0:
            current_lr = optimiser.param_groups[0]['lr']
            print(f"Epoch {epoch:5d} | Adam Loss: {loss.item():.6f} | LR: {current_lr:.2e}")

        if epoch % val_interval == 0:
            val_loss = compute_loss(model, *val_batch).item()
            print(f"Validation Loss: {val_loss:.6f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), 'data/euler_deeponet_best.pth')
                print(f"New best validation loss -- checkpoint saved.")

        if 0 < epoch < epochs:
            # Partial Resampling to avoid Adam shocks
            if epoch % mu_resample_interval == 0:
                print(f"Partially resampling 25% of airfoil geometries at epoch {epoch}...")
                n_replace = B // 4
                new_batch = generate_training_batch(B=n_replace)

                mu_batch = torch.cat([mu_batch[n_replace:], new_batch[0]], dim=0)
                xy_coloc_batch = torch.cat([xy_coloc_batch[n_replace:], new_batch[1]], dim=0)
                xy_bnd_batch = torch.cat([xy_bnd_batch[n_replace:], new_batch[2]], dim=0)
                normals_bnd_batch = torch.cat([normals_bnd_batch[n_replace:], new_batch[3]], dim=0)
                xy_ff_batch = torch.cat([xy_ff_batch[n_replace:], new_batch[4]], dim=0)
                Gamma_batch = torch.cat([Gamma_batch[n_replace:], new_batch[5]], dim=0)

            # Adaptive refinement via RAD
            elif epoch % sample_interval == 0:
                print(f"RAD: Distributing collocation points for current batch at epoch {epoch}...")
                xy_coloc_batch = sample_points_rad(model, mu_batch, xy_coloc_batch, c=1.0)

    final_val_loss = compute_loss(model, *val_batch).item()
    print(f"\nFinal Held-out Validation Loss: {final_val_loss:.6f}")
    print(f"Best Held-out Validation Loss seen during training: {best_val_loss:.6f}")

    torch.save(model.state_dict(), 'data/euler_deeponet.pth')
    print("Training complete and operator saved.")


if __name__ == "__main__":
    train()