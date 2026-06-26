import torch
import torch.nn as nn
import numpy as np
import os
import re

device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if torch.xpu.is_available() else "cpu")
print(f"Training on: {device}")


def naca_camber_thickness(x, m, p, t):
    """
    Standard NACA 4-digit camber line yc(x), slope dyc/dx, and half-thickness yt(x).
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

    beta = np.linspace(0, np.pi, n_half)
    x = (1 - np.cos(beta)) / 2.0

    yc, dyc, yt = naca_camber_thickness(x, m, p, t)
    theta = np.arctan(dyc)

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
    inside = np.zeros(x.shape, dtype=bool)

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


def get_gamma_from_cp_file(cp_file):
    """
    Parses the target Lift Coefficient (CL) directly from the Cp reference file's
    header, then returns the correct mathematical Target Circulation (Gamma).
    """
    if not os.path.exists(cp_file):
        raise FileNotFoundError(
            f"Reference file '{cp_file}' not found.\n"
            f"Please run your shell script first to generate it:\n"
            f"  ./xfoil.sh {cp_file.split('_')[1][4:]} 0.0"
        )

    cl = 0.0
    with open(cp_file, 'r') as f:
        # Search the first 15 header lines for the CL value
        for _ in range(15):
            line = f.readline()
            if not line:
                break
            # Find CL = <value> pattern
            match = re.search(r'C[Ll]\s*=\s*([-+]?\d*\.\d+|\d+)', line, re.IGNORECASE)
            if match:
                cl = float(match.group(1))
                break

    # Kutta-Joukowski theorem: Cl = 2 * Gamma (since V_inf = 1, density = 1, chord = 1)
    gamma = 0.5 * cl
    return gamma


def generate_farfield(n_points=1000, radius=6):
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x), to_tensor(y)


def generate_collocation_points(n_points, boundary_xy, ff_radius=6.0,
                                near_body_frac=0.25, near_body_band=0.15):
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


class EulerPINN(nn.Module):
    # Restored to output_dim=3 to include pressure mapping!
    def __init__(self, gamma=0.0, input_dim=2, hidden_dim=64, output_dim=3, num_layers=5):
        super().__init__()
        self.register_buffer('gamma', torch.tensor(gamma, dtype=torch.float32))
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
    x.requires_grad_(True)
    y.requires_grad_(True)
    u, v, p = model(x, y)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x), grad(u, y)
    v_x, v_y = grad(v, x), grad(v, y)
    p_x, p_y = grad(p, x), grad(p, y)

    # Restored full Euler equations with 3 variables
    continuity = u_x + v_y
    irrotational = v_x - u_y
    mom_x = u * u_x + v * u_y + p_x
    mom_y = u * v_x + v * v_y + p_y

    return continuity ** 2 + irrotational ** 2 + mom_x ** 2 + mom_y ** 2


def compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t):
    loss_pde = torch.mean(compute_pde_residuals(model, x_coloc, y_coloc))

    u_b, v_b, _ = model(x_bnd, y_bnd)
    loss_slip = torch.mean((u_b * nx_bnd + v_b * ny_bnd) ** 2)

    u_f, v_f, p_f = model(x_ff, y_ff)
    r2_ff = x_ff ** 2 + y_ff ** 2 + 1e-8
    u_ff_t = 1.0 - (Gamma_t / (2 * torch.pi)) * y_ff / r2_ff
    v_ff_t = (Gamma_t / (2 * torch.pi)) * x_ff / r2_ff
    p_ff_t = 0.5 - 0.5 * (u_ff_t ** 2 + v_ff_t ** 2)
    loss_ff = torch.mean((u_f - u_ff_t) ** 2 + (v_f - v_ff_t) ** 2 + (p_f - p_ff_t) ** 2)

    dx = torch.roll(x_bnd, -1, 0) - x_bnd
    dy = torch.roll(y_bnd, -1, 0) - y_bnd
    u_avg = 0.5 * (u_b + torch.roll(u_b, -1, 0))
    v_avg = 0.5 * (v_b + torch.roll(v_b, -1, 0))
    Gamma_pred = torch.sum(u_avg * dx + v_avg * dy)

    loss_circ = (Gamma_pred - Gamma_t) ** 2 * 0.1

    return loss_pde + loss_slip + loss_ff + loss_circ


def sample_points(model, x_coloc, y_coloc, boundary_xy,
                  n_replace=1500, n_candidate_pool=20000, ff_radius=6.0,
                  protected_frac=0.5):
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


def train(m=0.02, p=0.4, t=0.12, num_boundary=400):
    c = 1.0
    alpha = 0.0

    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\n--- Training NACA {tag} ---")

    # Locate the target file generated by xfoil.sh
    cp_file = f"cp_naca{tag}_alpha{alpha:.1f}.txt"

    try:
        Gamma_analytical = get_gamma_from_cp_file(cp_file)
        print(f"  Successfully extracted target Gamma from '{cp_file}': {Gamma_analytical:.4f}")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("Skipping training for this profile until reference data is generated.\n")
        return

    x_bnd, y_bnd, nx_bnd, ny_bnd, boundary_xy = generate_naca_boundary(num_boundary, m, p, t, c)
    Gamma_t = torch.tensor(Gamma_analytical, dtype=torch.float32).to(device)

    x_ff, y_ff = generate_farfield(1000)
    x_coloc, y_coloc = generate_collocation_points(12000, boundary_xy)

    protected_frac = 0.5
    n_protected = int(x_coloc.shape[0] * protected_frac)

    model = EulerPINN(gamma=Gamma_analytical).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 3000
    sample_start = 1500
    sample_interval = 500

    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t)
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
        loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t)
        loss.backward()
        return loss

    optimiser_lbfgs.step(closure)

    final_loss = compute_loss(model, x_coloc, y_coloc, x_ff, y_ff, x_bnd, y_bnd, nx_bnd, ny_bnd, Gamma_t)
    print(f"L-BFGS Final Loss: {final_loss.item():.6f}")

    os.makedirs('data', exist_ok=True)
    torch.save(model.state_dict(), f'data/naca_pinn_{tag}.pth')
    print(f"Saved: data/naca_pinn_{tag}.pth")


if __name__ == "__main__":
    # Ensure you run the bash scripts first:
    #   ./xfoil.sh 0012 0.0
    #   ./xfoil.sh 2412 0.0

    train(m=0.0, p=0.0, t=0.12)  # NACA 0012
    train(m=0.02, p=0.4, t=0.12)  # NACA 2412