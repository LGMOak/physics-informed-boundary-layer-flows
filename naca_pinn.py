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

def generate_collocation_points(n_points, airfoil_poly, x_min=-1.5, x_max=5.0, y_min=-1.5, y_max=1.5):
    n_draw = int(n_points * 1.5)
    x = np.random.uniform(x_min, x_max, n_draw)
    y = np.random.uniform(y_min, y_max, n_draw)
    pts = shapely.points(x, y)
    mask = ~shapely.contains(airfoil_poly, pts)
    x_val, y_val = x[mask][:n_points], y[mask][:n_points]

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32).view(-1, 1).to(device)
    return to_tensor(x_val), to_tensor(y_val)

def generate_outer_boundaries(n_points=1000, x_min=-1.5, x_max=5.0, y_min=-1.5, y_max=1.5):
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

    # Navier-Stokes
    continuity = u_x + v_y
    mom_x = u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)
    mom_y = u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)

    return continuity, mom_x, mom_y


def compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out, x_bnd, y_bnd,
                 return_terms=False):
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, x_coloc, y_coloc)
    loss_cont = torch.mean(res_cont ** 2)
    loss_mom_x = torch.mean(res_mom_x ** 2)
    loss_mom_y = torch.mean(res_mom_y ** 2)
    loss_pde = loss_cont + loss_mom_x + loss_mom_y

    # Airfoil (No-Slip)
    u_b, v_b, _ = model(x_bnd, y_bnd)
    loss_wall = torch.mean(u_b ** 2 + v_b ** 2)

    # Inlet
    u_in, v_in, _ = model(x_in, y_in)
    loss_inlet = torch.mean((u_in - 1.0) ** 2 + v_in ** 2)

    # Ceiling & Floor (Dirichlet Freestream)
    u_c, v_c, _ = model(x_ceil, y_ceil)
    u_f, v_f, _ = model(x_floor, y_floor)
    loss_slip = torch.mean((u_c - 1.0) ** 2 + v_c ** 2 + (u_f - 1.0) ** 2 + v_f ** 2)

    # Outlet (Neumann Velocity, Dirichlet Pressure)
    x_out = x_out.clone().requires_grad_(True)
    y_out = y_out.clone().requires_grad_(True)
    u_o, v_o, p_o = model(x_out, y_out)

    u_o_x = torch.autograd.grad(u_o, x_out, torch.ones_like(u_o), create_graph=True)[0]
    v_o_x = torch.autograd.grad(v_o, x_out, torch.ones_like(v_o), create_graph=True)[0]
    loss_out = torch.mean(p_o ** 2 + u_o_x ** 2 + v_o_x ** 2)

    loss_bc = loss_wall + loss_inlet + loss_slip + loss_out
    total_loss = loss_pde + (10.0 * loss_bc)

    if return_terms:
        terms = {"Cont": loss_cont.item(), "MomX": loss_mom_x.item(), "MomY": loss_mom_y.item(),
                 "Wall": loss_wall.item(), "Inlet": loss_inlet.item(), "Outlet": loss_out.item()}
        return total_loss, terms

    return total_loss

def sample_points(model, x_coloc, y_coloc, airfoil_poly, n_add=500, n_candidate_pool=10000):
    """
    Probabilistic point sampling based on residual
    """
    model.eval()

    # Generate a large random candidate pool
    x_cand, y_cand = generate_collocation_points(n_candidate_pool, airfoil_poly)

    # Evaluate residuals on the candidate pool
    res_cont, res_mom_x, res_mom_y = compute_pde_residuals(model, x_cand, y_cand)
    res = (res_cont ** 2 + res_mom_x ** 2 + res_mom_y ** 2).detach().squeeze()

    probs = res / (res.sum() + 1e-9)
    add_idx = torch.multinomial(probs, n_add, replacement=False)

    # Append to existing collocation tensors
    x_new = torch.cat([x_coloc, x_cand[add_idx]], dim=0)
    y_new = torch.cat([y_coloc, y_cand[add_idx]], dim=0)

    model.train()
    return x_new, y_new



def train(m=0.0, p=0.0, t=0.12, Re=200.0, init_state=None, epochs=20000, n_coloc=30000, save=True):
    c = 1.0
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    print(f"\nTraining Viscous NACA {tag}, Re={Re:.0f}, n_coloc={n_coloc}")

    # Generate static points
    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(1000, m, p, t, c)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(4000)
    x_coloc, y_coloc = generate_collocation_points(n_coloc, airfoil_poly)

    model = ViscousPINN(Re=Re, hidden_dim=128, num_layers=6).to(device)

    if init_state is not None:
        model.load_state_dict(init_state)
        # Re buffer must reflect this stage Re
        model.Re = torch.tensor(Re, dtype=torch.float32, device=device)

    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='min', factor=0.5, patience=1500, threshold=1e-4, min_lr=1e-7
    )

    rad_start_epoch = 10000
    rad_interval = 1000
    n_add_per_rad = 1000
    rad_stop_epoch = 16000

    print("Phase 1: Adam...")
    for epoch in range(epochs + 1):
        optimiser.zero_grad()
        loss, terms = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out,
                                    y_out, x_bnd, y_bnd, return_terms=True)
        loss.backward()
        optimiser.step()
        scheduler.step(loss.item())

        if epoch % 500 == 0:
            current_lr = optimiser.param_groups[0]['lr']
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f} | LR: {current_lr:.2e} | "
                  f"Cont: {terms['Cont']:.5f} | MomX: {terms['MomX']:.5f} | MomY: {terms['MomY']:.5f} | "
                  f"Wall: {terms['Wall']:.5f} | Inlet: {terms['Inlet']:.5f} | Outlet: {terms['Outlet']:.5f}")

        if rad_start_epoch <= epoch <= rad_stop_epoch and epoch % rad_interval == 0:
            x_coloc, y_coloc = sample_points(
                model, x_coloc, y_coloc, airfoil_poly,
                n_add=n_add_per_rad,
                n_candidate_pool=25000
            )
            print(f"RAD Added {n_add_per_rad} high-error points. New dataset size: {x_coloc.shape[0]}")

    print("\nPhase 2: L-BFGS...")
    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=1000, line_search_fn="strong_wolfe")

    def closure():
        lbfgs_optim.zero_grad()
        loss = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out, x_bnd,
                            y_bnd)
        loss.backward()
        closure.n_calls += 1
        return loss

    closure.n_calls = 0
    lbfgs_optim.step(closure)
    print(f"LBFGS closure evaluations: {closure.n_calls}")

    final_loss, final_terms = compute_loss(model, x_coloc, y_coloc, x_in, y_in, x_ceil, y_ceil, x_floor, y_floor,
                                            x_out, y_out, x_bnd, y_bnd, return_terms=True)
    print(f"Training Complete! Final Loss: {final_loss.item():.6f} | Cont: {final_terms['Cont']:.5f} | "
          f"MomX: {final_terms['MomX']:.5f} | MomY: {final_terms['MomY']:.5f} | Wall: {final_terms['Wall']:.5f} | "
          f"Inlet: {final_terms['Inlet']:.5f} | Outlet: {final_terms['Outlet']:.5f}")

    os.makedirs('data', exist_ok=True)

    np.savez(f'data/coloc_points_{tag}_Re{int(Re)}.npz',
             x=x_coloc.detach().cpu().numpy().flatten(),
             y=y_coloc.detach().cpu().numpy().flatten())

    return model, final_terms

def train_Re_curriculum(m=0.0, p=0.0, t=0.12, re_schedule=(200, 1000, 5000, 20000, 45000), epochs_stages=20000,
                        n_coloc_ref=30000, Re_ref=5000):
    """
    Gradually step up Re and use warm starts.
    As BL thins, increase resolution using more points.
    Scales as n_coloc_ref * sqrt(Re/Re_ref)
    """
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    state = None
    stage_summary = []

    for stage_idx, Re in enumerate(re_schedule):
        n_coloc = max(n_coloc_ref, int(n_coloc_ref * np.sqrt(Re / Re_ref)))
        print(f"\nCurriculum stage {stage_idx + 1}/{len(re_schedule)}: Re = {Re}, n_coloc = {n_coloc}")
        model, final_terms = train(m=m, p=p, t=t, Re=Re, init_state=state,
                                   epochs=epochs_stages, n_coloc=n_coloc,
                                   save=True)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        stage_summary.append({"Re": Re, "n_coloc": n_coloc, **final_terms})

        os.makedirs('data', exist_ok=True)
        torch.save(state, f'data/curriculum_pinn_{tag}_Re{int(Re)}.pth')

    print(f"\nCurriculum complete. Per-stage final loss terms:")
    for s in stage_summary:
        print(f"Re={s['Re']:>7.0f} | n_coloc={s['n_coloc']:>7d} | Cont: {s['Cont']:.5f} | MomX: {s['MomX']:.5f} | "
              f"MomY: {s['MomY']:.5f} | Wall: {s['Wall']:.5f} | Inlet: {s['Inlet']:.5f} | Outlet: {s['Outlet']:.5f}")

    np.savez(f'data/curriculum_summary_{tag}.npz', stages=stage_summary)
    return state, stage_summary


if __name__ == "__main__":
    train_Re_curriculum(m=0.0, p=0.0, t=0.12,
                     re_schedule=(200, 1000, 5000, 20000, 45000),
                     epochs_stages=20000)

    # train(m=0.02, p=0.4, t=0.12, Re=200.0)