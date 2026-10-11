"""
Post-hoc loss-balance analysis for the converged NACA PINN checkpoints.
NO TRAINING. Loads each .pth, rebuilds the same collocation set (seed 101),
and measures how the PDE, BC and wall-pressure (data) terms balance at the
final state. Put this next to naca_pinn.py and run:  python balance_analysis.py
"""
import numpy as np
import torch
import torch.nn.functional as F
import naca_pinn as N          # safe to import: training is under __main__

N_SPARSE = 15                  # must match the sensor count used in training
SEED = 101
RE = 200.0

AIRFOILS = {"0012": dict(m=0.0, p=0.0, t=0.12), "2412": dict(m=0.02, p=0.4, t=0.12)}
SENSOR_MODES = [("unsupervised", 0), (f"sparse_{N_SPARSE}", N_SPARSE), ("full", None)]


def ckpt_path(tag, sensor_tag):
    return f"data/viscous_pinn_{tag}_Re{int(RE)}_{sensor_tag}_coverage.pth"


def build_points(cfg, sensors):
    """Mirror the RNG order used in train() so the points match training."""
    torch.manual_seed(SEED); np.random.seed(SEED)
    p_wall_target = None
    if sensors != 0:
        vtk = f"data/airfoil_{'3497' if cfg['m'] == 0.0 else '3715'}.vtk"
        p_wall_target = N.load_wall_pressure_values(vtk, n_sensors=sensors)
    x_bnd, y_bnd, poly = N.generate_naca_polygon(1000, cfg["m"], cfg["p"], cfg["t"], 1.0)
    outer = N.generate_outer_boundaries(4000)
    x_c, y_c = N.generate_collocation_points(55000, poly, use_rejection=True)
    return dict(x_c=x_c, y_c=y_c, outer=outer, x_bnd=x_bnd, y_bnd=y_bnd, pw=p_wall_target)


# ---- the three loss groups, each exactly as weighted in compute_loss -------
def pde_group(model, pts):
    res = N.compute_pde_residuals(model, pts["x_c"], pts["y_c"])
    hub = [F.huber_loss(r, torch.zeros_like(r), delta=1.0, reduction="none") for r in res]
    with torch.no_grad():   # dynamic weights recomputed at the final state
        r_mag = torch.sqrt(sum(r.detach() ** 2 for r in res) + 1e-8)
        w = torch.clamp(r_mag / (r_mag.mean() + 1e-8), 0.3, 3.0)
    terms = [torch.mean(w * h) for h in hub]
    return sum(terms), dict(zip(["Cont", "MomX", "MomY"], [t.item() for t in terms]))


def bc_group(model, pts):
    x_in, y_in, x_ce, y_ce, x_fl, y_fl, x_out, y_out = pts["outer"]
    u_b, v_b, _ = model(pts["x_bnd"], pts["y_bnd"])
    wall = torch.mean(u_b ** 2 + v_b ** 2)
    u_i, v_i, _ = model(x_in, y_in)
    inlet = torch.mean((u_i - 1.0) ** 2 + v_i ** 2)
    u_c, v_c, _ = model(x_ce, y_ce); u_f, v_f, _ = model(x_fl, y_fl)
    slip = torch.mean((u_c - 1.0) ** 2 + v_c ** 2 + (u_f - 1.0) ** 2 + v_f ** 2)
    xo = x_out.clone().requires_grad_(True); yo = y_out.clone().requires_grad_(True)
    u_o, v_o, p_o = model(xo, yo)
    g = lambda f: torch.autograd.grad(f, xo, torch.ones_like(f), create_graph=True)[0]
    out = torch.mean(p_o ** 2 + g(u_o) ** 2 + g(v_o) ** 2)
    return 5.0 * (wall + inlet + slip + out)          # same 5.0 multiplier as training


def data_group(model, pts):
    if pts["pw"] is None:
        return None, None
    x, y, p_t = pts["pw"]
    _, _, p_pred = model(x, y)
    mse = torch.mean((p_pred - p_t) ** 2)
    n = p_t.shape[0]
    wt = N.WALL_P_Weight if n < 20 else N.WALL_P_Weight * (13.0 / n)
    return wt * mse, dict(n_pts=n, weight=wt, rmse=mse.sqrt().item())


def flat_grad(loss, params):
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                      for g, p in zip(gs, params)])


def cos(a, b):
    return (torch.dot(a, b) / (a.norm() * b.norm() + 1e-20)).item()


def analyse(label, tag, sensor_tag, sensors):
    cfg = AIRFOILS[tag]
    pts = build_points(cfg, sensors)
    model = N.ViscousPINN(Re=RE, hidden_dim=128, num_layers=6).to(N.device)
    model.load_state_dict(torch.load(ckpt_path(tag, sensor_tag), map_location=N.device))
    params = [p for p in model.parameters() if p.requires_grad]

    l_pde, pde_t = pde_group(model, pts); g_pde = flat_grad(l_pde, params)
    l_bc = bc_group(model, pts);          g_bc = flat_grad(l_bc, params)
    l_dat, dinfo = data_group(model, pts)
    g_dat = flat_grad(l_dat, params) if l_dat is not None else None

    v = dict(pde=l_pde.item(), bc=l_bc.item(), data=l_dat.item() if l_dat is not None else 0.0)
    tot = sum(v.values())
    row = (f"{label:20s} | pde {v['pde']:.1e} ({v['pde']/tot:5.1%}) "
           f"MomX {pde_t['MomX']:.1e} | bc {v['bc']:.1e} ({v['bc']/tot:5.1%}) "
           f"| data {v['data']:.1e} ({v['data']/tot:5.1%})")
    row += f" | |g_bc|/|g_pde| {g_bc.norm().item()/g_pde.norm().item():5.2f}  cos(pde,bc) {cos(g_pde, g_bc):+.2f}"
    if g_dat is not None:
        row += (f" | |g_data|/|g_pde| {g_dat.norm().item()/g_pde.norm().item():5.2f}  "
                f"cos(pde,data) {cos(g_pde, g_dat):+.2f} | taps {dinfo['n_pts']} "
                f"w={dinfo['weight']:.3f} p-RMSE@taps {dinfo['rmse']:.4f}")
    print(row, flush=True)
    del model, pts


if __name__ == "__main__":
    print("shares are of the weighted total | ratio>>1: that term dominates the update | "
          "cos<0: its gradient opposes the PDE gradient\n")
    for tag in AIRFOILS:
        for sensor_tag, sensors in SENSOR_MODES:
            try:
                analyse(f"{tag} {sensor_tag}", tag, sensor_tag, sensors)
            except Exception as e:
                print(f"{tag} {sensor_tag:14s} | failed: {type(e).__name__}: {e}")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None