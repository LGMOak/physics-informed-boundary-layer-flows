import os
import time
import numpy as np
import pyvista as pv
import shapely
import torch
from scipy.interpolate import griddata

from naca_pinn import ViscousPINN, generate_naca_polygon, generate_collocation_points, device

RE = 200.0
NU = 1.0 / RE
X_RANGE, Y_RANGE = (-2.0, 5.0), (-3.0, 3.0)
NEAR_WALL = 0.15
BEST = "Full"
RUNS = {"Unsupervised": "unsupervised", "Sparse": "sparse_15", "Full": "full"}

AIRFOILS = {
    "0012": dict(m=0.0, p=0.0, t=0.12, field="data/openFOAM_3497.vtk"),
    "2412": dict(m=0.02, p=0.4, t=0.12, field="data/openFOAM_3715.vtk"),
}

def as_np(a): return a.detach().cpu().numpy().ravel() if torch.is_tensor(a) else np.ravel(a)

def to_tensor(a, grad=False):
    t = torch.tensor(as_np(a), dtype=torch.float32, device=device).view(-1, 1)
    return t.requires_grad_(True) if grad else t

def grad(f, x, create_graph=False):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=create_graph, retain_graph=True)[0]

def derivatives(model, x, y, second=True):
    u, v, p = model(x, y)
    g = dict(u=u, v=v, p=p, ux=grad(u, x, second), uy=grad(u, y, second), vx=grad(v, x, second), vy=grad(v, y, second), px=grad(p, x), py=grad(p, y))
    if second: g.update(uxx=grad(g["ux"], x), uyy=grad(g["uy"], y), vxx=grad(g["vx"], x), vyy=grad(g["vy"], y))
    return g

def residuals(model, x, y, batch=20000):
    x, y = as_np(x), as_np(y)
    out = {"cont": []}
    for i in range(0, len(x), batch):
        g = derivatives(model, to_tensor(x[i:i + batch], True), to_tensor(y[i:i + batch], True))
        res_cont = g["ux"] + g["vy"]
        out["cont"].append(as_np(res_cont))
    return {"cont": np.concatenate(out["cont"])}

def predict(model, x, y):
    with torch.no_grad(): u, v, p = model(to_tensor(x), to_tensor(y))
    return as_np(u), as_np(v), as_np(p)

def load_model(path):
    model = ViscousPINN(Re=RE).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def foil_ring(cfg):
    xb, yb, poly = generate_naca_polygon(num_points=600, m=cfg["m"], p=cfg["p"], t=cfg["t"])
    return as_np(xb), as_np(yb), poly

def sample_near_body(poly, n, rng):
    x, y = rng.uniform(-0.3, 1.3, n), rng.uniform(-0.45, 0.45, n)
    pts = shapely.points(x, y)
    keep = ~shapely.contains(poly, pts) & (shapely.distance(poly, pts) < NEAR_WALL)
    return x[keep], y[keep]

# --- Core Metrics ---
def physics_stats(model, cfg, rng):
    xb, yb, poly = foil_ring(cfg)
    xn, yn = sample_near_body(poly, 40000, rng)
    rn = residuals(model, xn, yn)
    cont = np.abs(rn["cont"])
    # Return robust statistics (median and 99th percentile)
    return {"median": np.median(cont), "p99": np.percentile(cont, 99)}

def residual_generalization(model, cfg):
    """Calculates the true ML gap: PDE residual on exact training points vs a fresh random draw."""
    _, _, poly = foil_ring(cfg)

    # 1. Exact Training Points (Re-seed to 101)
    np.random.seed(101)
    torch.manual_seed(101)
    x_train, y_train = generate_collocation_points(55000, poly, use_rejection=True)
    r_train = residuals(model, x_train, y_train)
    train_median = np.median(np.abs(r_train["cont"]))

    # 2. Fresh Collocation Points (Different seed)
    np.random.seed(999)
    torch.manual_seed(999)
    x_fresh, y_fresh = generate_collocation_points(100000, poly, use_rejection=True)
    r_fresh = residuals(model, x_fresh, y_fresh)
    fresh_median = np.median(np.abs(r_fresh["cont"]))

    return train_median, fresh_median

def cost(model, cfg, n_side=500, repeats=10):
    params = sum(p.numel() for p in model.parameters())
    cells = pv.read(cfg["field"]).n_cells
    X, Y = np.meshgrid(np.linspace(*X_RANGE, n_side), np.linspace(*Y_RANGE, n_side))
    x, y = to_tensor(X.ravel()), to_tensor(Y.ravel())
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)

    with torch.no_grad():
        model(x, y)
        times = []
        for _ in range(repeats):
            sync()
            t0 = time.perf_counter()
            out = model(x, y)
            _ = out[2].cpu()
            sync()
            times.append((time.perf_counter() - t0) * 1000)

    return params, cells, np.median(times)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    print("=== FINAL THESIS METRICS ===")
    for name, cfg in AIRFOILS.items():
        print(f"\n--- NACA {name} ---")
        models = {lbl: load_model(f"data/viscous_pinn_{int(cfg['m']*100)}{int(cfg['p']*10)}{int(cfg['t']*100):02d}_Re200_{suf}_coverage.pth")
                  for lbl, suf in RUNS.items() if os.path.exists(f"data/viscous_pinn_{int(cfg['m']*100)}{int(cfg['p']*10)}{int(cfg['t']*100):02d}_Re200_{suf}_coverage.pth")}

        if not models: continue

        print("\n1. NEAR-WALL PHYSICS VIOLATION (Median & 99th Percentile)")
        for lbl, m in models.items():
            s = physics_stats(m, cfg, rng)
            print(f"   {lbl:<12} | Median Div = {s['median']:.5f} | 99th Pct = {s['p99']:.4f}")

        if BEST in models:
            best = models[BEST]
            print(f"\n2. RESIDUAL GENERALIZATION GAP ({BEST} Model)")
            train_med, fresh_med = residual_generalization(best, cfg)
            print(f"   Training Points (Seed 101) Median Div : {train_med:.5f}")
            print(f"   Fresh Points (Seed 999) Median Div    : {fresh_med:.5f}")

            print(f"\n3. COST & INFERENCE ({BEST} Model)")
            params, cells, ms = cost(best, cfg)
            print(f"   PINN Parameters : {params:,}")
            print(f"   CFD Grid Values : {cells * 3:,}")
            print(f"   Inference Time  : {ms:.1f} ms (Median of 10 runs for 250k points)")