import os
import re
import time
import numpy as np
import pyvista as pv
import shapely
import torch
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

from naca_pinn import ViscousPINN, generate_naca_polygon, generate_collocation_points, device

RE = 200.0
NU = 1.0 / RE
X_RANGE, Y_RANGE = (-2.0, 5.0), (-3.0, 3.0)
NEAR_WALL = 0.15
BEST = "Full"
RUNS = {"Unsupervised": "unsupervised", "Sparse": "sparse_15", "Full": "full"}

AIRFOILS = {
    "0012": dict(m=0.0, p=0.0, t=0.12, field="data/0012/openFOAM_3497.vtk",
                 patch="data/0012/airfoil_3497.vtk", forces="data/0012/forces.dat"),
    "2412": dict(m=0.02, p=0.4, t=0.12, field="data/2412/openFOAM_3715.vtk",
                 patch="data/2412/airfoil_3715.vtk", forces="data/2412/forces.dat"),
}
XC = 0.25  # moment reference point (CofR in controlDict)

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

# --- Aerodynamic loads (per unit span, c = U = rho = 1) ---
def ring_geometry(xb, yb):
    """Midpoints, lengths, OUTWARD unit normals/tangents of a closed ring (orientation auto-detected)."""
    x2, y2 = np.roll(xb, -1), np.roll(yb, -1)
    dx, dy = x2 - xb, y2 - yb
    ds = np.hypot(dx, dy)
    s = 1.0 if np.sum(xb * y2 - x2 * yb) > 0 else -1.0
    return 0.5 * (xb + x2), 0.5 * (yb + y2), ds, s * dy / ds, -s * dx / ds, dx / ds, dy / ds

def pinn_loads(model, cfg):
    xb, yb, _ = foil_ring(cfg)
    xm, ym, ds, nx, ny, tx, ty = ring_geometry(xb, yb)
    g = derivatives(model, to_tensor(xm, True), to_tensor(ym, True), second=False)
    p, ux, uy, vx, vy = (as_np(g[k]) for k in ("p", "ux", "uy", "vx", "vy"))
    tvx = NU * (2 * ux * nx + (uy + vx) * ny)          # viscous traction on body
    tvy = NU * ((uy + vx) * nx + 2 * vy * ny)
    tpx, tpy = -p * nx, -p * ny                        # pressure traction on body
    Fp = np.array([np.sum(tpx * ds), np.sum(tpy * ds)])
    Fv = np.array([np.sum(tvx * ds), np.sum(tvy * ds)])
    M = np.sum(((xm - XC) * (tpy + tvy) - ym * (tpx + tvx)) * ds)
    cf = 2 * (tvx * tx + tvy * ty) * np.sign(tx + 1e-12)
    return dict(Cd=2 * (Fp[0] + Fv[0]), Cd_p=2 * Fp[0], Cd_v=2 * Fv[0],
                Cl=2 * (Fp[1] + Fv[1]), Cm=2 * M, xm=xm, ym=ym, Cp=2 * p, Cf=cf)

def cfd_loads(cfg):
    mesh = pv.read(cfg["patch"])
    h = mesh.bounds[5] - mesh.bounds[4]                # extrusion depth (forceCoeffs used Aref=1)
    last = [l for l in open(cfg["forces"]) if l.strip() and not l.startswith("#")][-1]
    n = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", last)]
    assert len(n) == 13, f"forces.dat row has {len(n)} numbers, expected 13"
    Fp, Fv = np.array(n[1:4]) / h, np.array(n[4:7]) / h
    M = (n[9] + n[12]) / h
    out = dict(depth=h, Cd=2 * (Fp[0] + Fv[0]), Cd_p=2 * Fp[0], Cd_v=2 * Fv[0],
               Cl=2 * (Fp[1] + Fv[1]), Cm=2 * M)
    pts = np.round(mesh.cell_centers().points[:, :2], 8)
    pts, ui = np.unique(pts, axis=0, return_index=True)
    keep = ~((pts[:, 0] > 0.999) & (np.abs(pts[:, 1]) < 1e-3))
    out.update(x=pts[keep, 0], y=pts[keep, 1],
               Cp=2 * np.asarray(mesh.cell_data["p"]).ravel()[ui][keep])
    if "wallShearStress" in mesh.array_names:
        out["Cf"] = -2 * np.asarray(mesh.cell_data["wallShearStress"])[ui][keep][:, 0]
    return out

def aero_report(name, cfg, models):
    if not os.path.exists(cfg["forces"]): return
    cfd = cfd_loads(cfg)
    print(f"\n4. AERODYNAMIC LOADS (CFD depth = {cfd['depth']:.4f})")
    print(f"   {'':<13}{'Cd':>9}{'Cd_press':>10}{'Cd_visc':>9}{'Cl':>9}{'Cm':>9}")
    print(f"   {'OpenFOAM':<13}{cfd['Cd']:9.4f}{cfd['Cd_p']:10.4f}{cfd['Cd_v']:9.4f}{cfd['Cl']:9.4f}{cfd['Cm']:9.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(cfd["x"], cfd["Cp"], "k.", ms=2, label="OpenFOAM")
    if "Cf" in cfd: ax[1].plot(cfd["x"], cfd["Cf"], "k.", ms=2, label="OpenFOAM")
    for lbl, m in models.items():
        r = pinn_loads(m, cfg)
        print(f"   {lbl:<13}{r['Cd']:9.4f}{r['Cd_p']:10.4f}{r['Cd_v']:9.4f}{r['Cl']:9.4f}{r['Cm']:9.4f}")
        top = r["ym"] >= 0
        ax[0].plot(r["xm"][top], r["Cp"][top], lw=1, label=lbl)
        ax[1].plot(r["xm"][top], r["Cf"][top], lw=1, label=lbl)
    ax[0].invert_yaxis(); ax[0].set_xlabel("x"); ax[0].set_ylabel("Cp"); ax[0].legend()
    ax[1].set_xlabel("x"); ax[1].set_ylabel("Cf (streamwise)")
    fig.suptitle(f"NACA {name}: surface Cp and Cf (upper surface)"); fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/loads_{name}.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    for name, cfg in AIRFOILS.items():
        print(f"\n--- NACA {name} ---")
        models = {lbl: load_model(f"data/viscous_pinn_{int(cfg['m']*100)}{int(cfg['p']*10)}{int(cfg['t']*100):02d}_Re200_{suf}_coverage.pth")
                  for lbl, suf in RUNS.items() if os.path.exists(f"data/viscous_pinn_{int(cfg['m']*100)}{int(cfg['p']*10)}{int(cfg['t']*100):02d}_Re200_{suf}_coverage.pth")}

        if not models: continue

        print("\n1. NEAR-WALL PHYSICS VIOLATION (Median & 99th Percentile)")
        for lbl, m in models.items():
            s = physics_stats(m, cfg, rng)
            print(f"   {lbl:<12} | Median Div = {s['median']:.5f} | 99th Pct = {s['p99']:.4f}")

        aero_report(name, cfg, models)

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