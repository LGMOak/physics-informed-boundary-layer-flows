"""
1. Near-wall continuity violation, per alpha (trained / interpolated / extrapolated)
2. Residual generalisation across alpha (PDE-grid alphas vs off-grid vs extrapolated)
3. Integrated loads (Cd, Cd_press, Cd_visc, Cl, Cm) vs OpenFOAM at the trained alphas, plus Cp / Cf plots
4. Cost & inference
"""
import os
import re
import time
import numpy as np
import pyvista as pv
import shapely
import torch
import matplotlib.pyplot as plt

from naca_operator import (ViscousOperator, generate_naca_polygon, generate_collocation_points,
                           VTK_FILES, device)

RE = 200.0
NU = 1.0 / RE
M_, P_, T_ = 0.0, 0.0, 0.12
X_RANGE, Y_RANGE = (-2.0, 5.0), (-3.0, 3.0)
NEAR_WALL = 0.15
XC = 0.25                                   # moment reference point (CofR in controlDict)
ALPHA_MIN, ALPHA_MAX = -6.0, 6.0            # training range
CHECKPOINT = "data/operator_lbfgs_0012.pth"  # or data/operator_minibatch_0012.pth

# Alphas for each analysis (degrees)
EVAL_ALPHAS = [-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0]
GAP_GROUPS = {                                # alpha sets for the generalisation check
    "PDE-grid alphas": [-6.0, -3.0, 0.0, 3.0, 6.0],     # all lie on the 21-point linspace used in training
    "Off-grid alphas": [-4.5, -1.5, 1.5, 4.5],          # between grid points (step is 0.6 deg)
    "Extrapolated":    [-9.0, 9.0],
}
LOAD_ALPHAS = [-6.0, 0.0, 6.0]                # alphas with OpenFOAM reference data

# EDIT: forces.dat per alpha (and optionally the full-field VTK, to count CFD cells)
FORCES = {a: f"/alpha_{int(a)}/forces.dat" for a in LOAD_ALPHAS}
FIELD_VTK = {a: None for a in LOAD_ALPHAS}    # e.g. {-6.0: "data/openFOAM_alpha_-6.vtk", ...}

# True : report Cd/Cl in wind axes (drag along the freestream (cos a, sin a), lift perpendicular)
# False: report raw body-frame x/y force coefficients
WIND_AXES = True


def as_np(a): return a.detach().cpu().numpy().ravel() if torch.is_tensor(a) else np.ravel(a)

def to_tensor(a, grad=False):
    t = torch.tensor(as_np(a), dtype=torch.float32, device=device).view(-1, 1)
    return t.requires_grad_(True) if grad else t

def alpha_like(x, alpha_deg):
    return torch.full_like(x, float(np.deg2rad(alpha_deg))).detach()

def grad(f, x, create_graph=False):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=create_graph, retain_graph=True)[0]

def load_model(path=CHECKPOINT):
    model = ViscousOperator(alpha_min_deg=ALPHA_MIN, alpha_max_deg=ALPHA_MAX, Re=RE).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def regime(a):
    if a in (-6.0, 0.0, 6.0): return "trained"
    return "extrap" if abs(a) > ALPHA_MAX else "interp"

def derivatives(model, alpha_deg, x, y, second=True):
    xt, yt = to_tensor(x, True), to_tensor(y, True)
    a = alpha_like(xt, alpha_deg)
    u, v, p = model(a, xt, yt)
    g = dict(u=u, v=v, p=p, ux=grad(u, xt, second), uy=grad(u, yt, second),
             vx=grad(v, xt, second), vy=grad(v, yt, second), px=grad(p, xt), py=grad(p, yt))
    if second:
        g.update(uxx=grad(g["ux"], xt), uyy=grad(g["uy"], yt), vxx=grad(g["vx"], xt), vyy=grad(g["vy"], yt))
    return g

def continuity(model, alpha_deg, x, y, batch=20000):
    x, y = as_np(x), as_np(y)
    out = []
    for i in range(0, len(x), batch):
        g = derivatives(model, alpha_deg, x[i:i + batch], y[i:i + batch], second=False)
        out.append(as_np(g["ux"] + g["vy"]))
    return np.concatenate(out)

def foil_ring():
    xb, yb, poly = generate_naca_polygon(num_points=600, m=M_, p=P_, t=T_)
    return as_np(xb), as_np(yb), poly

def sample_near_body(poly, n, rng):
    x, y = rng.uniform(-0.3, 1.3, n), rng.uniform(-0.45, 0.45, n)
    pts = shapely.points(x, y)
    keep = ~shapely.contains(poly, pts) & (shapely.distance(poly, pts) < NEAR_WALL)
    return x[keep], y[keep]


# --- 1. Near-wall physics violation ---
def physics_table(model, rng):
    _, _, poly = foil_ring()
    xn, yn = sample_near_body(poly, 40000, rng)
    print("\n1. NEAR-WALL PHYSICS VIOLATION (|div u|, median & 99th percentile)")
    print(f"   {'alpha':>6} | {'regime':>8} | {'Median Div':>11} | {'99th Pct':>9}")
    for a in EVAL_ALPHAS:
        c = np.abs(continuity(model, a, xn, yn))
        print(f"   {a:6.1f} | {regime(a):>8} | {np.median(c):11.5f} | {np.percentile(c, 99):9.4f}")


# --- 2. Residual generalisation across alpha ---
def residual_generalisation(model, n_per_alpha=30000):
    """
    The training script sets no random seed, so the exact training points cannot be regenerated.
    Instead: continuity residual on fresh points drawn from the training sampler, grouped by whether
    alpha was seen in the PDE loss (21-point grid), lies between grid points, or is extrapolated.
    """
    _, _, poly = foil_ring()
    print("\n2. RESIDUAL GENERALISATION ACROSS ALPHA (fresh collocation points, |div u|)")
    print(f"   {'group':<18} | {'Median':>9} | {'99th Pct':>9}")
    np.random.seed(999)
    for name, alphas in GAP_GROUPS.items():
        vals = []
        for a in alphas:
            x, y = generate_collocation_points(n_per_alpha, poly, alpha_rad=float(np.deg2rad(a)))
            vals.append(np.abs(continuity(model, a, x, y)))
        vals = np.concatenate(vals)
        print(f"   {name:<18} | {np.median(vals):9.5f} | {np.percentile(vals, 99):9.4f}")


# --- 3. Aerodynamic loads (per unit span, c = U = rho = 1) ---
def ring_geometry(xb, yb):
    """Midpoints, lengths, OUTWARD unit normals/tangents of a closed ring (orientation auto-detected)."""
    x2, y2 = np.roll(xb, -1), np.roll(yb, -1)
    dx, dy = x2 - xb, y2 - yb
    ds = np.hypot(dx, dy)
    s = 1.0 if np.sum(xb * y2 - x2 * yb) > 0 else -1.0
    return 0.5 * (xb + x2), 0.5 * (yb + y2), ds, s * dy / ds, -s * dx / ds, dx / ds, dy / ds

def to_axes(Fx, Fy, alpha_deg):
    if not WIND_AXES: return Fx, Fy
    c, s = np.cos(np.deg2rad(alpha_deg)), np.sin(np.deg2rad(alpha_deg))
    return Fx * c + Fy * s, -Fx * s + Fy * c        # (drag, lift)

def operator_loads(model, alpha_deg):
    xb, yb, _ = foil_ring()
    xm, ym, ds, nx, ny, tx, ty = ring_geometry(xb, yb)
    g = derivatives(model, alpha_deg, xm, ym, second=False)
    p, ux, uy, vx, vy = (as_np(g[k]) for k in ("p", "ux", "uy", "vx", "vy"))
    tvx = NU * (2 * ux * nx + (uy + vx) * ny)
    tvy = NU * ((uy + vx) * nx + 2 * vy * ny)
    tpx, tpy = -p * nx, -p * ny
    Fp = np.array([np.sum(tpx * ds), np.sum(tpy * ds)])
    Fv = np.array([np.sum(tvx * ds), np.sum(tvy * ds)])
    M = np.sum(((xm - XC) * (tpy + tvy) - ym * (tpx + tvx)) * ds)
    Dp, Lp = to_axes(*Fp, alpha_deg)
    Dv, Lv = to_axes(*Fv, alpha_deg)
    cf = 2 * (tvx * tx + tvy * ty) * np.sign(tx + 1e-12)
    return dict(Cd=2 * (Dp + Dv), Cd_p=2 * Dp, Cd_v=2 * Dv, Cl=2 * (Lp + Lv), Cm=2 * M,
                xm=xm, ym=ym, Cp=2 * p, Cf=cf)

def cfd_loads(alpha_deg):
    mesh = pv.read(VTK_FILES[alpha_deg])
    h = mesh.bounds[5] - mesh.bounds[4]                 # extrusion depth (forceCoeffs used Aref=1)
    last = [l for l in open(FORCES[alpha_deg]) if l.strip() and not l.startswith("#")][-1]
    n = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", last)]
    assert len(n) == 13, f"forces.dat row has {len(n)} numbers, expected 13"
    Fp, Fv = np.array(n[1:3]) / h, np.array(n[4:6]) / h  # raw body-frame (x, y) forces
    Dp, Lp = to_axes(*Fp, alpha_deg)
    Dv, Lv = to_axes(*Fv, alpha_deg)
    M = (n[9] + n[12]) / h
    out = dict(depth=h, Cd=2 * (Dp + Dv), Cd_p=2 * Dp, Cd_v=2 * Dv, Cl=2 * (Lp + Lv), Cm=2 * M)
    pts = np.round(mesh.cell_centers().points[:, :2], 8)
    pts, ui = np.unique(pts, axis=0, return_index=True)
    keep = ~((pts[:, 0] > 0.999) & (np.abs(pts[:, 1]) < 1e-3))
    out.update(x=pts[keep, 0], y=pts[keep, 1], Cp=2 * np.asarray(mesh.cell_data["p"]).ravel()[ui][keep])
    if "wallShearStress" in mesh.array_names:
        out["Cf"] = -2 * np.asarray(mesh.cell_data["wallShearStress"])[ui][keep][:, 0]
    return out

def aero_report(model):
    print(f"\n3. AERODYNAMIC LOADS ({'wind' if WIND_AXES else 'body'} axes)")
    print(f"   {'':<16}{'Cd':>9}{'Cd_press':>10}{'Cd_visc':>9}{'Cl':>9}{'Cm':>9}")
    os.makedirs("figures", exist_ok=True)
    for a in LOAD_ALPHAS:
        if not os.path.exists(FORCES[a]):
            print(f"   alpha={a:+.0f}: {FORCES[a]} not found, skipping (edit FORCES)")
            break
        cfd, r = cfd_loads(a), operator_loads(model, a)
        print(f"   {'OpenFOAM a=%+.0f' % a:<16}{cfd['Cd']:9.4f}{cfd['Cd_p']:10.4f}{cfd['Cd_v']:9.4f}{cfd['Cl']:9.4f}{cfd['Cm']:9.4f}")
        print(f"   {'Operator a=%+.0f' % a:<16}{r['Cd']:9.4f}{r['Cd_p']:10.4f}{r['Cd_v']:9.4f}{r['Cl']:9.4f}{r['Cm']:9.4f}")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(cfd["x"], cfd["Cp"], "k.", ms=2, label="OpenFOAM")
        if "Cf" in cfd: ax[1].plot(cfd["x"], cfd["Cf"], "k.", ms=2, label="OpenFOAM")
        top = r["ym"] >= 0
        ax[0].plot(r["xm"][top], r["Cp"][top], lw=1, label="Operator (upper)")
        ax[0].plot(r["xm"][~top], r["Cp"][~top], lw=1, ls="--", label="Operator (lower)")
        ax[1].plot(r["xm"][top], r["Cf"][top], lw=1, label="Operator (upper)")
        ax[0].invert_yaxis(); ax[0].set_xlabel("x"); ax[0].set_ylabel("Cp"); ax[0].legend()
        ax[1].set_xlabel("x"); ax[1].set_ylabel("Cf (tangential)"); ax[1].legend()
        fig.suptitle(f"NACA 0012, alpha={a:+.0f} deg: surface Cp and Cf"); fig.tight_layout()
        fig.savefig(f"figures/loads_operator_a{int(a)}.png", dpi=200); plt.close(fig)


# --- 4. Cost & inference ---
def cost(model, n_side=500, repeats=10):
    params = sum(p.numel() for p in model.parameters())
    X, Y = np.meshgrid(np.linspace(*X_RANGE, n_side), np.linspace(*Y_RANGE, n_side))
    x, y = to_tensor(X.ravel()), to_tensor(Y.ravel())
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (
        torch.xpu.synchronize if str(device).startswith("xpu") else (lambda: None))

    def timed(a, xx, yy):
        with torch.no_grad():
            model(a, xx, yy)
            ts = []
            for _ in range(repeats):
                sync(); t0 = time.perf_counter()
                _ = model(a, xx, yy)[2].cpu()
                sync(); ts.append((time.perf_counter() - t0) * 1000)
        return np.median(ts)

    t_single = timed(alpha_like(x, 0.0), x, y)
    # 21 alphas at once: 5.25M evaluations
    xs, ys = x.repeat(5, 1), y.repeat(5, 1)
    al = torch.deg2rad(torch.linspace(ALPHA_MIN, ALPHA_MAX, 5, device=device)).repeat_interleave(len(x)).view(-1, 1)
    t_sweep = timed(al, xs, ys)

    cells = {a: pv.read(f).n_cells for a, f in FIELD_VTK.items() if f and os.path.exists(f)}
    return params, cells, t_single, t_sweep


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    print(f"\n--- NACA 0012 PI-DeepONet ({CHECKPOINT}) ---")
    model = load_model()

    physics_table(model, rng)
    residual_generalisation(model)
    aero_report(model)

    params, cells, t1, t21 = cost(model)
    print("\n4. COST & INFERENCE")
    print(f"   Operator parameters : {params:,}")
    if cells:
        tot = sum(cells.values()) * 3
        print(f"   CFD grid values     : {tot:,} across {len(cells)} meshes (3 fields each)")
    print(f"   Inference, 1 alpha  : {t1:.1f} ms (250k points, median of 10)")
    print(f"   Inference, 21 alphas: {t21:.1f} ms (5.25M points, median of 10)")