"""
1. Near-wall continuity violation, per alpha (PDE + data / PDE only / unseen)
2. Residual generalisation across alpha (PDE + data vs PDE only vs off the PDE grid)
3. Integrated loads (Cd, Cd_press, Cd_visc, Cl, Cm) vs OpenFOAM at every alpha, grouped by tier, plus Cp / Cf plots
4. Cost & inference
"""
import os
import csv
import time
import numpy as np
import pyvista as pv
import shapely
import torch
import matplotlib.pyplot as plt

from regimes import regime, group_stats, ALL_ALPHAS, TIERS, LABEL, MARKER, ALPHA_MIN, ALPHA_MAX
from naca_operator import (ViscousOperator, generate_naca_polygon, generate_collocation_points,
                           device)

RE = 200.0
NU = 1.0 / RE
M_, P_, T_ = 0.0, 0.0, 0.12
X_RANGE, Y_RANGE = (-2.0, 5.0), (-3.0, 3.0)
NEAR_WALL = 0.15
XC = 0.25                                   # moment reference point (CofR in controlDict)
CHECKPOINT = "data/operator_minibatch_0012.pth"

# Alphas for each analysis (degrees); tiers are defined in regimes.py
EVAL_ALPHAS = ALL_ALPHAS
GAP_GROUPS = {                                # residual check: on the 0.5 deg PDE grid vs off it
    "PDE + data":       [-6.0, -3.0, 0.0, 3.0, 6.0],
    "PDE only":         [-4.5, -1.5, 1.5, 4.5],
    "Off PDE grid":     [-7.25, -5.25, -1.25, 1.25, 5.25, 7.25],
}

LOAD_ALPHAS = EVAL_ALPHAS

# OpenFOAM reference data, produced by post_forces.py (wind axes, normalised by the true extrusion depth)
RESULTS = "results"
FORCES_CSV = f"{RESULTS}/force_coefficients_wind_axes.csv"   # Cd, Cd_press, Cd_visc, Cl, Cm per alpha
SURFACE_CSV = lambda a: f"{RESULTS}/surface_alpha_{a:g}.csv"   # x, y, Cp, Ctau_x, Ctau_y per airfoil face
FIELD_VTK = {a: None for a in LOAD_ALPHAS}    # optional full-field VTKs (only used to count CFD cells)

# True : report Cd/Cl in wind axes (drag along the freestream (cos a, sin a), lift perpendicular)
# (the OpenFOAM CSV is always wind axes, so leave this True)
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
    print(f"   {'alpha':>6} | {'regime':>10} | {'Median Div':>11} | {'99th Pct':>9}")
    for a in EVAL_ALPHAS:
        c = np.abs(continuity(model, a, xn, yn))
        print(f"   {a:6.1f} | {regime(a):>10} | {np.median(c):11.5f} | {np.percentile(c, 99):9.4f}")


# --- 2. Residual generalisation across alpha ---
def residual_generalisation(model, n_per_alpha=30000):
    """
    Continuity residual on fresh points drawn from the training sampler, for alphas on the PDE grid
    (step 0.5 deg over the full range, no held-out window) and off it.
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

    # 1. Mask out the blunt trailing-edge face from the analytical polygon
    keep = xm < 0.998
    xm, ym, ds, nx, ny, tx, ty = (arr[keep] for arr in (xm, ym, ds, nx, ny, tx, ty))

    # 2. Evaluate derivatives only on the retained geometric segments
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
    """OpenFOAM reference: integrated loads from the CSV, surface Cp / Cf from the per-alpha surface file."""
    assert WIND_AXES, "OpenFOAM reference CSV is in wind axes; set WIND_AXES = True"
    with open(FORCES_CSV) as f:
        rows = {float(r["alpha"]): r for r in csv.DictReader(f)}
    r = rows[float(alpha_deg)]
    out = {k: float(r[k]) for k in ("Cd", "Cd_press", "Cd_visc", "Cl", "Cm")}
    out["Cd_p"], out["Cd_v"] = out["Cd_press"], out["Cd_visc"]
    try:
        x, y, cp, tx, ty = np.loadtxt(SURFACE_CSV(alpha_deg), delimiter=",", skiprows=1).T
    except (FileNotFoundError, OSError):
        return out                      # loads only; no surface Cp/Cf plot for this alpha
    keep = x < 0.998
    # wall shear is tangential, so |tau| signed by its x-component matches the operator's Cf convention
    out.update(x=x[keep], y=y[keep], Cp=cp[keep], Cf=(np.hypot(tx, ty) * np.sign(tx))[keep])
    return out

def plot_surface(a, cfd, r):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    up, lo = cfd["y"] >= 0, cfd["y"] < 0
    top = r["ym"] >= 0
    for k, (name, key) in enumerate((("Cp", "Cp"), ("Cf (tangential)", "Cf"))):
        ax[k].plot(cfd["x"][up], cfd[key][up], "k.", ms=3, label="OpenFOAM upper")
        ax[k].plot(cfd["x"][lo], cfd[key][lo], ".", color="grey", ms=3, label="OpenFOAM lower")
        ax[k].plot(r["xm"][top], r[key][top], lw=1.2, label="Operator upper")
        ax[k].plot(r["xm"][~top], r[key][~top], lw=1.2, ls="--", label="Operator lower")
        ax[k].set_xlabel("x"); ax[k].set_ylabel(name); ax[k].legend()
    ax[0].invert_yaxis()
    fig.suptitle(f"NACA 0012, alpha={a:+.1f} deg ({regime(a)}): surface Cp and Cf"); fig.tight_layout()
    fig.savefig(f"figures/loads_operator_a{a:g}.png", dpi=200); plt.close(fig)

def plot_sweep(model, rows, a_lim=ALPHA_MAX, n=121):
    """Operator load curves over the training range vs the OpenFOAM reference angles."""
    al = np.linspace(-a_lim, a_lim, n)
    op = [operator_loads(model, a) for a in al]
    keys = ("Cl", "Cd", "Cd_p", "Cd_v")
    C = {k: np.array([o[k] for o in op]) for k in keys}
    fa = np.array([r[0] for r in rows])
    F = {k: np.array([r[1][k] for r in rows]) for k in keys}
    mk = MARKER

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = [(ax[0], ["Cl"], "Cl"),
              (ax[1], ["Cd", "Cd_p", "Cd_v"], "Cd (total, pressure, viscous)")]

    for axx, ks, ylabel in panels:
        for i, k in enumerate(ks):
            axx.plot(al, C[k], lw=1.5, color=f"C{i}", label=f"Operator {k}")
            for reg, m in mk.items():
                sel = np.array([regime(a) == reg for a in fa])
                if sel.any():
                    # filled markers for the headline quantity, hollow for the components
                    axx.plot(fa[sel], F[k][sel], m, color="k", mfc="k" if i == 0 else "none",
                             ms=6, label=f"OpenFOAM ({LABEL[reg]})" if i == 0 else None)
        axx.axvspan(ALPHA_MIN, ALPHA_MAX, color="0.93", zorder=0)
        axx.set_xlabel("alpha (deg)")
        axx.set_ylabel(ylabel)
        axx.grid(alpha=0.3)

    ax[0].legend(fontsize=8)
    # Cd legend below the axes so it cannot sit on top of the curves
    ax[1].legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    fig.suptitle("NACA 0012 integrated loads vs alpha (shaded = training range)")
    fig.tight_layout()
    fig.savefig("figures/loads_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def aero_report(model):
    print(f"\n3. AERODYNAMIC LOADS ({'wind' if WIND_AXES else 'body'} axes), operator minus OpenFOAM")
    print(f"   {'':<18}{'regime':>10}{'Cd':>9}{'Cd_press':>10}{'Cd_visc':>9}{'Cl':>9}{'Cm':>10}")
    os.makedirs("figures", exist_ok=True)
    rows = []
    for a in LOAD_ALPHAS:
        try:
            cfd = cfd_loads(a)
        except (FileNotFoundError, KeyError) as e:
            print(f"   alpha={a:+.1f}: reference data missing ({e}), skipping"); continue
        r = operator_loads(model, a)
        f = lambda d: (d["Cd"], d["Cd_p"], d["Cd_v"], d["Cl"], d["Cm"])
        print(f"   {'OpenFOAM a=%+.1f' % a:<18}{regime(a):>10}{cfd['Cd']:9.4f}{cfd['Cd_p']:10.4f}{cfd['Cd_v']:9.4f}{cfd['Cl']:9.4f}{cfd['Cm']:10.5f}")
        print(f"   {'Operator a=%+.1f' % a:<18}{'':>10}{r['Cd']:9.4f}{r['Cd_p']:10.4f}{r['Cd_v']:9.4f}{r['Cl']:9.4f}{r['Cm']:10.5f}")
        e = np.array(f(r)) - np.array(f(cfd))
        print(f"   {'  difference':<18}{'':>10}{e[0]:+9.4f}{e[1]:+10.4f}{e[2]:+9.4f}{e[3]:+9.4f}{e[4]:+10.5f}")
        rows.append((a, cfd, r))
        if "x" in cfd:
            plot_surface(a, cfd, r)
    if not rows:
        return
    print("\n   Mean |operator - OpenFOAM| by regime (Cd, Cl, Cm absolute; Cd_visc as % of OpenFOAM)")
    print(f"   {'regime':<10}{'n':>3}{'|dCd|':>9}{'|dCl|':>9}{'|dCm|':>10}{'dCd_visc %':>12}")
    for reg in TIERS:
        sel = [(c, r) for a, c, r in rows if regime(a) == reg]
        if not sel: continue
        d = lambda k: np.mean([abs(r[k] - c[k]) for c, r in sel])
        pv_ = np.mean([100 * abs(r["Cd_v"] - c["Cd_v"]) / c["Cd_v"] for c, r in sel])
        print(f"   {LABEL[reg]:<10}{len(sel):3d}{d('Cd'):9.4f}{d('Cl'):9.4f}{d('Cm'):10.5f}{pv_:12.1f}")
    with open("figures/loads_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["alpha", "regime", "source", "Cd", "Cd_press", "Cd_visc", "Cl", "Cm"])
        for a, c, r in rows:
            for src, d in (("openfoam", c), ("operator", r)):
                w.writerow([a, regime(a), src, d["Cd"], d["Cd_p"], d["Cd_v"], d["Cl"], d["Cm"]])
    plot_sweep(model, rows)


# --- 5. Field error vs alpha, computed from the OpenFOAM VTKs (nothing hard-coded) ---
FIELDS = ("u", "v", "p")
REGIONS = ("global", "wall band", "near wake", "far field")
_key = lambda f, reg: f"{f}_{reg.replace(' ', '_')}"


def _region_masks(X, Y, poly, valid):
    d = shapely.distance(poly, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
    wall = (d < NEAR_WALL) & valid
    wake = (X >= 1.0) & (np.abs(Y) < 0.5) & valid & ~wall
    far = valid & ~wall & ~wake
    return {"global": valid, "wall band": wall, "near wake": wake, "far field": far}


def error_vs_alpha(model, alphas=ALL_ALPHAS, resolution=250, csv_path="figures/error_vs_alpha.csv"):
    """Field NRMSE (RMSE / range of the CFD field) per alpha, globally and by region, vs OpenFOAM.
    Needs results/run_alpha_<a>.vtk for each alpha. Writes a CSV so figures can be redrawn without the model."""
    from vis import compute_field_metrics          # reuses the exact grid/interpolation used for the thesis tables
    rows = []
    for a in alphas:
        vtk = f"{RESULTS}/run_alpha_{a:g}.vtk"
        if not os.path.exists(vtk):
            print(f"   alpha={a:+.2f}: {vtk} missing, skipping"); continue
        _, g = compute_field_metrics(model, a, vtk, m=M_, p=P_, t=T_, resolution=resolution,
                                     x_range=X_RANGE, y_range=Y_RANGE)
        row = {"alpha": a, "regime": regime(a)}
        for f in FIELDS:
            truth, pred = g[f"{f.upper()}_foam"], g[f"{f.upper()}_pred"]
            ok = np.isfinite(truth) & np.isfinite(pred)
            rng = np.nanmax(truth[ok]) - np.nanmin(truth[ok])
            for reg, mask in _region_masks(g["X"], g["Y"], g["poly"], ok).items():
                row[_key(f, reg)] = float(np.sqrt(np.mean((pred[mask] - truth[mask]) ** 2)) / rng)
            row[f"{f}_range"] = float(rng)
        rows.append(row)
    if not rows:
        return rows

    group_stats({r["alpha"]: {f: r[_key(f, "global")] for f in FIELDS} for r in rows}, list(FIELDS),
                "Global field NRMSE by tier")
    print("\n   Pressure NRMSE by region (normalised by the CFD pressure range at that alpha)")
    print(f"   {'alpha':>6} {'regime':>10} " + " ".join(f"{r:>10}" for r in REGIONS) + f" {'p range':>8}")
    for r in rows:
        print(f"   {r['alpha']:6.2f} {r['regime']:>10} " + " ".join(f"{r[_key('p', g_)]:10.4f}" for g_ in REGIONS)
              + f" {r['p_range']:8.3f}")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def rows_from_csv(path="figures/error_vs_alpha.csv"):
    with open(path) as fh:
        return [{k: (v if k == "regime" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]


def plot_error_vs_alpha(rows, path="figures/error_vs_alpha.png", regions=False):
    """regions=False: global NRMSE with tier markers. regions=True: wall band / near wake / far field lines."""
    al = [r["alpha"] for r in rows]
    fig, ax = plt.subplots(1, len(FIELDS), figsize=(11, 3.6), sharex=True)
    regs = REGIONS[1:] if regions else ("global",)
    ymax = 100 * max(r[_key(f, reg)] for r in rows for f in FIELDS for reg in regs)
    for k, f in enumerate(FIELDS):
        if regions:
            for i, reg in enumerate(REGIONS[1:]):
                ax[k].plot(al, [100 * r[_key(f, reg)] for r in rows], "o-", ms=3.5, lw=1, color=f"C{i}", label=reg)
        else:
            ax[k].plot(al, [100 * r[_key(f, "global")] for r in rows], color="0.7", lw=1, zorder=1)
            for tier in TIERS:
                s = [r for r in rows if r["regime"] == tier]
                if s:
                    ax[k].scatter([r["alpha"] for r in s], [100 * r[_key(f, "global")] for r in s], marker=MARKER[tier],
                                  s=36, zorder=2, facecolors="k" if tier == "supervised" else "none",
                                  edgecolors="k", label=LABEL[tier])
        ax[k].set_xlabel(r"$\alpha$ (deg)"); ax[k].set_title(f"{f} NRMSE (%)"); ax[k].grid(alpha=0.3)
        ax[k].set_ylim(0, 1.08 * ymax)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200); plt.close(fig)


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
    # 5 alphas at once: 1.25M evaluations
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
    rows = error_vs_alpha(model)
    if rows:
        plot_error_vs_alpha(rows)
        plot_error_vs_alpha(rows, "figures/error_vs_alpha_regions.png", regions=True)

    # params, cells, t1, t21 = cost(model)
    # print("\n4. COST & INFERENCE")
    # print(f"   Operator parameters : {params:,}")
    # if cells:
    #     tot = sum(cells.values()) * 3
    #     print(f"   CFD grid values     : {tot:,} across {len(cells)} meshes (3 fields each)")
    # print(f"   Inference, 1 alpha  : {t1:.1f} ms (250k points, median of 10)")
    # print(f"   Inference, 5 alphas : {t21:.1f} ms (1.25M points, median of 10)")