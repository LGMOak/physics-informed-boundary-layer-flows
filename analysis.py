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
                           generate_outer_boundaries, device)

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


# --- 6. PDE and boundary-condition violation (soft constraints), per alpha ---
def residuals(model, alpha_deg, x, y, batch=10000):
    """Continuity and x/y-momentum residuals, same definitions as compute_pde_residuals in the training loss."""
    x, y = as_np(x), as_np(y)
    parts = []
    for i in range(0, len(x), batch):
        g = derivatives(model, alpha_deg, x[i:i + batch], y[i:i + batch], second=True)
        u, v = g["u"], g["v"]
        cont = g["ux"] + g["vy"]
        mx = u * g["ux"] + v * g["uy"] + g["px"] - NU * (g["uxx"] + g["uyy"])
        my = u * g["vx"] + v * g["vy"] + g["py"] - NU * (g["vxx"] + g["vyy"])
        parts.append([as_np(a) for a in (cont, mx, my)])
    return [np.concatenate(c) for c in zip(*parts)]


def bc_violation(model, alpha_deg, n_outer=6000):
    """RMS (and max for the wall) violation of each soft BC, on points that were not used in training
    (training used an 8000-point foil ring and a fixed outer-boundary sample). Velocities in units of U_inf = 1."""
    a = float(np.deg2rad(alpha_deg))
    xb, yb, _ = foil_ring()
    xw, yw = ring_geometry(xb, yb)[:2]                       # 600-point ring midpoints, includes the blunt TE face
    x_in, y_in, x_c, y_c, x_f, y_f, x_o, y_o = (as_np(t) for t in generate_outer_boundaries(n_outer))

    def vel(x, y):
        with torch.no_grad():
            xt, yt = to_tensor(x), to_tensor(y)
            u, v, _ = model(alpha_like(xt, alpha_deg), xt, yt)
        return as_np(u), as_np(v)

    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    u, v = vel(xw, yw)
    slip = np.hypot(u, v)
    u, v = vel(x_in, y_in)
    inlet = np.hypot(u - np.cos(a), v - np.sin(a))
    u, v = vel(np.r_[x_c, x_f], np.r_[y_c, y_f])
    side = np.hypot(u - np.cos(a), v - np.sin(a))
    g = derivatives(model, alpha_deg, x_o, y_o, second=False)
    return dict(wall_rms=rms(slip), wall_max=float(slip.max()), inlet_rms=rms(inlet), side_rms=rms(side),
                out_p=rms(as_np(g["p"])), out_ux=rms(as_np(g["ux"])), out_vx=rms(as_np(g["vx"])))


def physics_violation(model, alphas=EVAL_ALPHAS, n_pts=40000, seed=42, csv_path="figures/physics_violation.csv"):
    """Per-alpha table: near-wall |div u| and momentum residual (median, 99th pct) plus soft-BC violations.
    seed=42 draws the same near-body points as physics_table(), so the continuity numbers match it."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    _, _, poly = foil_ring()
    xn, yn = sample_near_body(poly, n_pts, rng)
    rows = []
    print("\n6. PDE AND BOUNDARY-CONDITION VIOLATION (near-wall band; velocities in units of U_inf)")
    print(f"   {'alpha':>6} {'regime':>10} | {'div med':>8} {'div p99':>8} | {'mom med':>8} {'mom p99':>8} | "
          f"{'wall rms':>8} {'wall max':>8} | {'inlet':>8} {'top/bot':>8} | {'out p':>8} {'out ux':>8} {'out vx':>8}")
    for a in alphas:
        c, mx, my = residuals(model, a, xn, yn)
        div, mom = np.abs(c), np.hypot(mx, my)
        r = dict(alpha=a, regime=regime(a), div_med=np.median(div), div_p99=np.percentile(div, 99),
                 mom_med=np.median(mom), mom_p99=np.percentile(mom, 99), **bc_violation(model, a))
        rows.append({k: (v if k == "regime" else float(v)) for k, v in r.items()})
        print(f"   {a:6.2f} {r['regime']:>10} | {r['div_med']:8.4f} {r['div_p99']:8.4f} | {r['mom_med']:8.4f} {r['mom_p99']:8.4f} | "
              f"{r['wall_rms']:8.4f} {r['wall_max']:8.4f} | {r['inlet_rms']:8.4f} {r['side_rms']:8.4f} | "
              f"{r['out_p']:8.4f} {r['out_ux']:8.4f} {r['out_vx']:8.4f}")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


VIOLATION_PANELS = [
    (r"Near-wall continuity $|\nabla\cdot\mathbf{u}|$", [("div_med", "median", "C0"), ("div_p99", "99th pct", "C1")]),
    (r"Near-wall momentum residual $|\mathbf{r}|$", [("mom_med", "median", "C0"), ("mom_p99", "99th pct", "C1")]),
    (r"No-slip on foil, $|\mathbf{u}|_{wall}$", [("wall_rms", "RMS", "C0"), ("wall_max", "max", "C1")]),
    (r"Freestream error $|\mathbf{u}-\mathbf{U}_\infty|$", [("inlet_rms", "inlet RMS", "C0"), ("side_rms", "top/bottom RMS", "C1")]),
    ("Outlet (RMS)", [("out_p", r"$p$", "C0"), ("out_ux", r"$\partial_x u$", "C1"), ("out_vx", r"$\partial_x v$", "C2")]),
]


def plot_physics_violation(rows, path="figures/physics_violation.png"):
    """One panel per constraint, log scale, tier markers as in plot_error_vs_alpha."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    ax = axes.ravel()
    al = [r["alpha"] for r in rows]
    for k, (title, series) in enumerate(VIOLATION_PANELS):
        for key, label, col in series:
            ax[k].plot(al, [r[key] for r in rows], color=col, lw=0.8, alpha=0.5, zorder=1, label=label)
            for tier in TIERS:
                s = [r for r in rows if r["regime"] == tier]
                if s:
                    ax[k].scatter([r["alpha"] for r in s], [r[key] for r in s], marker=MARKER[tier], s=30, zorder=2,
                                  facecolors=col if tier == "supervised" else "none", edgecolors=col)
        ax[k].set_yscale("log"); ax[k].set_title(title, fontsize=10); ax[k].grid(alpha=0.3, which="both")
        ax[k].legend(fontsize=7, loc="best")
        ax[k].set_xlabel(r"$\alpha$ (deg)")
    ax[5].axis("off")
    ax[5].legend(handles=[Line2D([], [], marker=MARKER[t], color="k", ls="", mfc="k" if t == "supervised" else "none",
                                 label=LABEL[t]) for t in TIERS], loc="center", fontsize=9, title="training at this angle")
    fig.suptitle(r"Soft-constraint violation vs $\alpha$ (velocities in units of $U_\infty$)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200); plt.close(fig)


def plot_residual_maps(model, alphas=(0.0, 5.25, 9.0), resolution=250, path="figures/residual_maps.png"):
    """Spatial |div u| (top) and momentum residual (bottom) in the model frame (foil at 0 deg, freestream at alpha),
    i.e. the frame and domain in which the PDE is actually enforced. Log colour scale."""
    from matplotlib.colors import LogNorm
    _, _, poly = foil_ring()
    X, Y = np.meshgrid(np.linspace(*X_RANGE, resolution), np.linspace(*Y_RANGE, resolution))
    inside = shapely.contains(poly, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
    px, py = poly.exterior.xy
    fig, axes = plt.subplots(2, len(alphas), figsize=(4.3 * len(alphas) + 1.0, 7.0), sharex=True, sharey=True, squeeze=False)
    norm = LogNorm(vmin=1e-4, vmax=1.0)
    for j, a in enumerate(alphas):
        c, mx, my = residuals(model, a, X.ravel(), Y.ravel())
        for i, f in enumerate((np.abs(c), np.hypot(mx, my))):
            f = np.ma.masked_where(inside.ravel() | ~np.isfinite(f), np.maximum(f, 1e-12)).reshape(X.shape)
            im = axes[i, j].pcolormesh(X, Y, f, norm=norm, cmap="inferno", shading="auto", rasterized=True)
            axes[i, j].fill(px, py, color="white", ec="k", lw=0.6)
            axes[i, j].set_aspect("equal")
            if i == 0: axes[i, j].set_title(rf"$\alpha={a:g}^\circ$ ({LABEL[regime(a)]})", fontsize=11)
            if i == 1: axes[i, j].set_xlabel("$x$")
            if j == 0: axes[i, j].set_ylabel(["$|\\nabla\\cdot\\mathbf{u}|$\n$y$", "$|\\mathbf{r}_{mom}|$\n$y$"][i])
    fig.colorbar(im, ax=axes, shrink=0.8, label="residual magnitude (log scale)")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def plot_error_composite(model, alphas=(0.0, 4.5, 6.75, 9.0), resolution=250, path="figures/error_composite.png"):
    """|operator - OpenFOAM| for u, v, p at several alphas with ONE colour scale per field, so growth with |alpha|
    is visible (the per-angle figures each autoscale). Default rows: supervised, residual-only, unseen, edge of range."""
    from vis import compute_field_metrics
    errs = {}
    for a in alphas:
        _, g = compute_field_metrics(model, a, f"{RESULTS}/run_alpha_{a:g}.vtk", m=M_, p=P_, t=T_,
                                     resolution=resolution, x_range=X_RANGE, y_range=Y_RANGE)
        errs[a] = [np.abs(g[f"{f.upper()}_pred"] - g[f"{f.upper()}_foam"]) for f in FIELDS]
        X, Y, poly = g["X"], g["Y"], g["poly"]
    vmax = [max(np.nanpercentile(errs[a][k], 99) for a in alphas) for k in range(3)]
    fig, axes = plt.subplots(len(alphas), 3, figsize=(12, 2.9 * len(alphas)), sharex=True, sharey=True, squeeze=False)
    px, py = poly.exterior.xy
    for i, a in enumerate(alphas):
        for k, f in enumerate(FIELDS):
            ax = axes[i, k]
            im = ax.pcolormesh(X, Y, errs[a][k], vmin=0, vmax=vmax[k], cmap="inferno", shading="auto", rasterized=True)
            ax.fill(px, py, color="white", ec="k", lw=0.6); ax.set_aspect("equal")
            if i == 0: ax.set_title(f"$|\\Delta {f}|$", fontsize=11)
            if k == 0: ax.set_ylabel(rf"$\alpha={a:g}^\circ$ ({LABEL[regime(a)]})" + "\n$y$")
            if i == len(alphas) - 1: ax.set_xlabel("$x$")
        # (colourbars added below, one per column)
    for k in range(3):
        fig.colorbar(axes[-1, k].collections[0], ax=axes[:, k], shrink=0.6, pad=0.02, extend="max")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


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
    pv_rows = physics_violation(model)
    plot_physics_violation(pv_rows)
    plot_residual_maps(model)
    plot_error_composite(model)
    rows = error_vs_alpha(model)
    if rows:
        plot_error_vs_alpha(rows)
        plot_error_vs_alpha(rows, "figures/error_vs_alpha_regions.png", regions=True)

    params, cells, t1, t21 = cost(model)
    print("\n4. COST & INFERENCE")
    print(f"   Operator parameters : {params:,}")
    if cells:
        tot = sum(cells.values()) * 3
        print(f"   CFD grid values     : {tot:,} across {len(cells)} meshes (3 fields each)")
    print(f"   Inference, 1 alpha  : {t1:.1f} ms (250k points, median of 10)")
    print(f"   Inference, 5 alphas : {t21:.1f} ms (1.25M points, median of 10)")