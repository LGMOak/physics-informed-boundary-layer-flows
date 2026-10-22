"""
PINN(s) vs operator at one angle, against ONE OpenFOAM reference, with identical evaluation:
  1. field RMSE / NRMSE globally and in three regions (wall band, near wake, far field)
  2. where each model's L_inf error occurs
  3. integrated loads (Cd, Cd_p, Cd_v, Cl, Cm) vs the force-coefficient CSV, and surface Cp / Cf
  4. inference time (warm, synchronised, median)
Global NRMSE is dominated by the far field, so the regional errors and loads are the comparison that matters.
"""
import os
import time
import numpy as np
import torch
import pyvista as pv
import shapely
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.ticker import FormatStrFormatter

from naca_operator import ViscousOperator, generate_naca_polygon, device
from naca_pinn import ViscousPINN
from analysis import ring_geometry, foil_ring, cfd_loads, as_np, NU, XC, NEAR_WALL

ALPHA_MIN, ALPHA_MAX = -9.0, 9.0          # must match the operator's training range


# ---------------------------------------------------------------- reference + regions
def load_reference(vtk_path, X, Y):
    mesh = pv.read(vtk_path)
    c = mesh.cell_centers().points
    pts = np.column_stack((c[:, 0], c[:, 1]))
    U = griddata(pts, mesh.cell_data["U"][:, 0], (X, Y), method="linear")
    V = griddata(pts, mesh.cell_data["U"][:, 1], (X, Y), method="linear")
    P = griddata(pts, mesh.cell_data["p"], (X, Y), method="linear")
    return U, V, P

def region_masks(X, Y, poly, inside):
    d = shapely.distance(poly, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
    wall = (d < NEAR_WALL) & ~inside
    wake = (X >= 1.0) & (np.abs(Y) < 0.5) & ~wall & ~inside
    far = ~wall & ~wake & ~inside
    return {"global": ~inside, "wall band": wall, "near wake": wake, "far field": far}

def rmse(pred, truth, mask):
    m = mask & np.isfinite(pred) & np.isfinite(truth)
    return np.sqrt(np.mean((pred[m] - truth[m]) ** 2))

def linf(pred, truth, X, Y):
    e = np.abs(pred - truth)
    e[~np.isfinite(e)] = -1.0
    i = np.unravel_index(np.argmax(e), e.shape)
    return e[i], X[i], Y[i]


# ---------------------------------------------------------------- model evaluation
def predict(fn, x_t, y_t, shape):
    with torch.no_grad():
        return tuple(o.cpu().numpy().reshape(shape) for o in fn(x_t, y_t))

def time_ms(fn, x_t, y_t, repeats=10):
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (
        torch.xpu.synchronize if str(device).startswith("xpu") else (lambda: None))
    with torch.no_grad():
        fn(x_t, y_t)                                   # warmup
        ts = []
        for _ in range(repeats):
            sync(); t0 = time.perf_counter()
            _ = fn(x_t, y_t)[2].cpu()
            sync(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))

def surface_loads(fn, alpha_deg=0.0):
    """Cd, Cd_p, Cd_v, Cl, Cm and surface Cp / Cf from a model's own p and velocity gradients (same quadrature as analysis.py)."""
    xb, yb, _ = foil_ring()
    xm, ym, ds, nx, ny, tx, ty = ring_geometry(xb, yb)
    keep = xm < 0.998                                  # omit the blunt trailing-edge face
    xm, ym, ds, nx, ny, tx, ty = (a[keep] for a in (xm, ym, ds, nx, ny, tx, ty))
    xt = torch.tensor(xm, dtype=torch.float32, device=device).view(-1, 1).requires_grad_(True)
    yt = torch.tensor(ym, dtype=torch.float32, device=device).view(-1, 1).requires_grad_(True)
    u, v, p = fn(xt, yt)
    g = lambda f, x: torch.autograd.grad(f, x, torch.ones_like(f), retain_graph=True)[0]
    p, ux, uy, vx, vy = (as_np(a) for a in (p, g(u, xt), g(u, yt), g(v, xt), g(v, yt)))

    tvx = NU * (2 * ux * nx + (uy + vx) * ny)
    tvy = NU * ((uy + vx) * nx + 2 * vy * ny)
    tpx, tpy = -p * nx, -p * ny
    Fp = np.array([np.sum(tpx * ds), np.sum(tpy * ds)])
    Fv = np.array([np.sum(tvx * ds), np.sum(tvy * ds)])
    M = np.sum(((xm - XC) * (tpy + tvy) - ym * (tpx + tvx)) * ds)
    c, s = np.cos(np.deg2rad(alpha_deg)), np.sin(np.deg2rad(alpha_deg))
    axes = lambda F: (F[0] * c + F[1] * s, -F[0] * s + F[1] * c)       # (drag, lift) in wind axes
    Dp, Lp = axes(Fp)
    Dv, Lv = axes(Fv)
    return dict(Cd=2 * (Dp + Dv), Cd_p=2 * Dp, Cd_v=2 * Dv, Cl=2 * (Lp + Lv), Cm=2 * M,
                xm=xm, ym=ym, Cp=2 * p, Cf=2 * (tvx * tx + tvy * ty) * np.sign(tx + 1e-12))


# ---------------------------------------------------------------- plots
def plot_error_maps(X, Y, poly, truth, preds, alpha_deg):
    names = list(preds)
    titles = ["Streamwise Vel (u) Error", "Transverse Vel (v) Error", "Pressure (p) Error"]
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 4 * len(names)), sharex=True, sharey=True, squeeze=False)
    px, py = poly.exterior.xy
    for col in range(3):
        errs = {n: np.abs(preds[n][col] - truth[col]) for n in names}
        vmax = max(np.nanpercentile(e, 98) for e in errs.values())
        levels = np.linspace(0, vmax, 40)
        for row, n in enumerate(names):
            ax = axes[row, col]
            cf = ax.contourf(X, Y, errs[n], levels=levels, cmap="inferno", extend="max")
            ax.plot(px, py, color="white", linewidth=1.5); ax.fill(px, py, color="black")
            ax.set_aspect("equal")
            if row == 0: ax.set_title(titles[col], fontsize=13, fontweight="bold")
            if col == 0: ax.set_ylabel(f"{n}\n$y$", fontsize=12, fontweight="bold")
            if row == len(names) - 1: ax.set_xlabel("$x$", fontsize=12)
            cb = fig.colorbar(cf, ax=ax, location="right", shrink=0.8)
            cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    plt.suptitle(f"Absolute error against OpenFOAM (AoA = {alpha_deg:g} deg)", fontsize=16)
    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig("figures/pinn_vs_operator_error.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_surface(ref, loads, alpha_deg):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    up, lo = ref["y"] >= 0, ref["y"] < 0
    for k, key in enumerate(("Cp", "Cf")):
        ax[k].plot(ref["x"][up], ref[key][up], "k.", ms=3, label="OpenFOAM upper")
        ax[k].plot(ref["x"][lo], ref[key][lo], ".", color="grey", ms=3, label="OpenFOAM lower")
        for i, (n, r) in enumerate(loads.items()):
            top = r["ym"] >= 0
            ax[k].plot(r["xm"][top], r[key][top], color=f"C{i}", lw=1.2, label=f"{n} upper")
            ax[k].plot(r["xm"][~top], r[key][~top], color=f"C{i}", lw=1.2, ls="--")
        ax[k].set_xlabel("x"); ax[k].set_ylabel(key); ax[k].legend(fontsize=8)
    ax[0].invert_yaxis()
    fig.suptitle(f"Surface Cp and Cf, alpha = {alpha_deg:g} deg"); fig.tight_layout()
    fig.savefig("figures/pinn_vs_operator_surface.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- main comparison
def run(vtk_path, pinn_paths, op_path, alpha_deg=0.0, resolution=250,
        x_range=(-2.0, 5.0), y_range=(-3.0, 3.0)):
    assert alpha_deg == 0.0 or not pinn_paths, "the PINNs are single-angle (alpha = 0); compare at alpha = 0"
    X, Y = np.meshgrid(np.linspace(*x_range, resolution), np.linspace(*y_range, resolution))
    _, _, poly = generate_naca_polygon(num_points=600, m=0.0, p=0.0, t=0.12)
    inside = shapely.contains(poly, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
    truth = list(load_reference(vtk_path, X, Y))
    for gr in truth: gr[inside] = np.nan
    masks = region_masks(X, Y, poly, inside)
    x_t = torch.tensor(X.ravel(), dtype=torch.float32, device=device).view(-1, 1)
    y_t = torch.tensor(Y.ravel(), dtype=torch.float32, device=device).view(-1, 1)

    fns = {}
    for name, path in pinn_paths.items():
        m = ViscousPINN(Re=200).to(device)
        m.load_state_dict(torch.load(path, map_location=device)); m.eval()
        fns[name] = (lambda x, y, m=m: m(x, y))
    op = ViscousOperator(alpha_min_deg=ALPHA_MIN, alpha_max_deg=ALPHA_MAX).to(device)
    op.load_state_dict(torch.load(op_path, map_location=device)); op.eval()
    a_rad = float(np.deg2rad(alpha_deg))
    fns["Operator"] = lambda x, y: op(torch.full_like(x, a_rad).detach(), x, y)
    names = list(fns)

    preds = {}
    for n, fn in fns.items():
        out = predict(fn, x_t, y_t, X.shape)
        for gr in out: gr[inside] = np.nan
        preds[n] = out

    # 1. RMSE by region (NRMSE uses the global range of the CFD field, so regions are comparable)
    for k, fld in enumerate("uvp"):
        rng = np.nanmax(truth[k]) - np.nanmin(truth[k])
        print(f"\n{fld}: RMSE (and % of global CFD range {rng:.3f})")
        print(f"{'region':<11}{'points':>7}" + "".join(f"{n:>22}" for n in names))
        for reg, mask in masks.items():
            row = f"{reg:<11}{mask.sum():7d}"
            for n in names:
                r = rmse(preds[n][k], truth[k], mask)
                row += f"{r:13.4f} ({100 * r / rng:5.2f}%)"
            print(row)

    # 2. L_inf and where it occurs
    print("\nL_inf error [at (x, y)]")
    for k, fld in enumerate("uvp"):
        row = f"{fld:<4}"
        for n in names:
            e, xx, yy = linf(preds[n][k], truth[k], X, Y)
            row += f"{n}: {e:.4f} [{xx:+.2f},{yy:+.2f}]   "
        print(row)

    # 3. Loads and surface quantities
    ref = cfd_loads(alpha_deg)
    loads = {n: surface_loads(fn, alpha_deg) for n, fn in fns.items()}
    print(f"\nLoads (wind axes), value (model - OpenFOAM)")
    print(f"{'':<8}{'OpenFOAM':>10}" + "".join(f"{n:>24}" for n in names))
    for key, rk in (("Cd", "Cd"), ("Cd_p", "Cd_p"), ("Cd_v", "Cd_v"), ("Cl", "Cl"), ("Cm", "Cm")):
        row = f"{key:<8}{ref[rk]:10.4f}"
        for n in names:
            row += f"{loads[n][key]:13.4f} ({loads[n][key] - ref[rk]:+8.4f})"
        print(row)
    if "x" in ref:
        plot_surface(ref, loads, alpha_deg)

    # 4. Timing, same protocol for every model
    print(f"\nInference ({resolution}x{resolution} points, warm, synchronised, median of 10)")
    for n, fn in fns.items():
        print(f"  {n:<24}{time_ms(fn, x_t, y_t):8.1f} ms")

    plot_error_maps(X, Y, poly, truth, preds, alpha_deg)
    print("Saved figures/pinn_vs_operator_error.png (and _surface.png if surface CSV exists)")


if __name__ == "__main__":
    VTK_PATH = "results/run_alpha_0.vtk"
    PINNS = {
        "PINN": "data/viscous_pinn_0012_Re200_full_coverage.pth",
    }
    OPERATOR = "data/operator_minibatch_0012.pth"
    run(VTK_PATH, PINNS, OPERATOR, alpha_deg=0.0)