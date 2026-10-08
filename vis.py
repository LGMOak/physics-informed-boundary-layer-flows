"""
vis.py - evaluation figures for the viscous NACA PINN (unsupervised vs sparse vs full wall-pressure supervision).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import shapely
import torch
from scipy.interpolate import griddata

from naca_pinn import ViscousPINN, generate_naca_polygon, load_wall_pressure_values, device

# ----------------------------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------------------------
RE = 200.0
N_SPARSE = 15
FIGURES_DIR = "figures"
RESOLUTION = 250
X_RANGE, Y_RANGE = (-2.0, 5.0), (-3.0, 3.0)
NEAR_WALL = 0.15
TE_CUTOFF = 0.99
Q_INF = 0.5

AIRFOILS = {
    "0012": dict(m=0.0,  p=0.0, t=0.12, field="data/openFOAM_3497.vtk", surface="data/airfoil_3497.vtk"),
    "2412": dict(m=0.02, p=0.4, t=0.12, field="data/openFOAM_3715.vtk", surface="data/airfoil_3715.vtk"),
}

RUNS = {
    "Unsupervised": ("unsupervised", 0),
    f"Sparse": (f"sparse_{N_SPARSE}", N_SPARSE),
    "Full": ("full", None),
}
COLOURS = dict(zip(RUNS, ["tab:red", "tab:orange", "tab:blue"]))

FIELDS = ["u", "v", "p"]
REGIONS = ["Global field", "Near-wall band", "Surface (Cp)"]

os.makedirs(FIGURES_DIR, exist_ok=True)

# ----------------------------------------------------------------------------------------------
# HELPERS & REFERENCE DATA
# ----------------------------------------------------------------------------------------------
def checkpoint_path(cfg, suffix):
    tag = f"{int(cfg['m'] * 100)}{int(cfg['p'] * 10)}{int(cfg['t'] * 100):02d}"
    return f"data/viscous_pinn_{tag}_Re{int(RE)}_{suffix}_coverage.pth"

def load_model(path):
    model = ViscousPINN(Re=RE).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def predict(model, x, y):
    to_t = lambda a: torch.tensor(np.ravel(a), dtype=torch.float32).view(-1, 1).to(device)
    with torch.no_grad():
        u, v, p = model(to_t(x), to_t(y))
    return {"u": u.cpu().numpy().ravel(), "v": v.cpu().numpy().ravel(), "p": p.cpu().numpy().ravel()}

def nrmse(truth, pred, mask=None):
    valid = ~np.isnan(truth) & ~np.isnan(pred)
    if mask is not None:
        valid &= mask
    if not valid.any():
        return np.nan
    rng = truth[valid].max() - truth[valid].min()
    return np.sqrt(np.mean((truth[valid] - pred[valid]) ** 2)) / rng if rng > 0 else np.nan

def build_field_reference(cfg):
    mesh = pv.read(cfg["field"])
    pts = mesh.cell_centers().points[:, :2]
    U = mesh.cell_data["U"]
    data = {"u": U[:, 0], "v": U[:, 1], "p": np.asarray(mesh.cell_data["p"])}

    X, Y = np.meshgrid(np.linspace(*X_RANGE, RESOLUTION), np.linspace(*Y_RANGE, RESOLUTION))
    foam = {f: griddata(pts, data[f], (X, Y), method="linear") for f in FIELDS}

    _, _, poly = generate_naca_polygon(num_points=600, m=cfg["m"], p=cfg["p"], t=cfg["t"])
    grid_pts = shapely.points(X.ravel(), Y.ravel())
    inside = shapely.contains(poly, grid_pts).reshape(X.shape)
    dist = shapely.distance(poly, grid_pts).reshape(X.shape)
    for g in foam.values():
        g[inside] = np.nan

    return dict(X=X, Y=Y, foam=foam, poly=poly, inside=inside, dist=dist)

def build_surface_reference(cfg):
    mesh = pv.read(cfg["surface"])
    xy = np.round(mesh.cell_centers().points[:, :2], 8)
    p = np.asarray(mesh.cell_data["p"]).ravel()
    xy, ui = np.unique(xy, axis=0, return_index=True)
    p = p[ui]

    keep = xy[:, 0] < TE_CUTOFF
    xy, p = xy[keep], p[keep]

    surf = {}
    for side, mask in (("top", xy[:, 1] >= 0), ("bot", xy[:, 1] < 0)):
        order = np.argsort(xy[mask, 0])
        surf[f"x_{side}"] = xy[mask, 0][order]
        surf[f"y_{side}"] = xy[mask, 1][order]
        surf[f"cp_{side}"] = p[mask][order] / Q_INF
    return surf

# ----------------------------------------------------------------------------------------------
# EVALUATION
# ----------------------------------------------------------------------------------------------
def evaluate_run(model, field_ref, surf_ref):
    X, foam = field_ref["X"], field_ref["foam"]
    out = predict(model, X, field_ref["Y"])
    pred = {f: out[f].reshape(X.shape) for f in FIELDS}
    for g in pred.values():
        g[field_ref["inside"]] = np.nan
    err = {f: np.abs(foam[f] - pred[f]) for f in FIELDS}

    near_wall = field_ref["dist"] < NEAR_WALL

    cp_pred = {}
    for side in ("top", "bot"):
        cp_pred[side] = predict(model, surf_ref[f"x_{side}"], surf_ref[f"y_{side}"])["p"] / Q_INF
    cp_foam_all = np.concatenate([surf_ref["cp_top"], surf_ref["cp_bot"]])
    cp_pred_all = np.concatenate([cp_pred["top"], cp_pred["bot"]])
    cp_rmse = np.sqrt(np.mean((cp_foam_all - cp_pred_all) ** 2))

    metrics = {
        "Global field": nrmse(foam["p"], pred["p"]),
        "Near-wall band": nrmse(foam["p"], pred["p"], near_wall),
        "Surface (Cp)": cp_rmse / np.ptp(cp_foam_all),
        "Cp RMSE": cp_rmse,
    }

    # Calculate absolute error metrics for the table
    field_metrics = {}
    for f in FIELDS:
        valid_err = err[f][~np.isnan(err[f])]
        if len(valid_err) > 0:
            field_metrics[f] = {
                "RMSE": np.sqrt(np.mean(valid_err**2)),
                "99th": np.percentile(valid_err, 99),
                "L_inf": np.max(valid_err)
            }
        else:
            field_metrics[f] = {"RMSE": np.nan, "99th": np.nan, "L_inf": np.nan}

    return dict(pred=pred, err=err, cp=cp_pred, metrics=metrics, field_metrics=field_metrics)

# ----------------------------------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------------------------------
def plot_sensors(cfg, name):
    xb, yb, _ = generate_naca_polygon(num_points=600, m=cfg["m"], p=cfg["p"], t=cfg["t"])
    xb, yb = xb.cpu().numpy().ravel(), yb.cpu().numpy().ravel()
    xb, yb = np.append(xb, xb[0]), np.append(yb, yb[0])

    fig, axes = plt.subplots(1, len(RUNS), figsize=(5 * len(RUNS), 3), sharey=True, constrained_layout=True)
    for ax, (label, (_, n_sensors)) in zip(axes, RUNS.items()):
        ax.plot(xb, yb, "k-", lw=1.5)
        n = 0
        if n_sensors != 0:
            x_s, y_s, _ = load_wall_pressure_values(cfg["surface"], n_sensors=n_sensors)
            x_s, y_s = x_s.detach().cpu().numpy(), y_s.detach().cpu().numpy()
            ax.scatter(x_s, y_s, color="red", s=25, zorder=5)
            n = len(x_s)
        ax.set_title(f"{label}\n(n = {n})")
        ax.set_xlabel("$x/c$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$y$")
    fig.savefig(f"{FIGURES_DIR}/{name}_sensors.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

FIELD_META = [
    ("u", "Streamwise velocity $u$", "RdYlBu_r"),
    ("v", "Transverse velocity $v$", "RdBu_r"),
    ("p", "Pressure $p$", "coolwarm"),
]

def plot_fields(field_ref, res, label, suffix, name):
    """Appendix figures: locally scaled error charts to preserve topological detail."""
    X, Y = field_ref["X"], field_ref["Y"]
    px, py = field_ref["poly"].exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True, constrained_layout=True)
    for ax, col in zip(axes[0], ["OpenFOAM (truth)", "PINN", "Absolute error"]):
        ax.set_title(col, fontsize=14, fontweight="bold")

    for i, (key, title, cmap) in enumerate(FIELD_META):
        foam, pred, err = field_ref["foam"][key], res["pred"][key], res["err"][key]
        vmin, vmax = np.nanmin([foam, pred]), np.nanmax([foam, pred])

        axes[i, 0].contourf(X, Y, foam, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        cf = axes[i, 1].contourf(X, Y, pred, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=axes[i, :2], shrink=0.8)

        # Local max for appendix plots
        err_vmax = np.nanmax(err)
        err_levels = np.linspace(0, err_vmax, 50)

        ce = axes[i, 2].contourf(X, Y, err, levels=err_levels, cmap="magma", vmin=0, vmax=err_vmax, extend="max")
        fig.colorbar(ce, ax=axes[i, 2], shrink=0.8, label="Abs. error")

        axes[i, 0].set_ylabel(title + "\n$y$", fontsize=12)
        for ax in axes[i]:
            ax.fill(px, py, color="white")
            ax.plot(px, py, "k-", lw=1.2)
            ax.set_aspect("equal")

    for ax in axes[-1]:
        ax.set_xlabel("$x$", fontsize=12)
    fig.suptitle(f"NACA {name} - {label} (Local Error Scale)", fontsize=14)
    fig.savefig(f"{FIGURES_DIR}/{name}_fields_{suffix}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_error_comparison(field_ref, results, name):
    """Main text figure: 3x3 grid showing only absolute errors with unified color bars per row."""
    X, Y = field_ref["X"], field_ref["Y"]
    px, py = field_ref["poly"].exterior.xy

    # Only include labels that successfully evaluated
    labels = [lbl for lbl in RUNS.keys() if lbl in results]
    if not labels:
        return

    fig, axes = plt.subplots(3, len(labels), figsize=(5 * len(labels), 10), sharex=True, sharey=True, constrained_layout=True)
    if len(labels) == 1: axes = np.expand_dims(axes, axis=1)

    for ax, col in zip(axes[0], labels):
        ax.set_title(col, fontsize=14, fontweight="bold")

    for i, (key, title, _) in enumerate(FIELD_META):
        # Unify color scale across all methods for this specific variable
        err_vmax = max(np.nanmax(results[lbl]["err"][key]) for lbl in labels)
        err_levels = np.linspace(0, err_vmax, 50)

        for j, lbl in enumerate(labels):
            err = results[lbl]["err"][key]
            ce = axes[i, j].contourf(X, Y, err, levels=err_levels, cmap="plasma", vmin=0, vmax=err_vmax, extend="max")

            axes[i, j].fill(px, py, color="white")
            axes[i, j].plot(px, py, "k-", lw=1.2)
            axes[i, j].set_aspect("equal")

            if j == len(labels) - 1:
                fig.colorbar(ce, ax=axes[i, -1], shrink=0.8, label=f"{key} Abs. error")

        axes[i, 0].set_ylabel(title + "\n$y$", fontsize=12)

    for ax in axes[-1]:
        ax.set_xlabel("$x$", fontsize=12)

    fig.suptitle(f"NACA {name} - Absolute Error Comparison", fontsize=14)
    fig.savefig(f"{FIGURES_DIR}/{name}_error_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_cp(surf_ref, results, name):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [3, 1.5]})
    for col, (side, title) in enumerate([("top", "Upper surface"), ("bot", "Lower surface")]):
        x, cp_foam = surf_ref[f"x_{side}"], surf_ref[f"cp_{side}"]
        ax_cp, ax_err = axes[0, col], axes[1, col]

        ax_cp.plot(x, cp_foam, "k-", lw=2.5, label="OpenFOAM")
        ax_err.axhline(0, color="k", lw=1)
        for label, res in results.items():
            ax_cp.plot(x, res["cp"][side], color=COLOURS[label], lw=1.8, label=label)
            ax_err.plot(x, res["cp"][side] - cp_foam, color=COLOURS[label], lw=1.5)

        ax_cp.set_title(title, fontsize=13)
        ax_cp.invert_yaxis()
        ax_cp.grid(alpha=0.3)
        ax_err.grid(alpha=0.3)
        ax_err.set_xlabel("$x/c$")

    axes[0, 0].set_ylabel("$C_p$")
    axes[1, 0].set_ylabel("$C_p$ error")
    axes[0, 0].legend()
    fig.suptitle(f"NACA {name} - surface pressure coefficient", fontsize=14)
    fig.savefig(f"{FIGURES_DIR}/{name}_cp.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_summary(results, name):
    labels = list(results)
    x = np.arange(len(REGIONS))
    width = 0.8 / len(labels)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for i, label in enumerate(labels):
        vals = [results[label]["metrics"][r] * 100 for r in REGIONS]
        bars = ax.bar(x + (i - (len(labels) - 1) / 2) * width, vals, width, label=label, color=COLOURS[label])
        ax.bar_label(bars, fmt="%.2f%%", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(REGIONS, fontsize=11)
    ax.set_ylabel("Pressure NRMSE (%)")
    ax.set_title(f"NACA {name} - pressure error by region")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend()
    fig.savefig(f"{FIGURES_DIR}/{name}_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_error_vs_wall_distance(field_ref, results, name):
    edges = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.5])
    centres = np.sqrt(np.maximum(edges[:-1], 0.01) * edges[1:])
    dist = field_ref["dist"]

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for label, res in results.items():
        err = res["err"]["p"]
        rms = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (dist >= lo) & (dist < hi) & ~np.isnan(err)
            rms.append(np.sqrt(np.mean(err[m] ** 2)) if m.any() else np.nan)
        ax.plot(centres, rms, "o-", color=COLOURS[label], label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Distance from body surface (chords)")
    ax.set_ylabel("RMS pressure error")
    ax.set_title(f"NACA {name} - where the pressure error lives")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.savefig(f"{FIGURES_DIR}/{name}_error_wall.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def print_table(results, name):
    print(f"\n--- NACA {name}: Pressure NRMSE (normalized by region range) ---")
    print(f"{'Method':<18} | {'Global':>8} | {'Near-wall':>9} | {'Surface Cp':>10} | {'Cp RMSE':>8}")
    print("-" * 66)
    for label, res in results.items():
        m = res["metrics"]
        print(f"{label:<18} | {m['Global field'] * 100:>7.2f}% | {m['Near-wall band'] * 100:>8.2f}% | "
              f"{m['Surface (Cp)'] * 100:>9.2f}% | {m['Cp RMSE']:>8.4f}")

def print_error_metrics_table(results, name):
    print(f"\n--- NACA {name}: Absolute Error Field Metrics ---")
    print(f"{'Method':<15} | {'Field':<5} | {'RMSE':>10} | {'99th %':>10} | {'L_inf (Max)':>12}")
    print("-" * 64)
    for label, res in results.items():
        for f in FIELDS:
            m = res["field_metrics"][f]
            print(f"{label:<15} | {f:<5} | {m['RMSE']:10.5f} | {m['99th']:10.5f} | {m['L_inf']:12.5f}")
        print("-" * 64)

# ----------------------------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------------------------
def run_airfoil(name, cfg):
    print(f"\n{'=' * 50}\nEvaluating NACA {name}\n{'=' * 50}")
    plot_sensors(cfg, name)

    field_ref = build_field_reference(cfg)
    surf_ref = build_surface_reference(cfg)

    results = {}
    for label, (suffix, _) in RUNS.items():
        path = checkpoint_path(cfg, suffix)
        if not os.path.exists(path):
            print(f"Skipping {label}: {path} not found.")
            continue
        results[label] = evaluate_run(load_model(path), field_ref, surf_ref)
        # Generate the locally-scaled Truth vs PINN vs Error for the appendix
        plot_fields(field_ref, results[label], label, suffix, name)

    if not results:
        return

    # Generate the main-text unified error comparison figure
    plot_error_comparison(field_ref, results, name)

    plot_cp(surf_ref, results, name)
    plot_summary(results, name)
    plot_error_vs_wall_distance(field_ref, results, name)

    # Print the tables to the console
    print_table(results, name)
    print_error_metrics_table(results, name)


def inspect_vtk(file_path):
    print(f"\nInspecting: {file_path}")
    mesh = pv.read(file_path)

    # Print general mesh info
    print(mesh)

    # Print the specific names of the physical fields stored in the mesh
    print("\n--- Data Arrays ---")
    print("Point Data (Node values) :", mesh.point_data.keys())
    print("Cell Data  (Volume/Face) :", mesh.cell_data.keys())
    print("Field Data (Global metadata):", mesh.field_data.keys())


if __name__ == "__main__":
    # for airfoil_name, airfoil_cfg in AIRFOILS.items():
        # run_airfoil(airfoil_name, airfoil_cfg)

    inspect_vtk("data/openFOAM_3497.vtk")
    inspect_vtk("data/airfoil_3497.vtk")