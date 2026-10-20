import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from scipy.interpolate import griddata
from matplotlib.ticker import FormatStrFormatter
import shapely

from naca_operator import (ViscousOperator, generate_naca_polygon, device,
                            generate_collocation_points, generate_outer_boundaries,
                            compute_loss)

REFERENCE_VELOCITY = 1.0
REFERENCE_PRESSURE = 0.5 * REFERENCE_VELOCITY ** 2

VTK_FILES = {
    -9.0: "data/airfoil_alpha_-9.vtk",
    -6.0: "data/airfoil_alpha_-6.vtk",
    -3.0: "data/airfoil_alpha_-3.vtk",
     0.0: "data/airfoil_alpha_0.vtk",
     3.0: "data/airfoil_alpha_-3.vtk",
     6.0: "data/airfoil_alpha_6.vtk",
    9.0: "data/airfoil_alpha_9.vtk",
}

# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
# Model-native frame: foil fixed at 0 deg, inflow = (cos(alpha), sin(alpha)).
# Wind-tunnel frame:   inflow fixed at (1, 0), foil tilted by -alpha.
# The map model-frame -> wt-frame is a rigid rotation by -alpha (rotates the
# model's inflow vector (cos a, sin a) onto (1, 0)). It applies identically
# to spatial points and to vector fields (u, v).

def rotate_xy(x, y, theta):
    """Rotate coordinates (or a vector field) by theta (radians)."""
    xr = x * np.cos(theta) - y * np.sin(theta)
    yr = x * np.sin(theta) + y * np.cos(theta)
    return xr, yr


def _airfoil_outline(m, p, t, num_points=600):
    _, _, poly = generate_naca_polygon(num_points=num_points, m=m, p=p, t=t)
    return poly


def _draw_airfoil(ax, poly, alpha_deg=0.0):
    """Draws the foil as it appears in the wind-tunnel frame at this alpha
    (i.e. rotated by -alpha relative to its model-native pose)."""
    px, py = np.array(poly.exterior.xy)
    theta = np.deg2rad(-alpha_deg)
    px_rot, py_rot = rotate_xy(px, py, theta)
    ax.plot(px_rot, py_rot, color='black', linewidth=1.0)
    ax.fill(px_rot, py_rot, color='white', zorder=5)


def evaluate_operator_wt_frame(model, alpha_deg, x_wt, y_wt, poly):
    """
    Pull-back evaluation: x_wt, y_wt are a FIXED, axis-aligned query grid in
    the wind-tunnel frame (flow horizontal, foil tilts with alpha). For each
    query point we rotate into the model-native frame (foil at 0, inflow
    tilted) to evaluate the network, then rotate the resulting velocity
    vector back into the wt frame. Unlike rotating an already-evaluated
    rectangular grid, this always yields a clean full rectangle with no
    missing corners, because we choose where to query rather than where the
    old samples happened to land.

    Returns U, V, P on the wt grid (same shape as x_wt), with points inside
    the foil masked to NaN.
    """
    alpha = np.deg2rad(alpha_deg)
    shape = x_wt.shape

    # wt -> model frame is the inverse rotation, i.e. rotate by +alpha
    x_m, y_m = rotate_xy(x_wt, y_wt, alpha)

    x_flat, y_flat = x_m.flatten(), y_m.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)
    alpha_t = torch.full_like(x_t, float(alpha))

    with torch.no_grad():
        u_m, v_m, p_m = model(alpha_t, x_t, y_t)

    U_m = u_m.cpu().numpy().reshape(shape)
    V_m = v_m.cpu().numpy().reshape(shape)
    P = p_m.cpu().numpy().reshape(shape)

    # model -> wt frame is rotate by -alpha (same rotation as the geometry)
    U_wt, V_wt = rotate_xy(U_m, V_m, -alpha)

    # mask points that fall inside the foil, tested in the frame the
    # polygon is actually defined in (model-native, i.e. x_m, y_m)
    test_pts = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_pts).reshape(shape)
    for grid in (U_wt, V_wt, P):
        grid[is_inside] = np.nan

    return U_wt, V_wt, P


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def nrmse(pred, truth, mode='range'):
    """NRMSE over non-NaN entries. mode='range' normalizes by (max-min) of
    truth (standard, robust choice when the field can be ~0, e.g. v and p
    here); mode='std' normalizes by std(truth) instead."""
    mask = ~(np.isnan(pred) | np.isnan(truth))
    err = pred[mask] - truth[mask]
    rmse = np.sqrt(np.mean(err ** 2))
    if mode == 'range':
        denom = np.nanmax(truth[mask]) - np.nanmin(truth[mask])
    elif mode == 'std':
        denom = np.nanstd(truth[mask])
    else:
        raise ValueError(mode)
    return rmse, rmse / (denom + 1e-12)


def compute_field_metrics(model, alpha_deg, vtk_path, m=0.0, p=0.0, t=0.12,
                          resolution=250, x_range=(-2, 5.0), y_range=(-3, 3)):
    """
    Evaluates model vs. an OpenFOAM VTK at a single alpha, on a fixed
    axis-aligned grid in the MODEL-NATIVE frame (no rotation - this is the
    frame the VTK data was generated in, matching model's rotate-the-inflow
    convention). Rotation is a visualization choice only; metrics are
    computed here on the native, unrotated grid to avoid interpolation
    error from resampling onto a rotated grid.

    Returns a dict of {field: (rmse, nrmse)} plus the raw grids for plotting.
    """
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]
    U_foam = mesh.cell_data['U']
    u_foam_data, v_foam_data = U_foam[:, 0], U_foam[:, 1]
    p_foam_data = mesh.cell_data['p']

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    points = np.column_stack((x_foam, y_foam))
    U_foam_grid = griddata(points, u_foam_data, (X, Y), method='linear')
    V_foam_grid = griddata(points, v_foam_data, (X, Y), method='linear')
    P_foam_grid = griddata(points, p_foam_data, (X, Y), method='linear')

    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)
    alpha_t = torch.full_like(x_t, float(np.deg2rad(alpha_deg)))

    with torch.no_grad():
        u_pred, v_pred, p_pred = model(alpha_t, x_t, y_t)

    U_pred_grid = u_pred.cpu().numpy().reshape(X.shape)
    V_pred_grid = v_pred.cpu().numpy().reshape(X.shape)
    P_pred_grid = p_pred.cpu().numpy().reshape(X.shape)

    poly = _airfoil_outline(m, p, t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_points).reshape(X.shape)
    for grid in [U_foam_grid, V_foam_grid, P_foam_grid, U_pred_grid, V_pred_grid, P_pred_grid]:
        grid[is_inside] = np.nan

    metrics = {
        'u': nrmse(U_pred_grid, U_foam_grid),
        'v': nrmse(V_pred_grid, V_foam_grid),
        'p': nrmse(P_pred_grid, P_foam_grid),
    }

    grids = {
        'X': X, 'Y': Y, 'poly': poly,
        'U_foam': U_foam_grid, 'V_foam': V_foam_grid, 'P_foam': P_foam_grid,
        'U_pred': U_pred_grid, 'V_pred': V_pred_grid, 'P_pred': P_pred_grid,
    }
    return metrics, grids


def build_vtk_dict(openfoam_dir):
    """
    Scans openfoam_dir for files matching 'openFOAM_Re_{re_value}_alpha_{a}.vtk'
    and returns {alpha_deg: path}. Only picks up the alpha-sweep-at-fixed-Re
    files - ignores the alpha=0-fixed, Re-sweep files (e.g.
    'openFOAM_1286_Re_200.vtk') since those vary Re, not alpha, and aren't
    matched by this pattern.
    """
    import re as _re
    pattern = _re.compile(rf"run_alpha_(-?\d+)\.vtk$")
    vtk_dict = {}
    for fname in os.listdir(openfoam_dir):
        match = pattern.match(fname)
        if match:
            alpha_deg = float(match.group(1))
            vtk_dict[alpha_deg] = os.path.join(openfoam_dir, fname)
    if not vtk_dict:
        raise FileNotFoundError(f"No files matching the pattern found in {openfoam_dir}")
    return vtk_dict


def evaluate_metrics_across_alphas(model_path, alpha_min_deg=-6.0, alpha_max_deg=6.0,
                                   vtk_dict=None, m=0.0, p=0.0, t=0.12,
                                   resolution=250, x_range=(-2, 5.0), y_range=(-3, 3)):
    """
    Loops over every alpha in vtk_dict, computes RMSE/NRMSE per field
    against the OpenFOAM ground truth at that alpha, and buckets each alpha
    into one of three regimes relative to training:
      - trained:       alpha was in VTK_FILES (wall-pressure supervised)
      - interpolation:  untrained, but inside [alpha_min_deg, alpha_max_deg]
      - extrapolation:  untrained, and outside the training alpha range
    These are genuinely different claims (interpolation quality vs.
    extrapolation quality), so they're reported separately rather than
    pooled into one "untrained" number.
    """
    vtk_dict = vtk_dict or VTK_FILES

    model = ViscousOperator(alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    trained_alphas = set(VTK_FILES.keys())

    def regime(alpha_deg):
        if alpha_deg in trained_alphas:
            return "trained"
        if alpha_min_deg <= alpha_deg <= alpha_max_deg:
            return "interp"
        return "extrap"

    all_metrics = {}

    print(f"{'alpha':>7} | {'regime':>8} | {'u RMSE':>9} {'u NRMSE':>9} | "
          f"{'v RMSE':>9} {'v NRMSE':>9} | {'p RMSE':>9} {'p NRMSE':>9}")
    print("-" * 94)

    for alpha_deg, vtk_path in sorted(vtk_dict.items()):
        metrics, _ = compute_field_metrics(model, alpha_deg, vtk_path, m=m, p=p, t=t,
                                           resolution=resolution, x_range=x_range, y_range=y_range)
        all_metrics[alpha_deg] = metrics
        (ru, nu), (rv, nv), (rp, np_) = metrics['u'], metrics['v'], metrics['p']
        print(f"{alpha_deg:7.1f} | {regime(alpha_deg):>8} | {ru:9.5f} {nu:9.4f} | "
              f"{rv:9.5f} {nv:9.4f} | {rp:9.5f} {np_:9.4f}")

    print("-" * 94)
    for bucket in ("trained", "interp", "extrap"):
        bucket_alphas = [a for a in all_metrics if regime(a) == bucket]
        if not bucket_alphas:
            continue
        print(f"\n[{bucket}] {len(bucket_alphas)} alpha(s): {sorted(bucket_alphas)}")
        for field in ('u', 'v', 'p'):
            nrmses = [all_metrics[a][field][1] for a in bucket_alphas]
            print(f"  {field} NRMSE: min={min(nrmses):.4f}  mean={np.mean(nrmses):.4f}  max={max(nrmses):.4f}")

    return all_metrics


# ---------------------------------------------------------------------------
# PDE-residual-only sweep (no ground truth needed) - useful at intermediate,
# untrained alphas where you don't have OpenFOAM to compare against.
# ---------------------------------------------------------------------------

def evaluate_alpha_sweep(model_path, tag, m=0.0, p=0.0, t=0.12,
                         alpha_min=-5.0, alpha_max=5.0, n_test=10,
                         n_coloc=20000, n_bnd=2000, n_outer=6000):
    """
    NOTE: largely superseded once you have real OpenFOAM ground truth across
    the alpha range (see evaluate_metrics_across_alphas) - this is a
    ground-truth-free proxy, kept only as an optional extra diagnostic.
    n_coloc is deliberately smaller than training (20k vs 60k) because the
    triple-nested autograd here (grad of grad of grad, for dddf-style terms)
    is expensive and XPU's level-zero backend can drop the device under
    sustained heavy graphs (UR_RESULT_ERROR_DEVICE_LOST). Each alpha is
    wrapped so one crash doesn't kill the whole sweep.
    """
    alpha_min_rad, alpha_max_rad = np.deg2rad(alpha_min), np.deg2rad(alpha_max)

    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    x_bnd, y_bnd, airfoil_poly = generate_naca_polygon(n_bnd, m, p, t)
    x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(n_outer)
    x_coloc, y_coloc = generate_collocation_points(n_coloc, airfoil_poly)
    x_slip, y_slip = torch.cat([x_ceil, x_floor]), torch.cat([y_ceil, y_floor])

    test_alphas = torch.linspace(alpha_min_rad, alpha_max_rad, steps=n_test).to(device)
    val_losses_by_alpha = []
    total_val_loss = 0.0
    n_ok = 0

    for val_alpha in test_alphas:
        a = val_alpha.item()
        deg = np.rad2deg(a)
        try:
            alpha_coloc = torch.full((x_coloc.shape[0], 1), a, device=device)
            alpha_bnd = torch.full((x_bnd.shape[0], 1), a, device=device)
            alpha_in = torch.full((x_in.shape[0], 1), a, device=device)
            alpha_slip = torch.full((x_slip.shape[0], 1), a, device=device)
            alpha_out = torch.full((x_out.shape[0], 1), a, device=device)

            val_loss, val_terms = compute_loss(
                model, alpha_coloc, x_coloc, y_coloc,
                alpha_in, x_in, y_in,
                alpha_slip, x_slip, y_slip,
                alpha_out, x_out, y_out,
                alpha_bnd, x_bnd, y_bnd
            )
            near_trained = min(abs(deg - ta) for ta in VTK_FILES.keys()) < 0.5
            flag = "  <- trained AoA" if near_trained else ""
            print(f"alpha = {deg:5.2f} deg | Loss: {val_loss.item():.6f} | PDE: {val_terms['PDE']:.5f}{flag}")
            total_val_loss += val_loss.item()
            val_losses_by_alpha.append((deg, val_loss.item()))
            n_ok += 1
        except RuntimeError as e:
            print(f"alpha = {deg:5.2f} deg | SKIPPED (device error: {e})")
        finally:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not val_losses_by_alpha:
        print("All alphas failed - device may need a process restart.")
        return None

    val_losses_by_alpha.sort(key=lambda pair: pair[1])
    best_alpha, best_loss = val_losses_by_alpha[0]
    worst_alpha, worst_loss = val_losses_by_alpha[-1]
    mean_loss = total_val_loss / n_ok

    print(f"\n--- PDE-residual sweep summary ({tag}), {n_ok}/{n_test} alphas succeeded ---")
    print(f"Best  case: alpha={best_alpha:5.2f} deg | Loss: {best_loss:.6f}")
    print(f"Worst case: alpha={worst_alpha:5.2f} deg | Loss: {worst_loss:.6f}")
    print(f"Mean  case: {mean_loss:.6f}")

    return {'best': (best_alpha, best_loss), 'worst': (worst_alpha, worst_loss), 'mean': mean_loss}


# ---------------------------------------------------------------------------
# 1. Field sweep across AoA, wind-tunnel frame (foil rotates, flow horizontal)
# ---------------------------------------------------------------------------

def plot_field_sweep(model_path, alpha_list, tag, m=0.0, p=0.0, t=0.12,
                     alpha_min=-5.0, alpha_max=5.0,
                     x_range=(-2, 5.0), y_range=(-3, 3),
                     resolution=200, save_dir='figures'):
    """
    Evaluates the operator at several AoA and plots u, v, p in the
    wind-tunnel frame (flow always horizontal, foil visibly tilts with
    alpha) using the pull-back method in evaluate_operator_wt_frame - a
    fixed rectangular grid every time, no missing corners.
    """
    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    poly = _airfoil_outline(m, p, t)

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    fields_by_alpha = {}
    for alpha_deg in alpha_list:
        fields_by_alpha[alpha_deg] = evaluate_operator_wt_frame(model, alpha_deg, X, Y, poly)

    n = len(alpha_list)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n), sharex=True, sharey=True)
    if n == 1:
        axes = axes[None, :]

    col_titles = ['Streamwise velocity (u)', 'Transverse velocity (v)', 'Pressure (p)']
    cmaps = ['RdYlBu_r', 'RdBu_r', 'coolwarm']
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=13, fontweight='bold')

    for row, alpha_deg in enumerate(alpha_list):
        U, V, P = fields_by_alpha[alpha_deg]

        for col, (field, cmap) in enumerate(zip((U, V, P), cmaps)):
            vmax = np.nanmax(np.abs(field)) if col != 0 else np.nanmax(field)
            vmin = np.nanmin(field) if col == 0 else -vmax

            cf = axes[row, col].contourf(X, Y, field, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=axes[row, col], shrink=0.85)

            _draw_airfoil(axes[row, col], poly, alpha_deg=alpha_deg)
            axes[row, col].set_aspect('equal')
            axes[row, col].set_xlim(*x_range)
            axes[row, col].set_ylim(*y_range)

        axes[row, 0].set_ylabel(f"AoA = {alpha_deg:.1f}°\n$y$", fontsize=11)

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$')

    os.makedirs(save_dir, exist_ok=True)
    out_path = f'{save_dir}/field_sweep_aoa_{tag}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 2. Operator vs OpenFOAM at fixed AoA - now reports NRMSE too, and can
#    optionally render the comparison in the wind-tunnel (rotated) frame.
# ---------------------------------------------------------------------------

def compare_foam_and_operator(vtk_path, model_path, test_alpha_deg, tag,
                              m=0.0, p=0.0, t=0.12,
                              alpha_min=-5.0, alpha_max=5.0,
                              resolution=200,
                              x_range=(-2, 5.0), y_range=(-3, 3),
                              save_dir='figures'):
    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Computing metrics for alpha={test_alpha_deg} deg...")
    metrics, grids = compute_field_metrics(model, test_alpha_deg, vtk_path, m=m, p=p, t=t,
                                           resolution=resolution, x_range=x_range, y_range=y_range)
    for field in ('u', 'v', 'p'):
        r, n = metrics[field]
        print(f"  {field}: RMSE={r:.5f}  NRMSE(range)={n:.4f}")

    X, Y, poly = grids['X'], grids['Y'], grids['poly']
    fields = [
        (grids['U_foam'], grids['U_pred'], 'Streamwise Velocity (u)', 'RdYlBu_r', metrics['u']),
        (grids['V_foam'], grids['V_pred'], 'Transverse Velocity (v)', 'RdBu_r', metrics['v']),
        (grids['P_foam'], grids['P_pred'], 'Pressure (p)', 'coolwarm', metrics['p']),
    ]
    poly_x, poly_y = poly.exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0], ['OpenFOAM (Truth)', f'Operator (AoA={test_alpha_deg:.0f}°)', 'Abs. Error']):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (foam, pred, title, cmap, (rmse, nrmse_val)) in enumerate(fields):
        err = np.abs(foam - pred)
        vmin = np.nanmin([foam, pred])
        vmax = np.nanmax([foam, pred])
        field_levels = np.linspace(vmin, vmax, 51)

        axes[i, 0].contourf(X, Y, foam, levels=field_levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        axes[i, 0].set_ylabel(f"{title}\nNRMSE={nrmse_val:.3f}\n$y$", fontsize=11)

        cf1 = axes[i, 1].contourf(X, Y, pred, levels=field_levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        cb1 = fig.colorbar(cf1, ax=axes[i, 1], location='right', shrink=0.8)
        cb1.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

        err_vmax = np.nanpercentile(err, 99)
        err_levels = np.linspace(0, err_vmax, 51)
        cf2 = axes[i, 2].contourf(X, Y, err, levels=err_levels, cmap='inferno',
                                  vmin=0, vmax=err_vmax, extend='max')
        cb2 = fig.colorbar(cf2, ax=axes[i, 2], location='right', shrink=0.8, label='Abs. Error')
        cb2.ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))

        for j in range(3):
            axes[i, j].plot(poly_x, poly_y, color='black', linewidth=1.5)
            axes[i, j].fill(poly_x, poly_y, color='white')
            axes[i, j].set_aspect('equal')

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$', fontsize=12)

    os.makedirs(save_dir, exist_ok=True)
    out_path = f'{save_dir}/operator_vs_foam_aoa_{tag}_a{int(test_alpha_deg)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()

    return metrics


if __name__ == "__main__":
    TAG = "0012"
    ALPHA_MIN, ALPHA_MAX = -6.0, 6.0
    MODEL_PATH = f"data/operator_minibatch_0012.pth"

    # 1. Metrics vs ground truth at EVERY alpha you have Re=200 OpenFOAM for
    #    (trained -6/0/6, interpolation -4/-2/2/4, extrapolation -10/-8/8/10).
    #    Point OPENFOAM_DIR at wherever your Re_200 alpha-sweep VTKs live.
    OPENFOAM_DIR = "openFOAM/results"  # <-- update if different
    full_vtk_dict = build_vtk_dict(OPENFOAM_DIR)
    evaluate_metrics_across_alphas(MODEL_PATH, alpha_min_deg=ALPHA_MIN, alpha_max_deg=ALPHA_MAX,
                                   vtk_dict=full_vtk_dict)

    # 2. (Optional) PDE-residual-only sweep - now largely superseded by step 1
    #    since you have real ground truth densely across alpha. Uncomment if
    #    you want the extra physics-consistency diagnostic; hardened against
    #    XPU device-lost crashes but still heavier than step 1.
    # evaluate_alpha_sweep(MODEL_PATH, tag=TAG, alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX, n_test=13)

    # 3. Rotated-foil field sweep for the thesis/presentation figure.
    plot_field_sweep(MODEL_PATH, alpha_list=[-6.0, -3.0, 0.0, 3.0, 6.0], tag=TAG,
                     m=0.0, p=0.0, t=0.12, alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX)

    # 4. Detailed OpenFOAM-vs-operator comparison with NRMSE annotated,
    trained_alphas = [-6.0, 0.0, 6.0]

    for alpha_deg in trained_alphas:
        # Pull the VOLUME vtk path from the dictionary generated in Step 1
        vtk_path = full_vtk_dict[alpha_deg]

        compare_foam_and_operator(
            vtk_path=vtk_path,
            model_path=MODEL_PATH,
            test_alpha_deg=alpha_deg,
            tag=TAG,
            m=0.0, p=0.0, t=0.12,
            alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX,
            resolution=250,
        )