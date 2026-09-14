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
                           compute_loss, VTK_FILES)

REFERENCE_VELOCITY = 1.0
REFERENCE_PRESSURE = 0.5 * REFERENCE_VELOCITY ** 2


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
def rotate_xy(x, y, theta):
    """Rotate coordinates (or a vector field) by theta (radians)."""
    xr = x * np.cos(theta) - y * np.sin(theta)
    yr = x * np.sin(theta) + y * np.cos(theta)
    return xr, yr


def _airfoil_outline(m, p, t, num_points=600):
    _, _, poly = generate_naca_polygon(num_points=num_points, m=m, p=p, t=t)
    return poly


def _draw_airfoil(ax, poly, alpha_deg=0.0):
    """Draws the foil as it appears in the wind-tunnel frame at this alpha."""
    px, py = np.array(poly.exterior.xy)
    theta = np.deg2rad(-alpha_deg)
    px_rot, py_rot = rotate_xy(px, py, theta)
    ax.plot(px_rot, py_rot, color='black', linewidth=1.0)
    ax.fill(px_rot, py_rot, color='white', zorder=5)


# ---------------------------------------------------------------------------
# Evaluation Functions
# ---------------------------------------------------------------------------
def evaluate_operator_wt_frame(model, re_val, alpha_deg, x_wt, y_wt, poly):
    alpha = np.deg2rad(alpha_deg)
    shape = x_wt.shape

    # wt -> model frame
    x_m, y_m = rotate_xy(x_wt, y_wt, alpha)

    x_flat, y_flat = x_m.flatten(), y_m.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)
    alpha_t = torch.full_like(x_t, float(alpha))
    re_t = torch.full_like(x_t, float(re_val))

    with torch.no_grad():
        # Pass all 4 parameters to the 2D operator
        u_m, v_m, p_m = model(alpha_t, re_t, x_t, y_t)

    U_m = u_m.cpu().numpy().reshape(shape)
    V_m = v_m.cpu().numpy().reshape(shape)
    P = p_m.cpu().numpy().reshape(shape)

    # model -> wt frame
    U_wt, V_wt = rotate_xy(U_m, V_m, -alpha)

    # mask points inside foil
    test_pts = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_pts).reshape(shape)
    for grid in (U_wt, V_wt, P):
        grid[is_inside] = np.nan

    return U_wt, V_wt, P


def nrmse(pred, truth, mode='range'):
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


def compute_field_metrics(model, re_val, alpha_deg, vtk_path, m=0.0, p=0.0, t=0.12,
                          resolution=250, x_range=(-2, 5.0), y_range=(-3, 3)):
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
    re_t = torch.full_like(x_t, float(re_val))

    with torch.no_grad():
        u_pred, v_pred, p_pred = model(alpha_t, re_t, x_t, y_t)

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
    Regex extracts both Re and alpha from 'openFOAM_Re_{Re}_alpha_{a}.vtk'
    Returns {(re_val, alpha_deg): path}
    """
    import re as _re
    pattern = _re.compile(r"openFOAM_Re_(\d+(?:\.\d+)?)_alpha_(-?\d+(?:\.\d+)?)\.vtk$")
    vtk_dict = {}
    for fname in os.listdir(openfoam_dir):
        match = pattern.match(fname)
        if match:
            re_val = float(match.group(1))
            alpha_deg = float(match.group(2))
            vtk_dict[(re_val, alpha_deg)] = os.path.join(openfoam_dir, fname)
    if not vtk_dict:
        raise FileNotFoundError(f"No files matching the pattern found in {openfoam_dir}")
    return vtk_dict


def evaluate_metrics_across_alphas(model_path, alpha_min_deg=-6.0, alpha_max_deg=6.0,
                                   Re_min=200.0, Re_max=2000.0,
                                   vtk_dict=None, m=0.0, p=0.0, t=0.12,
                                   resolution=250, x_range=(-2, 5.0), y_range=(-3, 3)):
    model = ViscousOperator(alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg,
                            Re_min=Re_min, Re_max=Re_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Create a set of (Re, alpha) tuples from the imported training data list
    trained_anchors = set((r, a) for r, a, path in VTK_FILES)

    def regime(re_val, alpha_deg):
        if (re_val, alpha_deg) in trained_anchors:
            return "trained"
        if (Re_min <= re_val <= Re_max) and (alpha_min_deg <= alpha_deg <= alpha_max_deg):
            return "interp"
        return "extrap"

    all_metrics = {}

    print(f"{'Re':>6} | {'alpha':>7} | {'regime':>8} | {'u RMSE':>9} {'u NRMSE':>9} | "
          f"{'v RMSE':>9} {'v NRMSE':>9} | {'p RMSE':>9} {'p NRMSE':>9}")
    print("-" * 103)

    for (re_val, alpha_deg), vtk_path in sorted(vtk_dict.items()):
        metrics, _ = compute_field_metrics(model, re_val, alpha_deg, vtk_path, m=m, p=p, t=t,
                                           resolution=resolution, x_range=x_range, y_range=y_range)
        all_metrics[(re_val, alpha_deg)] = metrics
        (ru, nu), (rv, nv), (rp, np_) = metrics['u'], metrics['v'], metrics['p']
        print(f"{re_val:6.0f} | {alpha_deg:7.1f} | {regime(re_val, alpha_deg):>8} | {ru:9.5f} {nu:9.4f} | "
              f"{rv:9.5f} {nv:9.4f} | {rp:9.5f} {np_:9.4f}")

    print("-" * 103)
    for bucket in ("trained", "interp", "extrap"):
        bucket_pairs = [(r, a) for (r, a) in all_metrics if regime(r, a) == bucket]
        if not bucket_pairs:
            continue
        print(f"\n[{bucket}] {len(bucket_pairs)} flow condition(s).")
        for field in ('u', 'v', 'p'):
            nrmses = [all_metrics[(r, a)][field][1] for (r, a) in bucket_pairs]
            print(f"  {field} NRMSE: min={min(nrmses):.4f}  mean={np.mean(nrmses):.4f}  max={max(nrmses):.4f}")

    return all_metrics


def compare_foam_and_operator(vtk_path, model_path, re_val, test_alpha_deg, tag,
                              m=0.0, p=0.0, t=0.12,
                              alpha_min=-5.0, alpha_max=5.0, Re_min=200.0, Re_max=2000.0,
                              resolution=200,
                              x_range=(-2, 5.0), y_range=(-3, 3),
                              save_dir='figures'):
    model = ViscousOperator(alpha_min_deg=alpha_min, alpha_max_deg=alpha_max,
                            Re_min=Re_min, Re_max=Re_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Generating visual comparison for Re={re_val}, alpha={test_alpha_deg} deg...")
    metrics, grids = compute_field_metrics(model, re_val, test_alpha_deg, vtk_path, m=m, p=p, t=t,
                                           resolution=resolution, x_range=x_range, y_range=y_range)

    X, Y, poly = grids['X'], grids['Y'], grids['poly']
    fields = [
        (grids['U_foam'], grids['U_pred'], 'Streamwise Velocity (u)', 'RdYlBu_r', metrics['u']),
        (grids['V_foam'], grids['V_pred'], 'Transverse Velocity (v)', 'RdBu_r', metrics['v']),
        (grids['P_foam'], grids['P_pred'], 'Pressure (p)', 'coolwarm', metrics['p']),
    ]
    poly_x, poly_y = poly.exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0],
                       ['OpenFOAM (Truth)', f'Operator (Re={re_val:.0f}, AoA={test_alpha_deg:.0f}°)', 'Abs. Error']):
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
    out_path = f'{save_dir}/operator_vs_foam_aoa_{tag}_Re{int(re_val)}_a{int(test_alpha_deg)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close()


if __name__ == "__main__":
    TAG = "0012"
    ALPHA_MIN, ALPHA_MAX = -6.0, 6.0
    RE_MIN, RE_MAX = 200.0, 2000.0
    MODEL_PATH = f"data/operator_minibatch_{TAG}.pth"

    # 1. Metrics vs ground truth at ALL Re and Alpha conditions in the folder.
    OPENFOAM_DIR = "openFOAM/results"
    full_vtk_dict = build_vtk_dict(OPENFOAM_DIR)

    evaluate_metrics_across_alphas(MODEL_PATH, alpha_min_deg=ALPHA_MIN, alpha_max_deg=ALPHA_MAX,
                                   Re_min=RE_MIN, Re_max=RE_MAX,
                                   vtk_dict=full_vtk_dict)

    # 2. Detailed visual comparisons for a mix of trained anchors and validation points.
    cases_to_plot = [
        (200.0, 0.0),  # Trained baseline
        (2000.0, 6.0),  # Trained boundary
        (1000.0, 3.0),  # Pure interpolation (holdout)
        (600.0, 6.0),  # Re interpolation, Alpha boundary (holdout)
        (2500.0, 8.0)  # Full extrapolation (holdout)
    ]

    for re_val, alpha_deg in cases_to_plot:
        if (re_val, alpha_deg) in full_vtk_dict:
            compare_foam_and_operator(
                vtk_path=full_vtk_dict[(re_val, alpha_deg)],
                model_path=MODEL_PATH,
                re_val=re_val,
                test_alpha_deg=alpha_deg,
                tag=TAG,
                alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX,
                Re_min=RE_MIN, Re_max=RE_MAX,
                resolution=250
            )
        else:
            print(f"Skipping visualization for Re={re_val}, AoA={alpha_deg} (VTK not found)")