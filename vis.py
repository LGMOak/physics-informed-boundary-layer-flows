import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import pyvista as pv
from scipy.interpolate import griddata
from matplotlib.ticker import FormatStrFormatter
import shapely

from naca_operator import ViscousOperator, generate_naca_polygon, device

REFERENCE_VELOCITY = 1.0
REFERENCE_PRESSURE = 0.5 * REFERENCE_VELOCITY ** 2


def _airfoil_outline(m, p, t, num_points=600):
    _, _, poly = generate_naca_polygon(num_points=num_points, m=m, p=p, t=t)
    return poly


def _draw_airfoil(ax, poly):
    px, py = poly.exterior.xy
    ax.plot(px, py, color='black', linewidth=1.0)
    ax.fill(px, py, color='white', zorder=5)


# ---------------------------------------------------------------------------
# 1. Collocation weight plots
# ---------------------------------------------------------------------------

def plot_collocation_weights(coloc_npz_path, weights_npz_path, tag,
                              m=0.0, p=0.0, t=0.12,
                              x_range=(-1.5, 5.0), y_range=(-1.5, 1.5),
                              clamp_min=0.2, clamp_max=10.0,
                              save_dir='figures'):
    """
    Scatter the fixed collocation points, colored by their per-point residual
    weight, one panel per validation Re saved in weights_npz_path.

    These weights are NOT distance- or region-based: they're recomputed each
    training step from the local PDE residual magnitude at that point
    (see compute_loss in naca_operator.py), normalized to mean 1 and clamped
    to [clamp_min, clamp_max]. Any spatial structure you see (e.g. clustering
    near the foil or wake) is emergent from where the residual is largest,
    not something enforced directly.
    """
    coloc = np.load(coloc_npz_path)
    x, y = coloc['x'], coloc['y']

    weights = np.load(weights_npz_path)
    re_keys = sorted(weights.files, key=lambda k: int(k.split('_')[1]))

    poly = _airfoil_outline(m, p, t)

    n = len(re_keys)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.5), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    for ax, key in zip(axes, re_keys):
        w = weights[key]
        assert w.shape[0] == x.shape[0], (
            f"Weight array for {key} has {w.shape[0]} points, "
            f"but collocation set has {x.shape[0]}. Are these from the same run?"
        )
        sc = ax.scatter(x, y, c=w, s=1.5, alpha=0.6, cmap='inferno',
                         norm=LogNorm(vmin=clamp_min, vmax=clamp_max), rasterized=True)
        _draw_airfoil(ax, poly)
        ax.set_xlim(*x_range)
        ax.set_ylim(*y_range)
        ax.set_aspect('equal')
        re_val = key.split('_')[1]
        ax.set_title(f"Re = {re_val}")
        ax.set_xlabel('$x$')

    axes[0].set_ylabel('$y$')
    fig.colorbar(sc, ax=axes, location='right', shrink=0.8, label='Residual weight (clamped)')

    os.makedirs(save_dir, exist_ok=True)
    out_path = f'{save_dir}/coloc_weights_{tag}.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()

    # Quick saturation summary, since W_max/W_min pinned at the clamp bounds
    # for the whole run in your log is itself worth checking per-Re.
    for key in re_keys:
        w = weights[key]
        frac_hi = np.mean(w >= clamp_max * 0.999)
        frac_lo = np.mean(w <= clamp_min * 1.001)
        print(f"{key}: {frac_hi*100:5.2f}% of points pinned at max weight, "
              f"{frac_lo*100:5.2f}% pinned at min weight")


# ---------------------------------------------------------------------------
# 2. Field sweep across Re (no ground truth, pure operator output)
# ---------------------------------------------------------------------------

def plot_field_sweep(model_path, re_list, tag, m=0.0, p=0.0, t=0.12,
                      Re_min=200, Re_max=2000,
                      x_range=(-1.5, 5.0), y_range=(-1.5, 1.5),
                      resolution=200, save_dir='figures'):
    """
    Evaluate the trained operator at several Re values and plot u, v, p
    fields side by side, one row per Re. Purely a look at what the operator
    has learned across the parameter space -- no OpenFOAM comparison.
    """
    model = ViscousOperator(Re_min=Re_min, Re_max=Re_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    poly = _airfoil_outline(m, p, t)

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)
    x_flat, y_flat = X.flatten(), Y.flatten()

    test_pts = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_pts).reshape(X.shape)

    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    fields_by_re = {}
    with torch.no_grad():
        for re_val in re_list:
            re_t = torch.full_like(x_t, float(re_val))
            u, v, p_ = model(re_t, x_t, y_t)
            U = u.cpu().numpy().reshape(X.shape)
            V = v.cpu().numpy().reshape(X.shape)
            P = p_.cpu().numpy().reshape(X.shape)
            for grid in (U, V, P):
                grid[is_inside] = np.nan
            fields_by_re[re_val] = (U, V, P)

    n = len(re_list)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n), sharex=True, sharey=True)
    if n == 1:
        axes = axes[None, :]

    col_titles = ['Streamwise velocity (u)', 'Transverse velocity (v)', 'Pressure (p)']
    cmaps = ['RdYlBu_r', 'RdBu_r', 'coolwarm']
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=13, fontweight='bold')

    for row, re_val in enumerate(re_list):
        U, V, P = fields_by_re[re_val]
        for col, (field, cmap) in enumerate(zip((U, V, P), cmaps)):
            vmax = np.nanmax(np.abs(field)) if col != 0 else np.nanmax(field)
            vmin = np.nanmin(field) if col == 0 else -vmax
            cf = axes[row, col].contourf(X, Y, field, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=axes[row, col], shrink=0.85)
            _draw_airfoil(axes[row, col], poly)
            axes[row, col].set_aspect('equal')
        axes[row, 0].set_ylabel(f"Re = {re_val:.0f}\n$y$", fontsize=11)

    for ax in axes[-1, :]:
        ax.set_xlabel('$x$')

    os.makedirs(save_dir, exist_ok=True)
    out_path = f'{save_dir}/field_sweep_{tag}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 3. Operator vs OpenFOAM at a fixed Re (absolute error only)
# ---------------------------------------------------------------------------

def compare_foam_and_operator(vtk_path, model_path, Re, tag,
                               m=0.0, p=0.0, t=0.12,
                               Re_min=200, Re_max=2000,
                               resolution=200,
                               x_range=(-1.5, 5.0), y_range=(-1.5, 1.5),
                               save_dir='figures'):
    """
    Same structure as vis.py's compare_foam_and_pinn, but for the operator:
    the model takes (Re, x, y) instead of (x, y), so Re is fixed to a single
    value and broadcast across the grid. Absolute error only -- relative
    error is dropped here since v and p both cross zero across the domain,
    which makes relative error singular in exactly the wrong places rather
    than informative.
    """
    print("Loading OpenFOAM VTK data...")
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x_foam, y_foam = centers[:, 0], centers[:, 1]
    U_foam = mesh.cell_data['U']
    u_foam_data, v_foam_data = U_foam[:, 0], U_foam[:, 1]
    p_foam_data = mesh.cell_data['p']

    print("Loading operator model...")
    model = ViscousOperator(Re_min=Re_min, Re_max=Re_max).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    print("Interpolating OpenFOAM data onto grid...")
    points = np.column_stack((x_foam, y_foam))
    U_foam_grid = griddata(points, u_foam_data, (X, Y), method='linear')
    V_foam_grid = griddata(points, v_foam_data, (X, Y), method='linear')
    P_foam_grid = griddata(points, p_foam_data, (X, Y), method='linear')

    print(f"Evaluating operator at Re={Re} on grid...")
    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)
    re_t = torch.full_like(x_t, float(Re))

    with torch.no_grad():
        u_pred, v_pred, p_pred = model(re_t, x_t, y_t)

    U_pred_grid = u_pred.cpu().numpy().reshape(X.shape)
    V_pred_grid = v_pred.cpu().numpy().reshape(X.shape)
    P_pred_grid = p_pred.cpu().numpy().reshape(X.shape)

    poly = _airfoil_outline(m, p, t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(poly, test_points).reshape(X.shape)
    for grid in [U_foam_grid, V_foam_grid, P_foam_grid, U_pred_grid, V_pred_grid, P_pred_grid]:
        grid[is_inside] = np.nan

    Err_U = np.abs(U_foam_grid - U_pred_grid)
    Err_V = np.abs(V_foam_grid - V_pred_grid)
    Err_P = np.abs(P_foam_grid - P_pred_grid)

    fields = [
        (U_foam_grid, U_pred_grid, Err_U, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V_foam_grid, V_pred_grid, Err_V, 'Transverse Velocity (v)', 'RdBu_r'),
        (P_foam_grid, P_pred_grid, Err_P, 'Pressure (p)', 'coolwarm'),
    ]
    poly_x, poly_y = poly.exterior.xy

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True, sharey=True)
    for ax, col in zip(axes[0], ['OpenFOAM (Truth)', f'Operator (Re={Re:.0f})', 'Abs. Error']):
        ax.set_title(col, fontsize=14, fontweight='bold')

    for i, (foam, pred, err, title, cmap) in enumerate(fields):
        vmin = np.nanmin([foam, pred])
        vmax = np.nanmax([foam, pred])
        # Explicit level boundaries, not an integer count. With `levels=50`,
        # contourf computes the actual bands from each field's own data
        # range rather than from vmin/vmax, so truth and prediction (which
        # don't have identical min/max) get different discretizations even
        # though they nominally share a colorbar. Pinning levels to the
        # shared range fixes that.
        field_levels = np.linspace(vmin, vmax, 51)

        axes[i, 0].contourf(X, Y, foam, levels=field_levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        axes[i, 0].set_ylabel(title + '\n$y$', fontsize=12)

        cf1 = axes[i, 1].contourf(X, Y, pred, levels=field_levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        # Attach to the single prediction axis, not a two-axis span -- passing
        # a multi-axes list here is what was rendering as an inset overlay
        # instead of a clean side colorbar.
        cb1 = fig.colorbar(cf1, ax=axes[i, 1], location='right', shrink=0.8)
        cb1.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

        # Same fix for the error panel, and it matters more here: a handful
        # of severe outlier pixels (e.g. griddata extrapolation at the domain
        # edges) can push the *real* data max far above the 99th-percentile
        # cap. With an integer `levels`, contourf builds its bands from that
        # real max, so almost all 50 levels end up describing values above
        # your intended vmax -- the entire region you actually care about
        # (below the cap) can collapse into one or two flat color blocks.
        # That's what was producing the blocky, banded look in the pressure
        # panel. `extend='max'` sends anything above err_vmax to a distinct
        # "over" color instead of silently lumping it into the top band.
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
    out_path = f'{save_dir}/operator_vs_foam_{tag}_Re{int(Re)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")

    rmse_u = np.sqrt(np.nanmean(Err_U ** 2))
    rmse_v = np.sqrt(np.nanmean(Err_V ** 2))
    rmse_p = np.sqrt(np.nanmean(Err_P ** 2))
    print(f"RMSE  u: {rmse_u:.5f}   v: {rmse_v:.5f}   p: {rmse_p:.5f}")

    plt.show()


if __name__ == "__main__":
    TAG = "0012"
    RE_MIN, RE_MAX = 200, 2000
    MODEL_PATH = f"data/viscous_operator_{TAG}_Re{RE_MIN}_{RE_MAX}.pth"
    COLOC_NPZ = f"data/coloc_points_{TAG}_Re{RE_MIN}_{RE_MAX}.npz"
    WEIGHTS_NPZ = f"data/attention_weights_{TAG}_Re{RE_MIN}_{RE_MAX}.npz"

    plot_collocation_weights(COLOC_NPZ, WEIGHTS_NPZ, TAG, m=0.0, p=0.0, t=0.12)

    plot_field_sweep(MODEL_PATH, re_list=[200, 650, 1100, 1550, 2000], tag=TAG,
                      m=0.0, p=0.0, t=0.12, Re_min=RE_MIN, Re_max=RE_MAX)

    compare_foam_and_operator(
        vtk_path="data/openfoam_naca_case_1235.vtk",
        model_path=MODEL_PATH,
        Re=200.0,
        tag=TAG,
        m=0.0, p=0.0, t=0.12,
        Re_min=RE_MIN, Re_max=RE_MAX,
        resolution=250,
    )