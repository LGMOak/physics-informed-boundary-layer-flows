import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device


def plot_pde_residuals(model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=300,
                        le_x=0.0, te_x=1.0):
    print(f"Loading PINN model from {model_path}...")
    model = ViscousPINN(Re=Re).to(device)

    if not os.path.exists(model_path):
        print(f"Error: Could not find model at {model_path}. Run training first.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("Generating evaluation grid...")
    x_grid = np.linspace(-1.5, 5.0, resolution)
    y_grid = np.linspace(-1.5, 1.5, int(resolution * (3.0 / 6.5)))
    X, Y = np.meshgrid(x_grid, y_grid)

    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)

    print("Evaluating Physics Gradients...")
    u, v, press = model(x_flat, y_flat)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x_flat), grad(u, y_flat)
    v_x, v_y = grad(v, x_flat), grad(v, y_flat)
    p_x, p_y = grad(press, x_flat), grad(press, y_flat)
    u_xx, u_yy = grad(u_x, x_flat), grad(u_y, y_flat)
    v_xx, v_yy = grad(v_x, x_flat), grad(v_y, y_flat)

    inv_Re = 1.0 / Re

    # Keep SIGNED residuals for now -- abs() throws away the zero-crossing
    # information and is what produced the misleading starburst pattern.
    cont_signed = (u_x + v_y).detach().cpu().numpy().reshape(X.shape)
    mom_x_signed = (u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)).detach().cpu().numpy().reshape(X.shape)
    mom_y_signed = (u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)).detach().cpu().numpy().reshape(X.shape)

    print("Masking airfoil interior...")
    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    test_points = shapely.points(X.flatten(), Y.flatten())
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)

    for field in (cont_signed, mom_x_signed, mom_y_signed):
        field[is_inside] = np.nan

    cont, mom_x, mom_y = np.abs(cont_signed), np.abs(mom_x_signed), np.abs(mom_y_signed)

    # Combined scalar residual -- same quantity your loss/RAD sampling actually
    # weights on, so this is what should drive kernel decisions, not any one term alone.
    combined = cont ** 2 + mom_x ** 2 + mom_y ** 2

    # --- Quantitative summary: this is the number you actually need for kernel sizing ---
    print("\n" + "=" * 60)
    print(" RESIDUAL FIELD SUMMARY (combined = cont^2+momx^2+momy^2) ")
    print("=" * 60)
    flat = combined[~np.isnan(combined)]
    for pct in [50, 75, 90, 95, 99, 99.9]:
        print(f"  p{pct:<5}: {np.percentile(flat, pct):.6e}")
    print(f"  max   : {np.nanmax(combined):.6e}")
    print("=" * 60)

    # --- Distance-binned decay curve from LE and TE ---
    # This is the direct evidence for le_x_scale / near_body_scale, replacing
    # eyeballing the heatmap.
    dist_le = np.sqrt((X - le_x) ** 2 + Y ** 2)
    dist_te = np.sqrt((X - te_x) ** 2 + Y ** 2)
    dist_nearest_tip = np.minimum(dist_le, dist_te)

    bins = np.linspace(0, 3.0, 31)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    median_by_dist = np.full(len(bin_centers), np.nan)
    for i in range(len(bins) - 1):
        mask = (dist_nearest_tip >= bins[i]) & (dist_nearest_tip < bins[i + 1]) & ~np.isnan(combined)
        if mask.sum() > 5:
            median_by_dist[i] = np.median(combined[mask])

    print("\nMedian combined residual vs. distance from nearest LE/TE tip:")
    background = np.nanmedian(median_by_dist[bin_centers > 2.0]) if np.any(bin_centers > 2.0) else np.nan
    for d, val in zip(bin_centers, median_by_dist):
        if np.isnan(val):
            continue
        ratio = val / background if background and not np.isnan(background) else np.nan
        print(f"  dist={d:.2f} : median={val:.4e}   ({ratio:.1f}x background)" if not np.isnan(ratio)
              else f"  dist={d:.2f} : median={val:.4e}")

    # Find where it drops to within 2x of the far-field background -- a defensible
    # scale to set le_x_scale/near_body_scale from.
    if background and not np.isnan(background):
        below_2x = np.where(median_by_dist < 2 * background)[0]
        if len(below_2x) > 0:
            decay_dist = bin_centers[below_2x[0]]
            print(f"\n  --> Residual reaches ~2x background by distance {decay_dist:.3f} from LE/TE.")
            print(f"      Consider setting le_x_scale / near_body_scale near this value, not the current wider guess.")

    # --- Plot: percentile-based color scale instead of a fixed 1e-4 floor ---
    print("\nGenerating heatmaps...")
    vmin = np.nanpercentile(combined, 10)   # this run's actual noise floor
    vmax = np.nanpercentile(combined, 99.9)

    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True,
                              gridspec_kw={'height_ratios': [1, 1, 1, 0.8]})
    fields = [
        (cont, 'Continuity Residual |abs|', 'magma'),
        (mom_x, 'X-Momentum Residual |abs|', 'inferno'),
        (mom_y, 'Y-Momentum Residual |abs|', 'inferno'),
    ]
    poly_x, poly_y = airfoil_poly.exterior.xy

    for i, (field, title, cmap) in enumerate(fields):
        cf = axes[i].pcolormesh(X, Y, field, norm=LogNorm(vmin=max(vmin, 1e-6), vmax=vmax),
                                 cmap=cmap, shading='nearest')
        cbar = fig.colorbar(cf, ax=axes[i], pad=0.02)
        cbar.set_label('Abs. Residual (Log)', fontsize=9)
        axes[i].plot(poly_x, poly_y, color='white', linewidth=1.5)
        axes[i].fill(poly_x, poly_y, color='black')
        axes[i].set_title(title, fontweight='bold')
        axes[i].set_aspect('equal')
        axes[i].set_ylabel('y')

    # Bottom panel: the actual decay curve, not a heatmap to eyeball
    axes[3].plot(bin_centers, median_by_dist, marker='o', ms=3, color='crimson')
    if background and not np.isnan(background):
        axes[3].axhline(background, color='gray', linestyle='--', label='far-field background')
        axes[3].axhline(2 * background, color='gray', linestyle=':', label='2x background')
    axes[3].set_yscale('log')
    axes[3].set_xlabel('distance from nearest LE/TE tip')
    axes[3].set_ylabel('median combined residual')
    axes[3].legend(fontsize=8)
    axes[3].set_title('Residual decay vs. distance from tips (use this to size kernels)', fontweight='bold')

    plt.tight_layout()

    os.makedirs('figures', exist_ok=True)
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    save_path = f'figures/pde_residuals_{tag}_Re{int(Re)}.png'
    plt.savefig(save_path, dpi=150)
    print(f"Saved residual plots to {save_path}")
    plt.show()

    return {
        'combined': combined, 'X': X, 'Y': Y,
        'percentiles': {pct: np.percentile(flat, pct) for pct in [50, 75, 90, 95, 99, 99.9]},
        'bin_centers': bin_centers, 'median_by_dist': median_by_dist,
    }


if __name__ == "__main__":
    TAG_0012 = "0012"
    RE = 200.0
    plot_pde_residuals(f"data/viscous_pinn_{TAG_0012}_Re{int(RE)}_rej.pth", Re=RE, m=0.0, p=0.0, t=0.12)