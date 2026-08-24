import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device, NEAR_BODY_SCALE

# Named constants instead of magic numbers scattered through the plotting code
DIST_BIN_MAX = 3.0
N_DIST_BINS = 30
MIN_PTS_PER_BIN = 5
PCTS = [50, 75, 90, 95, 99, 99.9]
BACKGROUND_DIST_THRESHOLD = 2.0  # bins beyond this distance define "far-field background"


def evaluate_residual_fields(model, X, Y, device):
    """Evaluate signed PDE residuals on a grid. Returns signed fields (not abs) --
    magnitude is taken by the caller, once, at the point of use. Computing abs()
    early and reusing it for both summary stats and plotting is what produced the
    zero-crossing colormap artifact previously: a LogNorm floor clips every
    near-zero pixel (including true zero-crossings, which any signed field must
    pass through) to the same color, manufacturing a ring that looks like structure
    but is a plotting artifact of abs()+fixed-floor, not a physical feature.
    """
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)

    u, v, press = model(x_flat, y_flat)

    def grad(f, wrt):
        return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True)[0]

    u_x, u_y = grad(u, x_flat), grad(u, y_flat)
    v_x, v_y = grad(v, x_flat), grad(v, y_flat)
    p_x, p_y = grad(press, x_flat), grad(press, y_flat)
    u_xx, u_yy = grad(u_x, x_flat), grad(u_y, y_flat)
    v_xx, v_yy = grad(v_x, x_flat), grad(v_y, y_flat)

    inv_Re = 1.0 / model.Re.item()

    cont_signed = (u_x + v_y).detach().cpu().numpy().reshape(X.shape)
    mom_x_signed = (u * u_x + v * u_y + p_x - inv_Re * (u_xx + u_yy)).detach().cpu().numpy().reshape(X.shape)
    mom_y_signed = (u * v_x + v * v_y + p_y - inv_Re * (v_xx + v_yy)).detach().cpu().numpy().reshape(X.shape)

    return cont_signed, mom_x_signed, mom_y_signed


def mask_airfoil_interior(fields, X, Y, airfoil_poly):
    test_points = shapely.points(X.flatten(), Y.flatten())
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)
    for field in fields:
        field[is_inside] = np.nan
    return is_inside


def distance_decay_curve(field, dist, background_thresh=BACKGROUND_DIST_THRESHOLD):
    """Median of `field` binned by `dist`, plus the far-field background level
    and the distance at which the field first drops within 2x of it. This is
    the direct, measured evidence for sizing kernel scales (near_body_scale,
    le_x_scale, etc.) instead of guessing them."""
    bins = np.linspace(0, DIST_BIN_MAX, N_DIST_BINS + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    median_by_dist = np.full(len(bin_centers), np.nan)

    valid = ~np.isnan(field)
    for i in range(len(bins) - 1):
        mask = (dist >= bins[i]) & (dist < bins[i + 1]) & valid
        if mask.sum() > MIN_PTS_PER_BIN:
            median_by_dist[i] = np.median(field[mask])

    far_mask = bin_centers > background_thresh
    background = np.nanmedian(median_by_dist[far_mask]) if np.any(far_mask) else np.nan

    decay_dist = np.nan
    if background and not np.isnan(background):
        below_2x = np.where(median_by_dist < 2 * background)[0]
        if len(below_2x) > 0:
            decay_dist = bin_centers[below_2x[0]]

    return bin_centers, median_by_dist, background, decay_dist


def print_term_summary(name, field):
    flat = field[~np.isnan(field)]
    print(f"\n  --- {name} ---")
    for pct in PCTS:
        print(f"    p{pct:<5}: {np.percentile(flat, pct):.6e}")
    print(f"    max   : {np.nanmax(field):.6e}")


def plot_pde_residuals(model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=300,
                        le_x=0.0, te_x=1.0, le_mask_radius=NEAR_BODY_SCALE):
    """le_mask_radius defaults to NEAR_BODY_SCALE -- the actual kernel scale this
    model was trained with -- not a value inferred from this run's decay curve.
    Pass it explicitly to override."""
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

    print("Evaluating physics gradients...")
    cont_signed, mom_x_signed, mom_y_signed = evaluate_residual_fields(model, X, Y, device)

    print("Masking airfoil interior...")
    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    mask_airfoil_interior([cont_signed, mom_x_signed, mom_y_signed], X, Y, airfoil_poly)

    # Magnitude taken once, here, for both stats and plotting -- single source of truth
    cont = np.abs(cont_signed)
    mom_x = np.abs(mom_x_signed)
    mom_y = np.abs(mom_y_signed)
    combined = cont ** 2 + mom_x ** 2 + mom_y ** 2

    dist_le = np.sqrt((X - le_x) ** 2 + Y ** 2)
    dist_te = np.sqrt((X - te_x) ** 2 + Y ** 2)
    dist_nearest_tip = np.minimum(dist_le, dist_te)

    # --- Per-term summaries: answers "is one residual term dominating, and where" ---
    print("\n" + "=" * 60)
    print(" PER-TERM RESIDUAL SUMMARY ")
    print("=" * 60)
    print_term_summary("Continuity", cont)
    print_term_summary("X-Momentum", mom_x)
    print_term_summary("Y-Momentum", mom_y)
    print_term_summary("Combined (cont^2+momx^2+momy^2)", combined)
    print("=" * 60)

    # --- Per-term decay curves: answers "does each term have the same footprint" ---
    decay_results = {}
    print("\nDecay vs. distance from nearest LE/TE tip, per term:")
    for name, field in [("Continuity", cont), ("X-Momentum", mom_x),
                         ("Y-Momentum", mom_y), ("Combined", combined)]:
        bin_centers, median_by_dist, background, decay_dist = distance_decay_curve(field, dist_nearest_tip)
        decay_results[name] = (bin_centers, median_by_dist, background, decay_dist)
        bg_str = f"{background:.3e}" if not np.isnan(background) else "n/a"
        dd_str = f"{decay_dist:.3f}" if not np.isnan(decay_dist) else "never reaches 2x bg in range"
        print(f"  {name:<12} | background={bg_str} | reaches 2x background at dist={dd_str}")

    # --- Region mask for use directly in a region-weighted training loss ---
    # Radius is whatever was passed in (default: NEAR_BODY_SCALE from training) --
    # no auto-suggestion from the decay curve, since that heuristic breaks on
    # non-monotonic curves (see the 0012/Re200 run: 2x-background crossing landed
    # at 1.85, covering 62% of the grid -- not a usable "tip region").
    le_region_mask = dist_nearest_tip < le_mask_radius
    print(f"\nTip-region mask radius (as given): {le_mask_radius:.3f}")
    print(f"  Fraction of evaluated grid inside this radius: {np.nanmean(le_region_mask):.4f}")

    # --- Plotting: percentile-based color scale, computed once from the SAME
    # magnitude fields used above, so what you see matches what's reported ---
    print("\nGenerating heatmaps...")
    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True,
                              gridspec_kw={'height_ratios': [1, 1, 1, 0.9]})
    fields = [
        (cont, 'Continuity Residual |abs|', 'magma'),
        (mom_x, 'X-Momentum Residual |abs|', 'inferno'),
        (mom_y, 'Y-Momentum Residual |abs|', 'inferno'),
    ]
    poly_x, poly_y = airfoil_poly.exterior.xy

    for i, (field, title, cmap) in enumerate(fields):
        flat = field[~np.isnan(field)]
        vmin = max(np.percentile(flat, 10), 1e-6)   # this run's actual noise floor, not a fixed guess
        vmax = np.percentile(flat, 99.9)

        cf = axes[i].pcolormesh(X, Y, field, norm=LogNorm(vmin=vmin, vmax=vmax), cmap=cmap, shading='nearest')
        cbar = fig.colorbar(cf, ax=axes[i], pad=0.02)
        cbar.set_label('Abs. Residual (Log)', fontsize=9)
        axes[i].plot(poly_x, poly_y, color='white', linewidth=1.5)
        axes[i].fill(poly_x, poly_y, color='black')
        axes[i].set_title(title, fontweight='bold')
        axes[i].set_aspect('equal')
        axes[i].set_ylabel('y')

    # Bottom panel: all four decay curves together, so term-vs-term footprint
    # differences are visible directly instead of inferred from separate runs
    colors = {'Continuity': 'tab:blue', 'X-Momentum': 'tab:orange',
              'Y-Momentum': 'tab:green', 'Combined': 'crimson'}
    for name, (bin_centers, median_by_dist, background, decay_dist) in decay_results.items():
        lw = 2.5 if name == 'Combined' else 1.3
        axes[3].plot(bin_centers, median_by_dist, marker='o', ms=2.5, lw=lw,
                     color=colors[name], label=name)
    axes[3].axvline(le_mask_radius, color='gray', linestyle=':', label=f'region radius={le_mask_radius:.2f}')
    axes[3].set_yscale('log')
    axes[3].set_xlabel('distance from nearest LE/TE tip')
    axes[3].set_ylabel('median residual')
    axes[3].legend(fontsize=8, ncol=2)
    axes[3].set_title('Per-term residual decay vs. distance from tips', fontweight='bold')

    plt.tight_layout()

    os.makedirs('figures', exist_ok=True)
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    save_path = f'figures/pde_residuals_{tag}_Re{int(Re)}.png'
    plt.savefig(save_path, dpi=150)
    print(f"Saved residual plots to {save_path}")
    plt.show()

    return {
        'cont': cont, 'mom_x': mom_x, 'mom_y': mom_y, 'combined': combined,
        'X': X, 'Y': Y, 'dist_nearest_tip': dist_nearest_tip,
        'le_region_mask': le_region_mask, 'le_mask_radius': le_mask_radius,
        'decay_results': decay_results,
    }


if __name__ == "__main__":
    TAG_0012 = "0012"
    RE = 200.0
    plot_pde_residuals(f"data/viscous_pinn_{TAG_0012}_Re{int(RE)}_rej.pth", Re=RE, m=0.0, p=0.0, t=0.12)