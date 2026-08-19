import numpy as np
import matplotlib.pyplot as plt
import os
import shapely
from naca_pinn import generate_naca_polygon, generate_collocation_points

def plot_comparison_domain(tag, Re=200.0, m=0.0, p=0.0, t=0.12):
    unif_path = f'data/coloc_points_{tag}_Re{int(Re)}_unif.npz'
    rej_path = f'data/coloc_points_{tag}_Re{int(Re)}_rej.npz'

    # Airfoil boundary
    x_bnd, y_bnd, _ = generate_naca_polygon(num_points=500, m=m, p=p, t=t, c=1.0)
    x_bnd_np = np.append(x_bnd.cpu().numpy().flatten(), x_bnd.cpu().numpy().flatten()[0])
    y_bnd_np = np.append(y_bnd.cpu().numpy().flatten(), y_bnd.cpu().numpy().flatten()[0])

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
    fig.suptitle(f'Collocation Point Distribution | Re={int(Re)}', fontsize=14, fontweight='bold')

    paths = [(axes[0], unif_path, 'Uniform + RAD'), (axes[1], rej_path, 'Rejection Sampling')]

    for ax, path, title in paths:
        if os.path.isfile(path):
            data = np.load(path)
            ax.scatter(data['x'], data['y'], s=1, c='steelblue', alpha=0.5)
        else:
            ax.text(0.5, 0.5, 'File Not Found', ha='center', va='center', transform=ax.transAxes)

        ax.fill(x_bnd_np, y_bnd_np, color='white', edgecolor='black', linewidth=1.5, zorder=5)
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(-2.1, 5.1)
        ax.set_ylim(-3.1, 3.1)

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/coloc_comparison_{tag}_Re{int(Re)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    # plt.show()

def plot_collocation_distribution(m=0.0, p=0.0, t=0.12,
                                  x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                                  near_body_scale=0.25, wake_y_scale=0.80,
                                  wake_x_center=1.5, wake_x_scale=2.0, le_x_center = -0.50, le_x_scale = 1.0,
                                  le_y_scale = 0.50, floor_prob=0.20, n_grid=400, n_sample_points=55000):
    """
    Pure visualization of the collocation sampler itself -- the continuous
    acceptance-probability field plus the discrete points it produces.
    """
    print(f"Generating Distribution Diagnostics for NACA {int(m * 100)}{int(p * 10)}{int(t * 100):02d}...")

    # 1. Get Airfoil
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = xb.cpu().numpy().flatten()
    yb_plot = yb.cpu().numpy().flatten()
    xb_plot = np.append(xb_plot, xb_plot[0])
    yb_plot = np.append(yb_plot, yb_plot[0])

    # 2. Continuous acceptance-probability field
    gx = np.linspace(x_min, x_max, n_grid)
    gy = np.linspace(y_min, y_max, n_grid)
    X, Y = np.meshgrid(gx, gy)
    pts = shapely.points(X.flatten(), Y.flatten())

    dist = shapely.distance(airfoil_poly, pts).reshape(X.shape)
    inside_mask = shapely.contains(airfoil_poly, pts).reshape(X.shape)

    near_body_prob = np.exp(-dist / near_body_scale)
    wake_prob = (np.exp(-np.abs(Y) / wake_y_scale) *
                 np.exp(-((X - wake_x_center) / wake_x_scale) ** 2))

    le_prob = np.exp(-np.abs(Y) / le_y_scale) * np.exp(-((X - le_x_center) / le_x_scale) ** 2)

    combined_features = np.maximum(near_body_prob, np.maximum(wake_prob, le_prob))
    accept_prob = np.maximum(combined_features, floor_prob)
    accept_prob[inside_mask] = np.nan  # blank out airfoil interior

    # 3. Actual sampled points
    print(f"Sampling {n_sample_points} points...")
    x_coloc, y_coloc = generate_collocation_points(
        n_sample_points, airfoil_poly,
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
        near_body_scale=near_body_scale, wake_y_scale=wake_y_scale,
        wake_x_centre=wake_x_center, wake_x_scale=wake_x_scale,
        le_x_centre=le_x_center, le_x_scale=le_x_scale, le_y_scale=le_y_scale
    )
    x_plot = x_coloc.cpu().numpy().flatten()
    y_plot = y_coloc.cpu().numpy().flatten()

    # 4. Generate Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharex=True, sharey=True)

    im = axes[0].pcolormesh(X, Y, accept_prob, shading='auto', cmap='inferno', vmin=0, vmax=1)
    axes[0].plot(xb_plot, yb_plot, color='cyan', linewidth=1.5)
    axes[0].set_title('Continuous Acceptance Probability Field')
    fig.colorbar(im, ax=axes[0], label='Acceptance Probability')

    axes[1].scatter(x_plot, y_plot, s=1, alpha=0.3, color='steelblue')
    axes[1].plot(xb_plot, yb_plot, color='black', linewidth=1.5)
    axes[1].fill(xb_plot, yb_plot, color='white', zorder=5)
    axes[1].set_title(f'Actual Sampled Points (n={n_sample_points})')

    for ax in axes:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$y$')
        ax.set_aspect('equal')

    fig.suptitle(
        f'near_body_scale={near_body_scale} | wake_y_scale={wake_y_scale} | '
        f'wake_x_center={wake_x_center} | wake_x_scale={wake_x_scale} | floor_prob={floor_prob}',
        fontsize=12, fontweight='bold')

    os.makedirs('figures', exist_ok=True)
    out_path = 'figures/collocation_density_check.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    # plt.show()

    # 5. Numeric check: centerline decay
    y0_idx = np.argmin(np.abs(gy - 0.0))
    centerline_prob = accept_prob[y0_idx, :]
    print("\nWake-centerline (y=0) acceptance probability at sampled x locations:")
    for x_check in [-2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
        x_idx = np.argmin(np.abs(gx - x_check))
        is_floor = abs(centerline_prob[x_idx] - floor_prob) < 1e-3
        marker = "  <-- HIT FLOOR" if is_floor else ""
        print(f"  x={x_check:4.1f} : accept_prob={centerline_prob[x_idx]:.4f}{marker}")

if __name__ == "__main__":
    plot_comparison_domain(tag="0012", Re=200.0)

    plot_collocation_distribution(
        m=0.0, p=0.0, t=0.12,
        near_body_scale=0.3,
        wake_y_scale=0.6,
        wake_x_center=1.5,
        wake_x_scale=3.5,
        le_x_center=-0.1,
        le_x_scale=2.0,
        le_y_scale=0.5,
        floor_prob=0.2
    )