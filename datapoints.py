import numpy as np
import matplotlib.pyplot as plt
import os
from euler_pinn import generate_foil_boundary, generate_farfield, generate_collocation_points


def plot_domain(mu_x=-0.1, mu_y=0.05, c=1.0, use_saved=True):
    """
    Plot collocation point distribution.
    """
    coloc_path = f'data/coloc_points_{mu_x}_{mu_y}.npz'

    x_bnd, y_bnd, _, _ = generate_foil_boundary(num_points=500, mu_x=mu_x, mu_y=mu_y, c=c)
    x_bnd_np = x_bnd.cpu().numpy().flatten()
    y_bnd_np = y_bnd.cpu().numpy().flatten()

    x_ff, y_ff = generate_farfield(n_points=1000, radius=6.0)
    x_ff_np = x_ff.cpu().numpy().flatten()
    y_ff_np = y_ff.cpu().numpy().flatten()

    if use_saved and os.path.isfile(coloc_path):
        print(f"Loading trained collocation points from {coloc_path}")
        data = np.load(coloc_path)
        x_coloc, y_coloc = data['x'], data['y']
        n_protected = int(data['n_protected'])

        x_protected, y_protected = x_coloc[:n_protected], y_coloc[:n_protected]
        x_adaptive, y_adaptive = x_coloc[n_protected:], y_coloc[n_protected:]
        title_suffix = "(post-RAR, trained)"
    else:
        print(f"No saved points found at {coloc_path}")
        x_coloc, y_coloc = generate_collocation_points(n_points=6000, mu_x=mu_x, mu_y=mu_y, c=c)
        x_coloc, y_coloc = x_coloc.cpu().numpy().flatten(), y_coloc.cpu().numpy().flatten()
        x_protected, y_protected = x_coloc, y_coloc
        x_adaptive, y_adaptive = np.array([]), np.array([])
        title_suffix = "(uniform, untrained)"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f'PINN Collocation Point Distribution {title_suffix} | mu_x={mu_x}, mu_y={mu_y}',
                 fontsize=14, fontweight='bold')

    for ax, xlim, ylim, title in [
        (ax1, (-6.5, 6.5), (-6.5, 6.5), 'Global Domain (R = 6.0)'),
        (ax2, (-3, 3), (-1.5, 1.5), 'Near-Field Distribution'),
    ]:
        ax.scatter(x_protected, y_protected, s=2, c='steelblue', alpha=0.35,
                   label='Protected (bulk, fixed)')
        if x_adaptive.size > 0:
            ax.scatter(x_adaptive, y_adaptive, s=4, c='crimson', alpha=0.6,
                       label='Adaptive (RAR-migrated)')
        if ax is ax1:
            ax.scatter(x_ff_np, y_ff_np, s=5, c='green', label='Far-field Boundary')
        ax.fill(x_bnd_np, y_bnd_np, color='white', edgecolor='black', linewidth=1.5,
                zorder=5, label='Airfoil')
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    ax1.legend(loc='upper right', fontsize=9)

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/collocation_distribution_{mu_x}_{mu_y}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_domain(mu_x=-0.1, mu_y=0.0)
    plot_domain(mu_x=-0.1, mu_y=0.05)