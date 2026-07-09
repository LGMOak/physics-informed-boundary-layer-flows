import numpy as np
import matplotlib.pyplot as plt
import os
from naca_pinn import generate_naca_polygon

def plot_domain(m=0.0, p=0.0, t=0.12, Re=1000.0, use_saved=True):
    """
    Plots the collocation point distribution for the viscous NACA PINN.
    """
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    coloc_path = f'data/coloc_points_{tag}_Re{int(Re)}.npz'

    # Get the airfoil boundary for drawing the polygon
    x_bnd, y_bnd, _, _, _, _ = generate_naca_polygon(num_points=500, m=m, p=p, t=t, c=1.0)
    x_bnd_np = x_bnd.cpu().numpy().flatten()
    y_bnd_np = y_bnd.cpu().numpy().flatten()

    if use_saved and os.path.isfile(coloc_path):
        print(f"Loading trained collocation points from {coloc_path}")
        data = np.load(coloc_path)
        x_coloc, y_coloc = data['x'], data['y']
        n_protected = int(data['n_protected'])

        x_protected, y_protected = x_coloc[:n_protected], y_coloc[:n_protected]
        x_adaptive, y_adaptive = x_coloc[n_protected:], y_coloc[n_protected:]
        title_suffix = "(post-RAR, trained)"
    else:
        print(f"No saved points found at {coloc_path}. Run training first!")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f'PINN Collocation Point Distribution {title_suffix} | NACA {tag} (Re={int(Re)})',
                 fontsize=14, fontweight='bold')

    for ax, xlim, ylim, title in [
        (ax1, (-4.5, 8.5), (-4.5, 4.5), 'Global Rectangular Domain'),
        (ax2, (-1, 2), (-1.5, 1.5), 'Near-Field Distribution'),
    ]:
        # Plot the protected boundary layer points
        ax.scatter(x_protected, y_protected, s=2, c='steelblue', alpha=0.35,
                   label='Protected (Boundary Layer)')

        # Plot the migrating RAR points
        if x_adaptive.size > 0:
            ax.scatter(x_adaptive, y_adaptive, s=4, c='crimson', alpha=0.6,
                       label='Adaptive (RAR-migrated)')

        # Draw the solid airfoil
        ax.fill(x_bnd_np, y_bnd_np, color='white', edgecolor='black', linewidth=1.5,
                zorder=5, label='Airfoil')

        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    ax1.legend(loc='upper right', fontsize=9)

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/collocation_distribution_{tag}_Re{int(Re)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)

if __name__ == "__main__":
    plot_domain(m=0.0, p=0.0, t=0.12, Re=1000.0)