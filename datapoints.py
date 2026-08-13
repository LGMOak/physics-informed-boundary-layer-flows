import numpy as np
import matplotlib.pyplot as plt
import os
from naca_operator import generate_naca_polygon, generate_outer_boundaries


def _tag(m, p, t):
    return f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"


def plot_domain(m=0.0, p=0.0, t=0.12, Re_min=200.0, Re_max=2000, coloc_path=None, show_outer=True):
    """
    Plots the interior collocation points for the simplified viscous NACA PINN.
    """
    tag = _tag(m, p, t)
    if coloc_path is None:
        coloc_path = f'data/coloc_points_{tag}_Re{int(Re_min)}_{int(Re_max)}.npz'

    if not os.path.isfile(coloc_path):
        print(f"No saved points found at {coloc_path}. Run training first!")
        return

    print(f"Loading collocation points from {coloc_path}")
    data = np.load(coloc_path)
    x_coloc, y_coloc = data['x'], data['y']

    # Airfoil boundary (closed loop for fill/outline)
    x_bnd, y_bnd, _ = generate_naca_polygon(num_points=500, m=m, p=p, t=t, c=1.0)
    x_bnd_np = x_bnd.cpu().numpy().flatten()
    y_bnd_np = y_bnd.cpu().numpy().flatten()
    x_bnd_np = np.append(x_bnd_np, x_bnd_np[0])
    y_bnd_np = np.append(y_bnd_np, y_bnd_np[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f'PINN Collocation Point Distribution | NACA {tag} (Re Range={int(Re_min)}-{int(Re_max)})',
                 fontsize=14, fontweight='bold')

    for ax, xlim, ylim, title in [
        (ax1, (-5.1, 8.1), (-5.1, 5.1), 'Full Domain'),
        (ax2, (-0.5, 1.5), (-0.8, 0.8), 'Near-Field Distribution'),
    ]:
        ax.scatter(x_coloc, y_coloc, s=3, c='steelblue', alpha=0.4, label='Interior Collocation')

        if show_outer:
            x_in, y_in, x_ceil, y_ceil, x_floor, y_floor, x_out, y_out = generate_outer_boundaries(800)
            for xb, yb, lbl, colour in [
                (x_in, y_in, 'Inlet', 'seagreen'),
                (x_ceil, y_ceil, 'Ceiling', 'darkorange'),
                (x_floor, y_floor, 'Floor', 'darkorange'),
                (x_out, y_out, 'Outlet', 'purple'),
            ]:
                ax.scatter(xb.cpu().numpy(), yb.cpu().numpy(), s=4, alpha=0.5,
                           c=colour, label=lbl)

        ax.fill(x_bnd_np, y_bnd_np, color='white', edgecolor='black', linewidth=1.5,
                zorder=5, label='Airfoil')

        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    # de-duplicate legend entries (ceiling/floor share a colour/label pair)
    handles, labels = ax1.get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    ax1.legend(seen.values(), seen.keys(), loc='upper right', fontsize=8, ncol=2)

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/collocation_distribution_{tag}_Re{int(Re_min)}_{int(Re_max)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_domain(m=0.0, p=0.0, t=0.12, Re_min=200.0, Re_max=2000)
    # plot_domain(m=0.02, p=0.4, t=0.12, Re=200.0)