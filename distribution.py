import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Import your existing airfoil generator
from naca_pinn import generate_naca_polygon


def plot_collocation_kde(data_path, m=0.0, p=0.0, t=0.12, Re=200.0):
    print(f"Loading collocation points from {data_path}...")

    if not os.path.exists(data_path):
        print(f"Error: Could not find data at {data_path}. Run training first.")
        return

    # Load the saved x and y arrays
    data = np.load(data_path)
    x = data['x']
    y = data['y']

    print(f"Loaded {len(x)} points. Calculating KDE and rendering plot...")

    # Set up the figure
    fig, ax = plt.subplots(figsize=(12, 6))

    # 1. Generate the Continuous KDE Surface
    # bw_adjust controls the "smoothness" of the kernels.
    # levels=100 gives a smooth gradient instead of stepped contour lines.
    sns.kdeplot(
        x=x, y=y,
        cmap="magma",
        fill=True,
        bw_adjust=0.5,
        levels=100,
        ax=ax,
        cbar=True,
        cbar_kws={'label': 'Sampling Density (Probability)'}
    )

    # 2. Generate and Overlay the Airfoil
    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    poly_x, poly_y = airfoil_poly.exterior.xy

    ax.plot(poly_x, poly_y, color='white', linewidth=2)
    ax.fill(poly_x, poly_y, color='black')

    # 3. Format the Plot
    ax.set_title(f'Continuous RAD Probability Density | NACA 0012 (Re={int(Re)})', fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')

    # Restrict the view to the near-field where the action is
    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(-1.5, 1.5)

    plt.tight_layout()

    # Save and show
    os.makedirs('figures', exist_ok=True)
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    save_path = f'figures/rad_kde_{tag}_Re{int(Re)}.png'
    plt.savefig(save_path, dpi=200)
    print(f"Saved KDE plot to {save_path}")

    plt.show()


if __name__ == "__main__":
    TAG = "0012"
    RE = 200.0
    DATA_FILE = f"data/coloc_points_{TAG}_Re{int(RE)}.npz"

    plot_collocation_kde(DATA_FILE, m=0.0, p=0.0, t=0.12, Re=RE)