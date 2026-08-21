import numpy as np
import matplotlib.pyplot as plt
import os
import shapely
from naca_pinn import generate_naca_polygon


def generate_stratified_points(airfoil_poly, x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                               n_le=3000, n_te=3000, n_wake=15000,
                               n_near_body=15000, n_background=19000,
                               le_center=(0.0, 0.0), le_radius=0.08,
                               te_center=(1.0, 0.0), te_radius=0.08,
                               wake_x_range=(0.75, 5.0), wake_y_scale=0.6,
                               near_body_scale=0.30):
    """
    Fixed-quota stratified sampling: each named region gets an explicit,
    guaranteed point budget regardless of its area.
    """

    def sample_disk(center, radius, n):
        pts_x, pts_y = [], []
        while len(pts_x) < n:
            x = np.random.uniform(center[0] - radius, center[0] + radius, n * 2)
            y = np.random.uniform(center[1] - radius, center[1] + radius, n * 2)

            in_disk = (x - center[0]) ** 2 + (y - center[1]) ** 2 < radius ** 2
            test_pts = shapely.points(x, y)
            in_airfoil = shapely.contains(airfoil_poly, test_pts)

            keep = in_disk & (~in_airfoil)
            pts_x.extend(x[keep])
            pts_y.extend(y[keep])
        return np.array(pts_x[:n]), np.array(pts_y[:n])

    def sample_wake(n):
        pts_x, pts_y = [], []
        while len(pts_x) < n:
            x = np.random.uniform(wake_x_range[0], wake_x_range[1], n * 2)
            y = np.random.laplace(0, wake_y_scale, n * 2)

            in_range = np.abs(y) < 3 * wake_y_scale
            test_pts = shapely.points(x, y)
            in_airfoil = shapely.contains(airfoil_poly, test_pts)

            keep = in_range & (~in_airfoil)
            pts_x.extend(x[keep])
            pts_y.extend(y[keep])
        return np.array(pts_x[:n]), np.array(pts_y[:n])

    def sample_near_body(n):
        pts_x, pts_y = [], []
        while len(pts_x) < n:
            x = np.random.uniform(x_min, x_max, n * 2)
            y = np.random.uniform(y_min, y_max, n * 2)

            test_pts = shapely.points(x, y)
            in_airfoil = shapely.contains(airfoil_poly, test_pts)
            dist = shapely.distance(airfoil_poly, test_pts)

            prob = np.exp(-dist / near_body_scale)
            u = np.random.uniform(0, 1, len(x))

            keep = (~in_airfoil) & (u < prob)
            pts_x.extend(x[keep])
            pts_y.extend(y[keep])
        return np.array(pts_x[:n]), np.array(pts_y[:n])

    def sample_background(n):
        pts_x, pts_y = [], []
        while len(pts_x) < n:
            x = np.random.uniform(x_min, x_max, n * 2)
            y = np.random.uniform(y_min, y_max, n * 2)

            test_pts = shapely.points(x, y)
            in_airfoil = shapely.contains(airfoil_poly, test_pts)

            keep = ~in_airfoil
            pts_x.extend(x[keep])
            pts_y.extend(y[keep])
        return np.array(pts_x[:n]), np.array(pts_y[:n])

    # Sample each region
    x_le, y_le = sample_disk(le_center, le_radius, n_le)
    x_te, y_te = sample_disk(te_center, te_radius, n_te)
    x_wake, y_wake = sample_wake(n_wake)
    x_nb, y_nb = sample_near_body(n_near_body)
    x_bg, y_bg = sample_background(n_background)

    # Return as a dictionary for visualization, or concatenated array for training
    return {
        "LE": (x_le, y_le),
        "TE": (x_te, y_te),
        "Wake": (x_wake, y_wake),
        "Halo": (x_nb, y_nb),
        "Background": (x_bg, y_bg)
    }


def plot_collocation_distribution(m=0.0, p=0.0, t=0.12):
    print(f"Generating Stratified Diagnostics for NACA {int(m * 100)}{int(p * 10)}{int(t * 100):02d}...")

    # 1. Get Airfoil
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = xb.cpu().numpy().flatten()
    yb_plot = yb.cpu().numpy().flatten()
    xb_plot = np.append(xb_plot, xb_plot[0])
    yb_plot = np.append(yb_plot, yb_plot[0])

    # 2. Sample Points
    regions = generate_stratified_points(
        airfoil_poly,
        n_le=3000, n_te=3000, n_wake=15000, n_near_body=15000, n_background=19000,
        le_radius=0.05, te_radius=0.05,  # Tightened based on residual data
        wake_x_range=(0.5, 5.0), wake_y_scale=0.6, near_body_scale=1.0
    )

    # 3. Print Statistics Block
    print("\n" + "=" * 50)
    print(" POINT ALLOCATION STATISTICS ")
    print("=" * 50)
    total_points = 0
    for name, (x, y) in regions.items():
        n = len(x)
        total_points += n
        print(f"{name:<15}: {n:>6d} points")
    print("-" * 50)
    print(f"{'Total':<15}: {total_points:>6d} points")
    print("=" * 50 + "\n")

    # 4. Generate Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {"Background": "lightgray", "Halo": "steelblue", "Wake": "purple", "LE": "red", "TE": "orange"}

    for name, (x_plot, y_plot) in regions.items():
        ax.scatter(x_plot, y_plot, s=1, alpha=0.5, color=colors[name], label=f"{name} ({len(x_plot)})")

    ax.plot(xb_plot, yb_plot, color='black', linewidth=1.5)
    ax.fill(xb_plot, yb_plot, color='white', zorder=5)

    ax.set_title(f'Stratified Composite Sampling (n={total_points})', fontweight='bold')
    ax.set_xlim(-2.0, 5.0)
    ax.set_ylim(-3.0, 3.0)
    ax.set_xlabel('$x$')
    ax.set_ylabel('$y$')
    ax.set_aspect('equal')

    # Legend to show color breakdown
    leg = ax.legend(loc='upper right', markerscale=5)
    for lh in leg.legend_handles:
        lh.set_alpha(1)

    os.makedirs('figures', exist_ok=True)
    out_path = 'figures/stratified_density_check.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()


if __name__ == "__main__":
    plot_collocation_distribution(m=0.0, p=0.0, t=0.12)