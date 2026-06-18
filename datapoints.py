import numpy as np
import matplotlib.pyplot as plt
import os


# Geometry and Sampling Functions
def get_cylinder_radius(mu_x=-0.1, mu_y=0.0, c=1.0):
    return np.sqrt((c - mu_x) ** 2 + mu_y ** 2)


def generate_foil_boundary(num_points=500, mu_x=-0.1, mu_y=0.0, c=1.0):
    R = get_cylinder_radius(mu_x, mu_y, c)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    z0 = mu_x + 1j * mu_y
    zeta = z0 + R * np.exp(1j * theta)
    z = zeta + (c ** 2 / zeta)
    return z.real, z.imag


def is_exterior(x, y, mu_x=-0.1, mu_y=0.0, c=1.0):
    Z = x + 1j * y
    disc = np.sqrt(Z ** 2 - 4 * c ** 2 + 1e-9j)
    zp = 0.5 * (Z + disc)
    zm = 0.5 * (Z - disc)
    zeta = np.where(np.abs(zp) >= np.abs(zm), zp, zm)
    R = get_cylinder_radius(mu_x, mu_y, c)
    zeta_0 = mu_x + 1j * mu_y
    return np.abs(zeta - zeta_0) > (R + 1e-5)


def generate_collocation_points(n_points=6000, mu_x=-0.1, mu_y=0.0, c=1.0):
    target_glob = n_points // 3
    target_near = n_points - target_glob

    x_glob = np.random.uniform(-6.0, 6.0, target_glob * 2)
    y_glob = np.random.uniform(-6.0, 6.0, target_glob * 2)

    x_near = np.random.uniform(-3.0, 3.0, target_near * 2)
    y_near = np.random.uniform(-1.5, 1.5, target_near * 2)

    x_guess = np.concatenate([x_glob, x_near])
    y_guess = np.concatenate([y_glob, y_near])

    valid_mask = is_exterior(x_guess, y_guess, mu_x, mu_y, c)
    x_valid = x_guess[valid_mask][:n_points]
    y_valid = y_guess[valid_mask][:n_points]

    return x_valid, y_valid


def generate_farfield(num_points=1000, radius=6.0):
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    return radius * np.cos(theta), radius * np.sin(theta)


# --- Plotting Routine ---
def plot_domain(mu_x=-0.1, mu_y=0.05):
    print("Generating points...")
    x_coloc, y_coloc = generate_collocation_points(n_points=6000, mu_x=mu_x, mu_y=mu_y)
    x_ff, y_ff = generate_farfield(radius=6.0)
    x_bnd, y_bnd = generate_foil_boundary(num_points=500, mu_x=mu_x, mu_y=mu_y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f'PINN Collocation Point Distribution (mu_x={mu_x}, mu_y={mu_y})',
                 fontsize=14, fontweight='bold')

    # Global View
    ax1.scatter(x_coloc, y_coloc, s=1, c='blue', alpha=0.3, label='Interior Points')
    ax1.scatter(x_ff, y_ff, s=5, c='green', label='Far-field Boundary')
    ax1.fill(x_bnd, y_bnd, color='white', edgecolor='red', linewidth=1.5, zorder=5, label='Airfoil')
    ax1.set_title('Global Domain (R = 6.0)')
    ax1.set_aspect('equal')
    ax1.set_xlim(-6.5, 6.5)
    ax1.set_ylim(-6.5, 6.5)
    ax1.legend(loc='upper right')

    # Zoomed Near-Field View
    ax2.scatter(x_coloc, y_coloc, s=3, c='blue', alpha=0.4)
    ax2.fill(x_bnd, y_bnd, color='white', edgecolor='red', linewidth=2.0, zorder=5)
    ax2.set_title('Near-Field Distribution')
    ax2.set_aspect('equal')
    ax2.set_xlim(-3, 3)
    ax2.set_ylim(-1.5, 1.5)

    os.makedirs('figures', exist_ok=True)
    out_path = 'figures/collocation_distribution.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()


if __name__ == "__main__":
    plot_domain()