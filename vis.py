import torch
import torch.nn as nn
import numpy as np
from euler_pinn import EulerPINN
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


# 2. Geometry generation for the white mask
def get_joukowsky_polygon(mu_x=-0.1, mu_y=0.0, c=1.0):
    R = np.sqrt((c - mu_x) ** 2 + mu_y ** 2)
    theta = np.linspace(0, 2 * np.pi, 200)
    zeta = (mu_x + R * np.cos(theta)) + 1j * (mu_y + R * np.sin(theta))
    z = zeta + (c ** 2 / zeta)
    return np.column_stack((z.real, z.imag))


def plot_results():
    device = torch.device("cpu")  # Plotting is easier on CPU

    # Load the model
    model = EulerPINN().to(device)
    model.load_state_dict(torch.load('data/euler_pinn.pth', map_location=device, weights_only=True))
    model.eval()

    # Create a dense Cartesian grid for plotting
    x_coords = np.linspace(-4, 4, 200)
    y_coords = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(x_coords, y_coords)

    x_tensor = torch.tensor(X.flatten(), dtype=torch.float32).view(-1, 1)
    y_tensor = torch.tensor(Y.flatten(), dtype=torch.float32).view(-1, 1)

    # Predict flow field
    with torch.no_grad():
        u_pred, v_pred, p_pred = model(x_tensor, y_tensor)

    U = u_pred.numpy().reshape(200, 200)
    V = v_pred.numpy().reshape(200, 200)

    # 1. Calculate Magnitude FIRST
    Velocity_Mag = np.sqrt(U ** 2 + V ** 2)

    # 2. Get exact solutions
    u_exact, v_exact = get_analytical_solution(X, Y)

    # 3. Calculate Absolute L2 Error Field
    Error = np.sqrt((U - u_exact) ** 2 + (V - v_exact) ** 2)

    # 4. Plotting setup: 2x2 grid for better viewing
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()  # Flatten the 2x2 array into a 1D list to easily loop over it

    # Define the fields and their specific colormaps
    fields = [
        (U, 'Predicted U Velocity', 'jet'),
        (V, 'Predicted V Velocity', 'jet'),
        (Velocity_Mag, 'Predicted Velocity Magnitude', 'jet'),
        (Error, 'Absolute Velocity Error vs Analytical', 'hot')
    ]

    airfoil_coords = get_joukowsky_polygon()

    for ax, (field, title, cmap) in zip(axes, fields):
        contour = ax.contourf(X, Y, field, levels=50, cmap=cmap)
        fig.colorbar(contour, ax=ax)

        # Add the solid airfoil mask (crucial for hiding the internal math singularities!)
        poly = Polygon(airfoil_coords, closed=True, facecolor='white', edgecolor='black', linewidth=1.5)
        ax.add_patch(poly)

        ax.set_title(title)
        ax.set_xlim([-4, 4])
        ax.set_ylim([-3, 3])
        ax.set_aspect('equal')

    plt.tight_layout()
    import os
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/euler_flow_field.png')
    plt.show()


def plot_conformal_mapping(mu_x=-0.1, mu_y=0.0, c=1.0):
    """
    Visualizes the transformation from the cylinder (zeta-plane)
    to the airfoil (z-plane).
    """
    # 1. Define the computational cylinder (zeta-plane)
    R = np.sqrt((c - mu_x) ** 2 + mu_y ** 2)
    theta = np.linspace(0, 2 * np.pi, 200)

    zeta = (mu_x + R * np.cos(theta)) + 1j * (mu_y + R * np.sin(theta))

    # 2. Apply the Joukowsky mapping (z-plane)
    z = zeta + (c ** 2 / zeta)

    # 3. Setup the plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot Zeta-Plane (Cylinder)
    ax1.plot(zeta.real, zeta.imag, 'b-', linewidth=2, label='Cylinder Boundary')
    ax1.plot(mu_x, mu_y, 'ro', label='Center ($\mu_x, \mu_y$)')
    ax1.plot(c, 0, 'g*', markersize=10, label='Trailing Edge Singularity ($+c$)')
    ax1.plot(-c, 0, 'y*', markersize=10, label='Leading Edge Singularity ($-c$)')
    ax1.set_title('Computational Domain ($\zeta$-plane)')
    ax1.set_xlabel(r'$\chi$ (Real)')
    ax1.set_ylabel(r'$\eta$ (Imaginary)')
    ax1.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax1.axvline(0, color='black', linewidth=0.5, linestyle='--')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='lower left')

    # Plot Z-Plane (Airfoil)
    ax2.plot(z.real, z.imag, 'b-', linewidth=2, label='Airfoil Boundary')
    ax2.plot(2 * c, 0, 'g*', markersize=10, label='Trailing Edge Cusp')
    ax2.set_title('Physical Domain ($z$-plane)')
    ax2.set_xlabel('$x$')
    ax2.set_ylabel('$y$')
    ax2.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax2.axvline(0, color='black', linewidth=0.5, linestyle='--')
    ax2.set_ylim(-1, 1)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower left')

    plt.suptitle(f'Joukowsky Transformation', fontsize=14)
    plt.tight_layout()
    plt.savefig('figures/conformal_mapping.png')
    plt.show()


def get_analytical_solution(X, Y, mu_x=-0.1, mu_y=0.0, c=1.0):
    """Calculates the exact analytical (u, v) velocity field."""
    Z = X + 1j * Y

    # Calculate BOTH roots of the inverse mapping
    root_term = np.sqrt(Z**2 - 4 * c**2 + 1e-10j)
    zeta_plus = 0.5 * (Z + root_term)
    zeta_minus = 0.5 * (Z - root_term)

    # For exterior flow, we MUST pick the root with the largest magnitude
    # np.where lets us choose element-by-element across the 200x200 grid
    zeta = np.where(np.abs(zeta_plus) > np.abs(zeta_minus), zeta_plus, zeta_minus)

    # Cylinder parameters
    zeta_0 = mu_x + 1j * mu_y
    R = np.sqrt((c - mu_x)**2 + mu_y**2)

    # Complex Conjugate Velocity on the cylinder
    V_zeta = 1.0 - (R**2) / (zeta - zeta_0)**2

    # Mapping derivative dz/dzeta
    dz_dzeta = 1.0 - (c**2) / zeta**2

    # Physical complex conjugate velocity
    V_z = V_zeta / dz_dzeta

    u_exact = V_z.real
    v_exact = -V_z.imag

    return u_exact, v_exact

if __name__ == "__main__":
    plot_results()
    plot_conformal_mapping()