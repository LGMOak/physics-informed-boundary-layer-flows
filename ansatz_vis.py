import torch
import numpy as np
import matplotlib.pyplot as plt
from naca_pinn import NACAAnsatz

def plot_ansatz_gate(m=0.0, p=0.0, t=0.12, alpha=0.0):
    # 1. Initialize the PyTorch module
    ansatz = NACAAnsatz(Re=1000, epsilon=1e-4)

    # 2. Create a dense grid of x, y points
    x_min, x_max = -1.0, 2.0
    y_min, y_max = -1.0, 1.0
    grid_res = 500

    x_np = np.linspace(x_min, x_max, grid_res)
    y_np = np.linspace(y_min, y_max, grid_res)
    xx, yy = np.meshgrid(x_np, y_np)

    # Flatten and convert to PyTorch tensors
    x_tensor = torch.tensor(xx.flatten(), dtype=torch.float32).view(-1, 1)
    y_tensor = torch.tensor(yy.flatten(), dtype=torch.float32).view(-1, 1)

    # 3. Evaluate the Ansatz
    with torch.no_grad():
        # Using alpha=0 for the plot, but you can change it!
        alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
        phi_wall = ansatz(x_tensor, y_tensor, m, p, t, alpha_tensor)

    # Reshape back to grid for plotting
    phi_grid = phi_wall.numpy().reshape(grid_res, grid_res)

    # 4. Generate the exact airfoil outline for comparison
    # We use your existing math to draw the white outline
    beta = np.linspace(0, np.pi, 200)
    x_foil = (1 - np.cos(beta)) / 2

    yt = 5 * t * (0.2969 * np.sqrt(x_foil) - 0.1260 * x_foil -
                  0.3516 * x_foil ** 2 + 0.2843 * x_foil ** 3 - 0.1015 * x_foil ** 4)

    # Apply rotation for the outline
    x_u = x_foil * np.cos(alpha) - yt * np.sin(alpha)
    y_u = yt * np.cos(alpha) + x_foil * np.sin(alpha)

    x_l = x_foil * np.cos(alpha) - (-yt) * np.sin(alpha)
    y_l = (-yt) * np.cos(alpha) + x_foil * np.sin(alpha)

    # 5. Plotting
    plt.figure(figsize=(12, 6))

    # Plot the heatmap
    contour = plt.contourf(xx, yy, phi_grid, levels=50, cmap='magma')
    plt.colorbar(contour, label='$\phi_{wall}$ (Gate Value)')

    # Overlay the true airfoil boundary
    plt.plot(x_u, y_u, 'w-', linewidth=2, label='Airfoil Surface')
    plt.plot(x_l, y_l, 'w-', linewidth=2)

    plt.title(
        f'NACA {int(m * 100)}{int(p * 10)}{int(t * 100):02d} $\\alpha$ = {np.degrees(alpha):.1f}$^\circ$')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()


# Run it!
if __name__ == "__main__":
    plot_ansatz_gate(m=0.0, p=0.0, t=0.12, alpha=np.radians(0.0))