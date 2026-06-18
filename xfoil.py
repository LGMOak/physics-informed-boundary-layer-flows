import numpy as np
import os


def save_normalized_joukowski(mu_x, mu_y, filename):
    c = 1.0
    R = np.sqrt((c - mu_x) ** 2 + mu_y ** 2)
    z0 = mu_x + 1j * mu_y

    theta = np.linspace(0, 2 * np.pi, 200)
    zeta = z0 + R * np.exp(1j * theta)
    z = zeta + (c ** 2 / zeta)

    x, y = z.real, z.imag

    # Normalise chord to 0.0 - 1.0 range
    x_min, x_max = np.min(x), np.max(x)
    x_norm = (x - x_min) / (x_max - x_min)
    y_norm = y / (x_max - x_min)

    os.makedirs('data', exist_ok=True)
    with open(f"data/{filename}", "w") as f:
        f.write(f"Joukowsky mu_x={mu_x} mu_y={mu_y}\n")
        for xi, yi in zip(x_norm, y_norm):
            f.write(f" {xi:.6f}   {yi:.6f}\n")
    print(f"Saved data/{filename}")


# Generate both cases
save_normalized_joukowski(-0.1, 0.0, "foil_symmetric.dat")
save_normalized_joukowski(-0.1, 0.05, "foil_cambered.dat")