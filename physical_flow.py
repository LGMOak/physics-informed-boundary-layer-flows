import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from blasius_pinn import ExpAnsatzPINN, get_gradients

device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")

# Set default styling
plt.rcParams.update({
    'axes.grid': True,
    'grid.alpha': 0.4,
    'grid.linestyle': '--',
    'font.size': 11
})


def load_numerical_reference():
    """Solves the Blasius ODE and returns interpolation functions for f and f'."""

    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    sol = solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206], t_eval=np.linspace(0, 10, 500))

    # Create interpolators so we can query the exact numerical truth at any eta on our 2D grid
    f_true_interp = interp1d(sol.t, sol.y[0], kind='cubic', fill_value="extrapolate")
    df_true_interp = interp1d(sol.t, sol.y[1], kind='cubic', fill_value="extrapolate")

    return f_true_interp, df_true_interp


def plot_error_map():
    print("Generating 2D Physical Error Map...")

    # Load the winning model
    model = ExpAnsatzPINN().to(device)
    try:
        model.load_state_dict(torch.load("data/linear_ansatz_pinn.pth", map_location=device, weights_only=True))
        model.eval()
    except FileNotFoundError:
        print("Model file not found. Please ensure training has been completed.")
        return

    # 1. Define physical fluid parameters & Grid
    U_inf = 1.0
    nu = 1e-4
    x_vals = np.linspace(0.05, 2.0, 300)
    y_vals = np.linspace(0.0, 0.1, 300)
    X, Y = np.meshgrid(x_vals, y_vals)

    # Calculate eta for every point on the grid
    eta_grid = Y * np.sqrt(U_inf / (nu * X))
    eta_grid_clipped = np.clip(eta_grid, 0.0, 10.0)

    # 2. Get PINN Predictions
    eta_tensor = torch.tensor(eta_grid_clipped.flatten(), dtype=torch.float32).view(-1, 1).to(device)
    eta_tensor.requires_grad_(True)

    f_pinn, df_pinn, _, _ = get_gradients(model, eta_tensor)
    f_pred = f_pinn.detach().cpu().numpy().reshape(X.shape)
    df_pred = df_pinn.detach().cpu().numpy().reshape(X.shape)

    # 3. Get Numerical Reference Truth
    f_true_interp, df_true_interp = load_numerical_reference()
    f_true = f_true_interp(eta_grid_clipped)
    df_true = df_true_interp(eta_grid_clipped)

    # 4. Reconstruct Velocities
    u_pred = U_inf * df_pred
    v_pred = 0.5 * np.sqrt(nu * U_inf / X) * (eta_grid_clipped * df_pred - f_pred)

    u_true = U_inf * df_true
    v_true = 0.5 * np.sqrt(nu * U_inf / X) * (eta_grid_clipped * df_true - f_true)

    # 5. Calculate Absolute Errors
    error_u = np.abs(u_pred - u_true)
    error_v = np.abs(v_pred - v_true)
    delta = 4.9 * np.sqrt(nu * x_vals / U_inf)

    # 6. Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Streamwise Error (u)
    cf1 = ax1.contourf(X, Y, error_u, levels=100, cmap='magma')
    ax1.plot(x_vals, delta, 'w--', linewidth=2, label="Boundary Layer Edge ($\delta_{99}$)")
    ax1.set_title("Absolute Error in Streamwise Velocity $|u_{pred} - u_{true}|$")
    ax1.set_ylabel("$y$ (Vertical Distance)")
    ax1.legend(loc="upper left")
    fig.colorbar(cf1, ax=ax1, label="Error (m/s)")

    # Transverse Error (v)
    cf2 = ax2.contourf(X, Y, error_v, levels=100, cmap='magma')
    ax2.plot(x_vals, delta, 'w--', linewidth=2)
    ax2.set_title("Absolute Error in Transverse Velocity $|v_{pred} - v_{true}|$")
    ax2.set_xlabel("$x$ (Distance along plate)")
    ax2.set_ylabel("$y$ (Vertical Distance)")
    fig.colorbar(cf2, ax=ax2, label="Error (m/s)")

    plt.tight_layout()
    plt.savefig("figures/physical_error_map.png", dpi=300)
    print("Saved to figures/physical_error_map.png")
    plt.show()


if __name__ == "__main__":
    plot_error_map()