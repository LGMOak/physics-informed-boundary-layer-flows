import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from blasius_pinn import (VanillaPINN, ExpAnsatzPINN, PolynomialAnsatzPINN,
                          get_gradients, SquaredAnsatzPINN, ExactAnsatzPINN)

device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")

# Set default styling for a clean, academic look
plt.rcParams.update({
    'axes.grid': True,
    'grid.alpha': 0.4,
    'grid.linestyle': '--',
    'font.size': 11
})


def load_reference_solution():
    """Calculates the high-fidelity numerical truth for comparison."""

    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    return solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206], t_eval=np.linspace(0, 10, 200))


def plot_ansatz_comparison(models_dict, sol):
    """Generates a 1x3 figure comparing Convergence, Velocity, and Absolute Error."""
    print("Generating the 1x3 Ansatz comparative plots...")

    # High-res tensor for smooth plotting and error calculation
    test_eta = torch.tensor(sol.t, dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    eta_plot = test_eta.detach().cpu().numpy()
    u_ref = sol.y[1].reshape(-1, 1)

    plt.figure(figsize=(18, 5))

    # --- PLOT 1: Convergence History ---
    ax1 = plt.subplot(1, 3, 1)
    ax1.axhline(0.332, color='k', linestyle=':', lw=2.5, label="Reference Solution (0.332)")

    for name, info in models_dict.items():
        if info['history'] is not None:
            epochs = np.arange(len(info['history']))
            ax1.plot(epochs, info['history'], color=info['color'], ls=info['ls'], lw=info['lw'], alpha=0.85, label=name)

    ax1.set_title("Convergence of Wall Shear Stress $f''(0)$")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Wall Shear Stress")
    ax1.set_ylim(-0.5, 1.0)  # Keeps bounds reasonable if Poly explodes
    ax1.legend()

    # --- PLOT 2: Velocity Profile ---
    ax2 = plt.subplot(1, 3, 2)
    ax2.plot(sol.t, sol.y[1], 'k:', lw=3, zorder=10, label="Reference Solution")

    for name, info in models_dict.items():
        _, df_pred, _, _ = get_gradients(info['model'], test_eta)
        u_pred = df_pred.detach().cpu().numpy()
        ax2.plot(eta_plot, u_pred, color=info['color'], ls=info['ls'], lw=info['lw'], alpha=0.85, label=name)

    ax2.set_title("Velocity Profile Comparison")
    ax2.set_xlabel(r"Similarity Variable ($\eta$)")
    ax2.set_ylabel(r"Velocity Ratio ($u / U_\infty$)")
    ax2.set_ylim(-0.2, 1.2)
    ax2.legend(loc="lower right")

    # --- PLOT 3: Absolute Spatial Error ---
    ax3 = plt.subplot(1, 3, 3)

    for name, info in models_dict.items():
        _, df_pred, _, _ = get_gradients(info['model'], test_eta)
        u_pred = df_pred.detach().cpu().numpy()
        error = np.abs(u_pred - u_ref)
        # Use log scale for error to clearly show the magnitude of difference
        ax3.semilogy(eta_plot, error, color=info['color'], ls=info['ls'], lw=info['lw'], alpha=0.85, label=name)

    ax3.set_title("Absolute Spatial Error $|u_{pred} - u_{ref}|$")
    ax3.set_xlabel(r"Similarity Variable ($\eta$)")
    ax3.set_ylabel("Absolute Error (Log Scale)")
    ax3.set_ylim(1e-6, 1e1)
    ax3.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("figures/ansatz_comparison_1x3.png", dpi=300)
    print("Saved figures/ansatz_comparison_1x3.png")
    plt.close()


def plot_physical_flow_field(winning_model):
    """Generates the 2D physical flow contours using the winning Exp Ansatz."""
    print("Generating 2D Physical Flow Field for the Exponential Ansatz...")
    winning_model.eval()

    U_inf = 1.0
    nu = 1e-4

    x_vals = np.linspace(0.05, 2.0, 300)
    y_vals = np.linspace(0.0, 0.1, 300)
    X, Y = np.meshgrid(x_vals, y_vals)

    eta = Y * np.sqrt(U_inf / (nu * X))
    eta = np.clip(eta, 0.0, 10.0)
    eta_tensor = torch.tensor(eta.flatten(), dtype=torch.float32).view(-1, 1).to(device)
    eta_tensor.requires_grad_(True)

    # Reconstruct kinematics from the winning PINN
    f, df, _, _ = get_gradients(winning_model, eta_tensor)
    f_np = f.detach().cpu().numpy().reshape(X.shape)
    df_np = df.detach().cpu().numpy().reshape(X.shape)

    # Reconstruct physical velocities
    u_vel = U_inf * df_np
    v_vel = 0.5 * np.sqrt(nu * U_inf / X) * (eta * df_np - f_np)
    delta = 4.9 * np.sqrt(nu * x_vals / U_inf)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # u-velocity
    cf1 = ax1.contourf(X, Y, u_vel, levels=100, cmap='coolwarm')
    ax1.plot(x_vals, delta, 'k--', linewidth=2, label="Boundary Layer Edge ($\delta_{99}$)")
    ax1.set_title("Streamwise Velocity $u(x,y)$")
    ax1.set_ylabel("$y$ (Vertical Distance)")
    ax1.legend(loc="upper left")
    fig.colorbar(cf1, ax=ax1, label="$u$ (m/s)")

    # v-velocity
    cf2 = ax2.contourf(X, Y, v_vel, levels=100, cmap='viridis')
    ax2.plot(x_vals, delta, 'k--', linewidth=2)
    ax2.set_title("Transverse Velocity $v(x,y)$")
    ax2.set_xlabel("$x$ (Distance along plate)")
    ax2.set_ylabel("$y$ (Vertical Distance)")
    fig.colorbar(cf2, ax=ax2, label="$v$ (m/s)")

    plt.tight_layout()
    plt.savefig("figures/physical_flow_field.png", dpi=300)
    print("Saved figures/physical_flow_field.png")
    plt.close()


def plot_asymptotic_failure(models_dict):
    print("Generating Extrapolation Failure Plot...")

    # Evaluate far beyond the training domain (0 to 25)
    test_eta = torch.linspace(0, 25, 300).view(-1, 1).to(device).requires_grad_(True)
    eta_plot = test_eta.detach().cpu().numpy()

    # Create the Plot
    plt.figure(figsize=(10, 6))

    # Highlight the domains
    plt.axvspan(0, 10, color='green', alpha=0.1, label='Training Domain ($\eta \in [0, 10]$)')
    plt.axvspan(10, 25, color='red', alpha=0.05, label='Extrapolation Domain ($\eta > 10$)')

    # Plot the ideal freestream
    plt.axhline(1.0, color='k', linestyle=':', lw=2.5, label="Ideal Freestream ($u/U_\infty = 1$)")

    # Plot all structural Ansatzes (Skipping Vanilla as it clutters the bottom)
    for name, info in models_dict.items():
        if name == "Vanilla PINN":
            continue

        _, df_pred, _, _ = get_gradients(info['model'], test_eta)
        u_pred = df_pred.detach().cpu().numpy()

        plt.plot(eta_plot, u_pred, color=info['color'], ls=info['ls'], lw=info['lw'], alpha=0.85, label=name)

    plt.title("Asymptotic Consistency and Extrapolation Failure", fontsize=15)
    plt.xlabel(r"Similarity Variable ($\eta$)", fontsize=13)
    plt.ylabel(r"Velocity Ratio ($u / U_\infty$)", fontsize=13)

    # Set y-limits to clearly show the explosion without ruining the scale
    plt.ylim(-0.5, 3.5)
    plt.xlim(0, 25)

    plt.legend(loc="upper left", framealpha=0.95)
    plt.tight_layout()

    plt.savefig("figures/extrapolation_failure.png", dpi=300)
    print("Saved to figures/extrapolation_failure.png")
    plt.close()

def main():
    sol = load_reference_solution()

    # Dictionary configuration maps to your new blasius_pinn.py names
    models_config = {
        "Vanilla PINN": {
            "class": VanillaPINN, "file": "vanilla_pinn", "color": "red", "ls": "-", "lw": 1.5
        },
        "Polynomial Ansatz": {
            "class": PolynomialAnsatzPINN, "file": "polynomial_ansatz_pinn", "color": "green", "ls": "-", "lw": 1.5
        },
        # "Squared Exp Ansatz": {
        #     "class": SquaredAnsatzPINN, "file": "square_exp_ansatz_pinn", "color": "orange", "ls": "--", "lw": 1.5
        # },
        "Exp Ansatz": {
            "class": ExpAnsatzPINN, "file": "exp_ansatz_pinn", "color": "blue", "ls": "-", "lw": 2.5
        },
        "Exact Ansatz": {
            "class": ExactAnsatzPINN, "file": "exact_ansatz_pinn", "color": "purple", "ls": "-.", "lw": 2.5
        }
    }

    models_dict = {}

    for name, config in models_config.items():
        print(f"Loading {name}...")
        model = config["class"]().to(device)
        try:
            model.load_state_dict(torch.load(f"data/{config['file']}.pth", map_location=device, weights_only=True))
            model.eval()
            history = np.load(f"data/{config['file']}_history.npy")

            models_dict[name] = {
                "model": model,
                "history": history,
                "color": config["color"],
                "ls": config["ls"],
                "lw": config["lw"]
            }
        except FileNotFoundError:
            print(f"Ensure {config['file']} was trained in blasius_pinn.py.")

    if not models_dict:
        print("No models loaded. Exiting.")
        return

    # Generate the unified 1x3 comparison plot
    plot_ansatz_comparison(models_dict, sol)

    if "Exact Ansatz" in models_dict:
        plot_physical_flow_field(models_dict["Exact Ansatz"]["model"])

    # Pass the dictionary to the extrapolation plot
    plot_asymptotic_failure(models_dict)


if __name__ == "__main__":
    main()