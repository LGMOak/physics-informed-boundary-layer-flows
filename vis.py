import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from blasius_pinn import BlasiusPINN, get_gradients

device = torch.device("cuda" if torch.cuda.is_available() else "xpu")


def load_ground_truth():
    """Generates the highly accurate Scipy solution."""

    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    return solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206],
                     t_eval=np.linspace(0, 10, 100))


def main():
    # 1. Load Data and Model
    sol = load_ground_truth()

    try:
        history = np.load("data/blasius_history.npy")
    except FileNotFoundError:
        print("Could not find history file.")
        return

    model = BlasiusPINN().to(device)
    model.load_state_dict(torch.load("data/blasius_pinn_model.pth", map_location=device, weights_only=True))
    model.eval()

    # 2. Get PINN Predictions
    test_eta = torch.linspace(0, 10, 100).view(-1, 1).to(device)
    _, df_pred, _, _ = get_gradients(model, test_eta)

    u_pred = df_pred.detach().cpu().numpy().flatten()
    u_true = sol.y[1]

    absolute_error = np.abs(u_pred - u_true)

    # 3. Plotting
    epochs = np.arange(len(history))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Wall Shear Stress Convergence
    ax1.plot(epochs, history, 'b-', label="PINN $f''(0)$ Prediction")
    ax1.axhline(0.33206, color='r', linestyle='--', label="Ground Truth (0.33206)")
    ax1.set_title("Convergence of Wall Shear Stress")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("$f''(0)$")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Plot 2: Velocity Profile
    ax2.plot(sol.t, u_true, 'r--', linewidth=2, label="Ground Truth")
    ax2.plot(test_eta.detach().cpu().numpy(), u_pred, 'b-', alpha=0.6, linewidth=3, label="Ansatz PINN")
    ax2.set_title("Velocity Profile Comparison")
    ax2.set_xlabel("$\eta$ (Distance from wall)")
    ax2.set_ylabel("$f'(\eta)$ (Velocity)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Plot 3: Absolute Spatial Error
    ax3.plot(sol.t, absolute_error, 'm-', linewidth=2)
    ax3.set_title("Absolute Spatial Error")
    ax3.set_xlabel("$\eta$")
    ax3.set_ylabel("$|u_{pred} - u_{true}|$")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/ansatz_solution.png", dpi=300)
    print("Saved visualisation to figures/ansatz_solution.png")
    plt.show()


if __name__ == "__main__":
    main()