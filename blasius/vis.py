import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def load_ground_truth():
    """Generates the numerical solution for baseline comparison."""

    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    # Evaluate at exactly 100 points to match your PINN collocation points
    sol = solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206],
                    t_eval=np.linspace(0, 10, 100))
    return sol


def plot_model_performance(history, sol, u_pred):
    """Plots the convergence history of the wall shear stress and final velocity profile."""
    eta_plot = np.linspace(0, 10, 100)

    # In your training loop, history was saved every epoch
    epochs = np.arange(len(history))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Convergence of Wall Shear Stress
    ax1.plot(epochs, history, 'b-', marker='o', label="PINN $f''(0)$ Prediction")
    ax1.axhline(0.33206, color='r', linestyle='--', label="Ground Truth (0.33206)")
    ax1.set_title("Convergence of Wall Shear Stress")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("$f''(0)$")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Plot 2: Velocity Profile Comparison
    ax2.plot(sol.t, sol.y[1], 'r--', linewidth=2, label="Ground Truth")
    ax2.plot(eta_plot, u_pred, 'b-', alpha=0.6, linewidth=3, label="SA-PINN")
    ax2.set_title("Velocity Profile Comparison")
    ax2.set_xlabel("$\eta$ (Distance from wall)")
    ax2.set_ylabel("$f'(\eta)$ (Velocity)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.show()


def plot_sa_weights_evolution(history_lambda):
    """Plots the spatial evolution of the self-adaptive weights over epochs."""
    eta_points = np.linspace(0, 10, 100)

    plt.figure(figsize=(8, 5))

    # history_lambda contains snapshots every 1000 epochs.
    # We select specific indices to show the progression without cluttering the plot.
    indices_to_plot = [0, 2, 6, 10]
    colors = ['#d3d3d3', '#add8e6', '#4169e1', '#00008b']  # Light to dark blue

    for i, color in zip(indices_to_plot, colors):
        if i < len(history_lambda):
            epoch_num = i * 1000
            plt.plot(eta_points, history_lambda[i], color=color, linewidth=2,
                     label=f'Epoch {epoch_num}')

    plt.title("Evolution of Spatial Attention Weights ($\lambda$)")
    plt.xlabel("$\eta$ (Distance from wall)")
    plt.ylabel("Weight Magnitude $\lambda(\eta)$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_ntk_dynamics():
    """Plots the evolution of the NTK adaptive weight and the internal traces."""
    try:
        w_ntk = np.load("data/ntk_history_w.npy")
        trace_uu = np.load("data/ntk_history_trace_uu.npy")
        trace_rr = np.load("data/ntk_history_trace_rr.npy")
    except FileNotFoundError:
        print("Error: Could not find NTK .npy files.")
        return

    # In train_ntk, these were saved every 100 epochs
    epochs_ntk = np.arange(len(w_ntk)) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: The w_ntk weight over time
    ax1.plot(epochs_ntk, w_ntk, 'g-', linewidth=2)
    ax1.set_title("NTK Adaptive Weight ($w_{ntk}$) Evolution")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("$w_{ntk}$")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Traces on a log scale (Crucial for seeing the imbalance)
    ax2.semilogy(epochs_ntk, trace_uu, 'b-', label="Trace(UU) [Boundaries]")
    ax2.semilogy(epochs_ntk, trace_rr, 'r-', label="Trace(RR) [ODE Physics]")
    ax2.set_title("NTK Trace Magnitudes (Log Scale)")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Trace Magnitude")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    # 1. Generate the exact Scipy solution
    sol = load_ground_truth()

    # 2. Load the saved numpy arrays from your training script
    try:
        history = np.load("data/sa_history.npy")
        history_lambda = np.load("data/sa_history_lambda.npy")
        u_pred = np.load("data/sa_final_velocity.npy")
    except FileNotFoundError:
        print("Error: Could not find the .npy files. Ensure train_sa() has run completely.")
        return

    # 3. Generate Visualisations
    plot_model_performance(history, sol, u_pred)
    plot_sa_weights_evolution(history_lambda)

    plot_ntk_dynamics()


if __name__ == "__main__":
    main()