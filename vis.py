import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from blasius_pinn import BlasiusPINN, get_gradients, compute_ntk, device
import scipy.linalg


def load_ground_truth():
    """Generates the numerical solution for baseline comparison."""

    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    sol = solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206],
                    t_eval=np.linspace(0, 10, 200))
    return sol


def plot_model_performance(history, sol, model):
    """Plots the convergence history and the final velocity profile."""
    # Generate PINN predictions
    test_eta = torch.linspace(0, 10, 100).view(-1, 1).requires_grad_(True)
    _, df_pred, _, _ = get_gradients(model, test_eta)

    eta_plot = test_eta.detach().numpy()
    u_plot = df_pred.detach().numpy()

    plt.figure(figsize=(12, 5))

    # Plot 1: Convergence of Wall Shear Stress
    plt.subplot(1, 2, 1)
    plt.plot(history, label="PINN f''(0) Prediction")
    plt.axhline(0.332, color='r', linestyle='--', label="Ground Truth (0.332)")
    plt.title("Convergence of Wall Shear Stress")
    plt.xlabel("Epochs")
    plt.ylabel("f''(0)")
    plt.legend()

    # Plot 2: Velocity Profile Comparison
    plt.subplot(1, 2, 2)
    plt.plot(sol.t, sol.y[1], 'r--', label="Ground Truth")
    plt.plot(eta_plot, u_plot, 'b-', alpha=0.6, label="PINN")
    plt.title("Velocity Profile Comparison")
    plt.xlabel("eta")
    plt.ylabel("u / U_inf")
    plt.legend()

    plt.tight_layout()
    plt.savefig("figures/solution.png")
    plt.show()


def plot_ntk_spectrum(model):
    """Calculates and plots the NTK eigenvalue spectrum."""
    ntk_eta = torch.linspace(0, 10, 100).view(-1, 1)
    _, eigenvalues = compute_ntk(model, ntk_eta)

    plt.figure(figsize=(6, 5))
    plt.semilogy(eigenvalues, 'k.-')
    plt.title("NTK Eigenvalue Spectrum")
    plt.xlabel("Index (i)")
    plt.ylabel("Eigenvalue $\lambda_i$")
    plt.grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("figures/ntk_eigenspectrum.png")
    plt.show()


def plot_fourier_error(model, sol):
    """Calculates and plots the spatial error in the frequency domain."""
    # Extract uniform grid from the ground truth
    eta_uniform = sol.t
    u_true = sol.y[1]  # Ground truth velocity profile (f')
    N = len(eta_uniform)

    # Generate PINN predictions on the exact same grid
    eta_tensor = torch.tensor(eta_uniform, dtype=torch.float32).view(-1, 1).requires_grad_(True)
    _, df_pred, _, _ = get_gradients(model, eta_tensor)
    u_pred = df_pred.detach().numpy().flatten()

    # Calculate the spatial error
    spatial_error = np.abs(u_pred - u_true)

    # Perform Fast Fourier Transform
    # Apply a Hanning window function to prevent spectral leakage
    # since boundary layer is not a perfectly periodic signal.
    window = np.hanning(N)
    fft_error = np.fft.rfft(spatial_error * window)

    # Get the power spectrum (magnitude squared)
    power_spectrum = np.abs(fft_error) ** 2

    # Get the corresponding frequencies (wave numbers)
    frequencies = np.fft.rfftfreq(N, d=(10.0 / N))

    # Visualisation
    plt.figure(figsize=(12, 5))

    # Plot spatial error for context
    plt.subplot(1, 2, 1)
    plt.plot(eta_uniform, spatial_error, 'm-')
    plt.title("Absolute Spatial Error")
    plt.xlabel("$\eta$")
    plt.ylabel("$|u_{pred} - u_{true}|$")
    plt.grid(True, alpha=0.3)

    # Plot Fourier error spectrum
    plt.subplot(1, 2, 2)
    # Discard the DC component (index 0) to better see the decay
    plt.loglog(frequencies[1:], power_spectrum[1:], 'ko-')
    plt.title("Fourier Error Spectrum")
    plt.xlabel("Wave Number / Frequency")
    plt.ylabel("Error Power Spectrum (Magnitude)")
    plt.grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("figures/fourier_error.png")
    plt.show()


def plot_local_ntk_diagnostics(model):
    """
    Analyzes the spatial distribution of the NTK and its eigenvectors
    to diagnose local spectral bias in the boundary layer.
    """
    print("Computing high-resolution NTK...")
    # Use a high-resolution grid for smooth plots
    eta_np = np.linspace(0, 10, 200)
    ntk_eta = torch.tensor(eta_np, dtype=torch.float32).view(-1, 1)

    # We only need the kernel matrix K from your existing function
    K, _ = compute_ntk(model, ntk_eta)

    # Recompute eigendecomposition to extract the eigenvectors (modes)
    eigenvalues, eigenvectors = scipy.linalg.eigh(K)

    # Sort in descending order (largest eigenvalues first)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # The diagonal of the NTK matrix represents the pointwise "learning rate"
    ntk_diagonal = np.diag(K)

    plt.figure(figsize=(16, 5))

    # Plot A: Pointwise NTK Diagonal
    plt.subplot(1, 3, 1)
    plt.plot(eta_np, ntk_diagonal, 'b-', lw=2)
    plt.axvspan(0, 5, color='red', alpha=0.1, label='Approx. Boundary Layer')
    plt.title("Diagnostic A: Pointwise NTK Diagonal\n(Local Learning Rate)")
    plt.xlabel("eta")
    plt.ylabel("K(eta, eta)")
    plt.legend()
    plt.grid(True, alpha=0.5)

    # Plot B1: Fastest Learning Mode
    plt.subplot(1, 3, 2)
    plt.plot(eta_np, eigenvectors[:, 0], 'g-', lw=2)
    plt.title(f"Diagnostic B1: Fastest Mode\n(Eigenvalue = {eigenvalues[0]:.2e})")
    plt.xlabel("eta")
    plt.ylabel("Eigenvector Amplitude")
    plt.grid(True, alpha=0.5)

    # Plot B2: Slowest Learning Mode
    # We take a very small eigenvalue mode (avoiding the absolute last
    # ones which can be pure numerical noise in overparameterized networks)
    slow_idx = len(eigenvalues) - 10
    plt.subplot(1, 3, 3)
    plt.plot(eta_np, eigenvectors[:, slow_idx], 'r-', lw=1.5)
    plt.axvspan(0, 5, color='red', alpha=0.1)
    plt.title(f"Diagnostic B2: Slowest Mode\n(Eigenvalue = {eigenvalues[slow_idx]:.2e})")
    plt.xlabel("eta")
    plt.ylabel("Eigenvector Amplitude")
    plt.grid(True, alpha=0.5)

    plt.tight_layout()
    plt.savefig("figures/local_ntk_diagnostics.png")
    plt.show()

def plot_residual_heatmap():
    """Plots the evolution of the PDE residual across space and training epochs."""
    try:
        res_history = np.load("data/residual_history.npy")
    except FileNotFoundError:
        print("Residual history not found. Please update and rerun blasius_pinn.py.")
        return

    epochs = np.arange(0, res_history.shape[0] * 100, 100)
    eta_points = np.linspace(0, 10, res_history.shape[1])

    # Create meshgrid for plotting
    Eta, Epochs = np.meshgrid(eta_points, epochs)

    plt.figure(figsize=(10, 6))
    # Use pcolormesh with a log scale to handle the massive drop in error
    from matplotlib.colors import LogNorm
    c = plt.pcolormesh(Eta, Epochs, res_history, cmap='magma',
                       norm=LogNorm(vmin=1e-4, vmax=res_history.max()), shading='auto')

    plt.colorbar(c, label="Absolute PDE Residual Magnitude (Log Scale)")
    plt.title("Diagnostic C: Spatiotemporal Residual Evolution")
    plt.xlabel("eta (Spatial Domain)")
    plt.ylabel("Training Epochs")
    plt.axvline(5.0, color='white', linestyle='--', alpha=0.5, label="Approx. Boundary Layer Edge")
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("figures/residual_heatmap.png")
    plt.show()


def main():
    sol = load_ground_truth()

    # Load the trained model and history
    model = BlasiusPINN()
    model.load_state_dict(torch.load("data/blasius_pinn_model.pth", weights_only=True, map_location=device))
    model.eval()
    history = np.load("data/blasius_history.npy")

    # --- Existing Visualisations ---
    plot_model_performance(history, sol, model)
    plot_ntk_spectrum(model)
    plot_fourier_error(model, sol)

    # --- NEW: Local Spectral Bias Diagnostics ---
    print("Generating local NTK diagnostics...")
    plot_local_ntk_diagnostics(model)

    print("Generating spatiotemporal residual heatmap...")
    plot_residual_heatmap()


if __name__ == "__main__":
    main()