import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from blasius_pinn import BlasiusPINN, get_gradients


def load_ground_truth():
    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    return solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206], t_eval=np.linspace(0, 10, 200))


def compute_empirical_ntk(model, x_points):
    model.eval()
    N = x_points.shape[0]
    jacobian = []

    for i in range(N):
        model.zero_grad()
        out = model(x_points[i:i + 1])
        out.backward()
        grads = [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
        jacobian.append(torch.cat(grads).detach().cpu().numpy())

    J = np.array(jacobian)
    K = J @ J.T
    eigenvalues, _ = np.linalg.eigh(K)
    return np.sort(eigenvalues)[::-1]


def main():
    sol = load_ground_truth()
    sigmas = [4.0, 5.0, 5.5, 6.0]
    colors = ['blue', 'orange', 'green', 'purple', 'black', 'red', 'cyan', 'yellow', 'pink']

    plt.figure(figsize=(18, 5))

    # Setup subplots
    ax1 = plt.subplot(1, 3, 1)
    ax2 = plt.subplot(1, 3, 2)
    ax3 = plt.subplot(1, 3, 3)

    ax1.axhline(0.332, color='r', linestyle='--', label="Ground Truth")
    ax2.plot(sol.t, sol.y[1], 'r--', label="Ground Truth")

    for idx, sigma in enumerate(sigmas):
        print(f"Processing sigma = {sigma}...")
        model = BlasiusPINN(scale=sigma)
        model.load_state_dict(torch.load(f"blasius_model_rff_sigma_{sigma}.pth", map_location="cpu", weights_only=True))
        model.eval()

        history = np.load(f"blasius_history_rff_sigma_{sigma}.npy")

        # 1. Plot History
        ax1.plot(history, color=colors[idx], alpha=0.7, label=f"$\sigma$ = {sigma}")

        # 2. Plot Velocity Profile
        test_eta = torch.linspace(0, 10, 100).view(-1, 1).requires_grad_(True)
        _, df_pred, _, _ = get_gradients(model, test_eta)
        ax2.plot(test_eta.detach().numpy(), df_pred.detach().numpy(), color=colors[idx], label=f"$\sigma$ = {sigma}")

        # 3. Plot NTK Spectrum
        ntk_eta = torch.linspace(0, 10, 100).view(-1, 1)
        eigenvalues = compute_empirical_ntk(model, ntk_eta)
        ax3.semilogy(eigenvalues, '.-', color=colors[idx], label=f"$\sigma$ = {sigma}")

    # Formatting
    ax1.set_title("Wall Shear Stress Convergence")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("f''(0)")
    ax1.legend()

    ax2.set_title("Velocity Profile")
    ax2.set_xlabel("$\eta$")
    ax2.set_ylabel("$u / U_\infty$")
    ax2.legend()

    ax3.set_title("NTK Eigenvalue Spectrum")
    ax3.set_xlabel("Index (i)")
    ax3.set_ylabel("Eigenvalue $\lambda_i$")
    ax3.grid(True, which="both", ls="--", alpha=0.5)
    ax3.legend()

    plt.tight_layout()
    plt.savefig("extra_reduced_spectrum.png")
    plt.show()


if __name__ == "__main__":
    main()