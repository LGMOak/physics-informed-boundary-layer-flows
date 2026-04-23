import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from blasius_pinn import BlasiusPINN, get_gradients


def load_reference_solution():
    def blasius_system(eta, y):
        f, df, ddf = y
        return [df, ddf, -0.5 * f * ddf]

    return solve_ivp(blasius_system, [0, 10], [0, 0, 0.33206], t_eval=np.linspace(0, 10, 200))


def plot_rff_thesis_figure():
    """Generates the 1x2 empirical failure analysis figure for the thesis."""

    plt.figure(figsize=(12, 5))

    # =========================================================
    # PLOT 1 (LEFT): Empirical Initial Loss Amplification
    # =========================================================
    ax1 = plt.subplot(1, 2, 1)

    # Sweep sigma from 0.5 to 50
    sigmas_emp = np.logspace(-0.3, 1.7, 15)
    empirical_losses = []
    collocation_points = torch.linspace(0, 10, 100).view(-1, 1).requires_grad_(True)

    print("Calculating Epoch 0 losses for amplification plot...")
    for sigma in sigmas_emp:
        sigma_losses = []
        # Average over 10 random initializations to get the Expected Value E[...]
        for seed in range(10):
            torch.manual_seed(seed)
            model = BlasiusPINN(scale=sigma)

            f, df, ddf, dddf = get_gradients(model, collocation_points)
            residual = 2 * dddf + f * ddf
            loss_ode = torch.mean(residual ** 2).item()
            sigma_losses.append(loss_ode)

        empirical_losses.append(np.mean(sigma_losses))

    # Plot empirical data
    ax1.loglog(sigmas_emp, empirical_losses, 'ko-', lw=2, label=r"Observed Initial Loss")

    # Plot theoretical reference line (Slope of 6 on log-log scale)
    # Anchor it to the first empirical point for visual alignment
    anchor = empirical_losses[0] / (sigmas_emp[0] ** 6)
    theoretical_line = anchor * (sigmas_emp ** 6)
    ax1.loglog(sigmas_emp, theoretical_line, 'r--', lw=2, label=r"Predicted $\mathcal{O}(\sigma^6)$ trend")

    ax1.set_title("PDE Loss Amplification", fontsize=14)
    ax1.set_xlabel(r"Frequency Scale ($\sigma$)", fontsize=12)
    ax1.set_ylabel(r"Expected Loss Magnitude", fontsize=12)
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.legend()

    # =========================================================
    # PLOT 2 (RIGHT): Saved Velocity Profiles
    # =========================================================
    ax2 = plt.subplot(1, 2, 2)
    sol = load_reference_solution()

    # Plot Ground Truth
    ax2.plot(sol.t, sol.y[1], 'r--', lw=2, zorder=10, label="Reference Solution")

    # Select sigmas that show the transition from smooth to chaotic
    sigmas_saved = [0.1, 1.0, 10.0, 50.0]
    colors = ['blue', 'green', 'purple', 'black']

    print("Loading saved models for velocity profiles...")
    for idx, sigma in enumerate(sigmas_saved):
        try:
            model = BlasiusPINN(scale=sigma)
            model.load_state_dict(
                torch.load(f"data/blasius_model_rff_sigma_{sigma}.pth", map_location="cpu", weights_only=True))
            model.eval()

            test_eta = torch.linspace(0, 10, 200).view(-1, 1).requires_grad_(True)
            _, df_pred, _, _ = get_gradients(model, test_eta)

            ax2.plot(test_eta.detach().numpy(), df_pred.detach().numpy(),
                     color=colors[idx], lw=1.5, alpha=0.8, label=f"PINN ($\sigma={sigma}$)")
        except FileNotFoundError:
            print(f"Model for sigma={sigma} not found. Skipping...")

    ax2.set_title("RFF Velocity Profiles", fontsize=14)
    ax2.set_xlabel(r"$\eta$ (Spatial Coordinate)", fontsize=12)
    ax2.set_ylabel(r"$u / U_\infty$", fontsize=12)
    ax2.set_ylim(-1.5, 2.0)
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc='lower right', fontsize=10)

    plt.tight_layout()
    plt.savefig("figures/rff_thesis_figure.png", dpi=300)
    print("Saved 'figures/rff_thesis_figure.png' successfully.")
    plt.show()


if __name__ == "__main__":
    plot_rff_thesis_figure()