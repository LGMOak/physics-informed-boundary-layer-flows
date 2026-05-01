import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root_scalar
from fs_deeponet import DeepONet

plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': 0.5})

def get_scipy_alpha(beta, eta_max=10.0):
    """Computes f''(0) using classical numerical methods based on beta regime."""
    if beta >= 0.0:
        # BVP formulation for attached/accelerating flows
        def ode_bvp(eta, y):
            f, df, d2f = y
            return np.vstack((df, d2f, -f * d2f - beta * (1.0 - df ** 2)))

        def bc_bvp(ya, yb):
            return np.array([ya[0], ya[1], yb[1] - 1.0])

        eta_eval = np.linspace(0, eta_max, 200)
        y_guess = np.zeros((3, 200))
        y_guess[1] = eta_eval / eta_max

        # High tolerance for benchmark ground-truth
        res = solve_bvp(ode_bvp, bc_bvp, eta_eval, y_guess, tol=1e-8)
        if res.success:
            return res.y[2, 0]  # Return f''(0)
        return np.nan
    else:
        # IVP Shooting Method for decelerating flows
        def ode_ivp(eta, y):
            f, df, d2f = y
            return [df, d2f, -f * d2f - beta * (1.0 - df ** 2)]

        def shooting_residual(s):
            sol = solve_ivp(ode_ivp, [0, eta_max], [0.0, 0.0, s])
            return sol.y[1, -1] - 1.0

        try:
            # Bracket between 0.0 (separation) and 0.5 (Blasius)
            res_root = root_scalar(shooting_residual, bracket=[0.0, 0.5], method='brentq', xtol=1e-12)
            return res_root.root  # s_exact is f''(0)
        except ValueError:
            return np.nan


def comprehensive_analysis():
    print("--- Comprehensive Error Analysis: DeepONet vs. SciPy vs. FD Baseline ---")
    device = torch.device("cpu")
    model = DeepONet().to(device)

    try:
        model.load_state_dict(torch.load('data/fs_deeponet.pth', map_location=device, weights_only=True))
        print("DeepONet loaded successfully.\n")
    except FileNotFoundError:
        print("Error: data/fs_deeponet.pth not found. Ensure model is trained.")
        return
    model.eval()

    # Ground truth data from Schlichting's Boundary-Layer Theory (Table 8.1)
    beta_vals = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.198837])
    alpha_num = np.array([1.233, 1.178, 1.120, 1.059, 0.996, 0.928, 0.854, 0.775, 0.687, 0.587, 0.470, 0.319, 0.000])

    alpha_pinn = []
    alpha_scipy = []

    error_pinn = []
    error_scipy = []

    print(
        f"{'Beta':>8} | {'Exact':>12} | {'SciPy':>12} | {'DeepONet':>12} | {'SciPy Err':>10} | {'DeepONet Err':>12}")
    print("-" * 82)

    for b, a_true in zip(beta_vals, alpha_num):
        # 1. SciPy Evaluation
        a_scipy = get_scipy_alpha(b)
        err_scipy = abs(a_scipy - a_true) if not np.isnan(a_scipy) else float('inf')

        # 2. DeepONet Evaluation
        b_tensor = torch.tensor([[b]], dtype=torch.float32, device=device)
        eta_tensor = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True, device=device)

        f_pred = model(b_tensor, eta_tensor)
        df_pred = torch.autograd.grad(f_pred, eta_tensor, create_graph=True)[0]
        ddf_pred = torch.autograd.grad(df_pred, eta_tensor)[0]

        a_pinn = ddf_pred.item()
        err_pinn = abs(a_pinn - a_true)

        # Store results
        alpha_scipy.append(a_scipy)
        alpha_pinn.append(a_pinn)
        error_scipy.append(err_scipy)
        error_pinn.append(err_pinn)

        print(f"{b:8.4f} | {a_true:12.6f} | {a_scipy:12.6f} | {a_pinn:12.6f} | {err_scipy:10.2e} | {err_pinn:12.2e}")

    # ==========================================
    # Plotting the Triple Comparison
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: Overlay of Predictions
    ax1.plot(beta_vals, alpha_num, 'k-', lw=3, alpha=0.4, label='Ground Truth Literature')
    ax1.plot(beta_vals, alpha_scipy, 'b--', lw=2, label='SciPy Numerical')
    ax1.scatter(beta_vals, alpha_pinn, color='red', zorder=5, label='DeepONet Prediction')
    ax1.axvline(0, color='gray', linestyle=':', lw=1)
    ax1.set_xlabel(r"Pressure Gradient Parameter ($\beta$)")
    ax1.set_ylabel(r"Wall Shear Stress $\alpha = f''(0)$")
    ax1.set_title("Skin Friction Comparison")
    ax1.legend()

    # Plot 2: Log-Scale Absolute Error Profiles
    ax2.plot(beta_vals, error_scipy, 'b-s', lw=2, markersize=6, label='SciPy Error')
    ax2.plot(beta_vals, error_pinn, 'r-o', lw=2, markersize=6, label='DeepONet Error')
    ax2.set_yscale('log')
    ax2.axvspan(-0.1988, 0, color='red', alpha=0.1, label='Adverse Gradient Region')
    ax2.axvline(-0.1988, color='k', linestyle='--', label='Separation Limit')
    ax2.set_xlabel(r"Pressure Gradient Parameter ($\beta$)")
    ax2.set_ylabel(r"Absolute Error $| \alpha - \alpha_{gt} |$")
    ax2.set_title("Prediction Error Profile")
    ax2.legend()

    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/error_analysis.png', dpi=300)
    print("\nSaved plot to figures/error_analysis.png")
    plt.show()


if __name__ == '__main__':
    comprehensive_analysis()