import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar
from fs_deeponet import DeepONet

# Set academic styling
plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': 0.5})


def run_benchmark():
    beta_test = -0.1985  # Pushing extremely close to the Hartree limit (-0.1988)
    eta_max = 10.0

    print(f"--- Running Benchmark at β = {beta_test} ---")

    # ==========================================
    # 1. SCIPY CLASSICAL SHOOTING METHOD
    # ==========================================
    def ode_ivp(eta, y):
        f, df, d2f = y
        return [df, d2f, -f * d2f - beta_test * (1.0 - df ** 2)]

    def shooting_residual(s):
        sol = solve_ivp(ode_ivp, [0, eta_max], [0.0, 0.0, s], dense_output=True)
        return sol.y[1, -1] - 1.0  # Freestream Error

    print("Attempting classical root-finding (Brent)...")
    try:
        # We tighten the tolerance to force Brent to try harder
        res_root = root_scalar(shooting_residual, bracket=[0.0, 0.5], method='brentq', xtol=1e-12)
        s_exact = res_root.root
        sol_scipy = solve_ivp(ode_ivp, [0, eta_max], [0.0, 0.0, s_exact], t_eval=np.linspace(0, 10, 100))
        scipy_u = sol_scipy.y[1]
        scipy_error = abs(scipy_u[-1] - 1.0)
        print(f"SciPy converged. Freestream Error: {scipy_error:.2e}")
    except Exception as e:
        print(f"SciPy Failed: {e}")
        scipy_u = np.zeros(100)
        scipy_error = float('inf')

    # ==========================================
    # 2. DEEPONET EVALUATION
    # ==========================================
    print("Evaluating DeepONet...")
    model = DeepONet()
    model.load_state_dict(torch.load('data/fs_deeponet.pth', map_location='cpu', weights_only=True))
    model.eval()

    eta_vals = torch.linspace(0, 10, 100).view(-1, 1).requires_grad_(True)
    beta_tensor = torch.full((100, 1), beta_test, dtype=torch.float32)

    # Forward pass and autograd
    u_pred = model(beta_tensor, eta_vals)
    df = torch.autograd.grad(u_pred, eta_vals, torch.ones_like(u_pred), create_graph=True)[0]
    ddf = torch.autograd.grad(df, eta_vals, torch.ones_like(df), create_graph=True)[0]
    dddf = torch.autograd.grad(ddf, eta_vals, torch.ones_like(ddf), create_graph=True)[0]

    # Calculate exact PDE residual
    pde_res = dddf + u_pred * ddf + beta_tensor * (1.0 - df ** 2)
    pde_res_np = pde_res.detach().numpy().flatten()

    pinn_u = df.detach().numpy().flatten()
    pinn_error = abs(pinn_u[-1] - 1.0)
    print(f"DeepONet Freestream Error: {pinn_error:.2e}")

    # ==========================================
    # 3. PLOTTING THE COMPARISON
    # ==========================================
    plt.figure(figsize=(12, 5))

    # Plot 1: Velocity Profiles
    plt.subplot(1, 2, 1)
    plt.plot(np.linspace(0, 10, 100), scipy_u, 'k--', lw=2, label=f"SciPy (Error: {scipy_error:.1e})")
    plt.plot(eta_vals.detach().numpy(), pinn_u, 'r-', lw=2, label=f"DeepONet (Error: {pinn_error:.1e})")
    plt.axhline(1.0, color='gray', linestyle=':', label='Target Boundary Condition')
    plt.title(f"Velocity Profiles at β = {beta_test}")
    plt.xlabel("$\eta$")
    plt.ylabel("$f'(\eta)$")
    plt.legend()

    # Plot 2: DeepONet Physics Residual
    plt.subplot(1, 2, 2)
    plt.plot(eta_vals.detach().numpy(), np.abs(pde_res_np), 'b-', lw=2)
    plt.yscale('log')
    plt.title("DeepONet Exact PDE Residual")
    plt.xlabel("$\eta$")
    plt.ylabel("|Residual| (Log Scale)")

    plt.tight_layout()
    plt.savefig('figures/benchmark_failure.png', dpi=300)
    print("Saved figures/benchmark_failure.png")
    plt.show()


if __name__ == '__main__':
    run_benchmark()