import torch
import numpy as np
import matplotlib.pyplot as plt
from fs_deeponet import DeepONet
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root_scalar

# Set default plot styling for academic aesthetics
plt.rcParams.update({
    'font.size': 12,
    'axes.grid': True,
    'grid.alpha': 0.6,
    'grid.linestyle': '--',
    'lines.linewidth': 2
})


def plot_velocity_profiles():
    print("Generating Spatial Velocity Profiles...")
    model = DeepONet()
    try:
        # Load your Self-Adaptive model
        model.load_state_dict(torch.load('data/fs_deeponet.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Model data/fs_deeponet.pth not found. Skipping plot.")
        return
    model.eval()

    # Representative betas: Accelerating, Blasius, Weak Adverse, Separation
    betas_to_plot = [1.0, 0.0, -0.15, -0.1988]
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']  # Distinct academic colors

    eta_vals = torch.linspace(0, 10, 100).view(-1, 1).requires_grad_(True)

    plt.figure(figsize=(8, 6))

    for beta, color in zip(betas_to_plot, colors):
        tensor_beta = torch.full((100, 1), beta, dtype=torch.float32)

        # Forward pass (Ansatz is already baked into your fs_deeponet.py)
        u = model(tensor_beta, eta_vals)

        # Calculate velocity (f')
        u_eta = torch.autograd.grad(u, eta_vals, torch.ones_like(u), create_graph=False)[0]

        plt.plot(eta_vals.detach().numpy(), u_eta.detach().numpy(),
                 color=color, label=rf'$\beta={beta}$')

    plt.title('DeepONet Velocity Profiles across Parameter Space')
    plt.xlabel(r'Similarity Variable ($\eta$)')
    plt.ylabel(r"Velocity Ratio $f^{\prime}(\eta)$")
    plt.axhline(1.0, color='k', linestyle=':', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig('figures/1_velocity_profiles.png', dpi=300)
    plt.close()
    print("Saved figures/1_velocity_profiles.png")


def plot_lambda_distribution():
    print("Generating Lambda Distribution Plot...")
    try:
        lambda_vals = np.load('data/lambda_distribution.npy')
    except FileNotFoundError:
        print("data/lambda_distribution.npy not found. Skipping plot.")
        return

    # Recreate the 150-point array used during training
    beta_sep = np.linspace(-0.198838, 0, 100)
    beta_smooth = np.linspace(0, 4 / 3, 50)
    beta_vals = np.concatenate([beta_sep, beta_smooth])

    plt.figure(figsize=(8, 5))

    plt.plot(beta_vals, lambda_vals, color='purple', label=r'Mean $\lambda$ Weight')

    plt.axvline(-0.1988, color='black', linestyle='--', alpha=0.8, label='Hartree Limit (Separation)')

    plt.title('Self-Adaptive Weights: Autonomous Detection of Parametric Stiffness')
    plt.xlabel(r'Pressure Gradient Parameter ($\beta$)')
    plt.ylabel(r'Loss Weight $\lambda$ (Log Scale)')
    plt.legend()

    plt.tight_layout()
    plt.savefig('figures/2_lambda_distribution.png', dpi=300)
    plt.close()
    print("Saved figures/2_lambda_distribution.png")


def plot_parametric_skin_friction():
    print("Generating Skin Friction (Parametric Bias) Plot with Ground Truth...")

    model_sa = DeepONet()
    try:
        model_sa.load_state_dict(torch.load('data/fs_deeponet.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Model data/fs_deeponet.pth not found. Skipping plot.")
        return
    model_sa.eval()

    # High resolution sweep near separation
    beta_range = np.linspace(-0.1988, 1.0, 60)

    sa_f_pp = []
    gt_f_pp = []

    # We will use a running guess for the BVP solver to make it fast and stable
    eta_eval = np.linspace(0, 10.0, 100)
    y_guess_bvp = np.zeros((3, 100))
    y_guess_bvp[1] = eta_eval / 10.0

    # Evaluate backwards (from beta=1.0 down to -0.1988) so the BVP running guess works smoothly
    for beta in reversed(beta_range):
        # 1. Pytorch Prediction
        eta_wall = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
        beta_tensor = torch.tensor([[beta]], dtype=torch.float32)

        u_sa = model_sa(beta_tensor, eta_wall)
        f_p_sa = torch.autograd.grad(u_sa, eta_wall, create_graph=True)[0]
        f_pp_sa = torch.autograd.grad(f_p_sa, eta_wall)[0]

        # 2. SciPy Ground Truth
        truth_val = None
        if beta >= 0.0:
            def ode_bvp(eta, y):
                f, df, d2f = y
                return np.vstack((df, d2f, -f * d2f - beta * (1.0 - df ** 2)))

            def bc_bvp(ya, yb):
                return np.array([ya[0], ya[1], yb[1] - 1.0])

            res = solve_bvp(ode_bvp, bc_bvp, eta_eval, y_guess_bvp, tol=1e-5)
            if res.success:
                truth_val = res.y[2, 0]  # f''(0) is the 3rd variable evaluated at eta=0
                y_guess_bvp = res.y  # Update guess for next step
                eta_eval = res.x
        else:
            def ode_ivp(eta, y):
                f, df, d2f = y
                return [df, d2f, -f * d2f - beta * (1.0 - df ** 2)]

            def shooting_residual(s):
                sol = solve_ivp(ode_ivp, [0, 10.0], [0.0, 0.0, s])
                return sol.y[1, -1] - 1.0

            try:
                res_root = root_scalar(shooting_residual, bracket=[0.0, 0.5], method='brentq')
                truth_val = res_root.root  # The root 's' is literally f''(0)
            except ValueError:
                truth_val = np.nan  # If it fails to converge

        sa_f_pp.append(f_pp_sa.item())
        gt_f_pp.append(truth_val)

    # Reverse the lists back so they plot left-to-right (-0.1988 to 1.0)
    sa_f_pp.reverse()
    gt_f_pp.reverse()

    # Calculate Mean Absolute Error (MAE)
    sa_arr = np.array(sa_f_pp)
    gt_arr = np.array(gt_f_pp)
    valid_idx = ~np.isnan(gt_arr)
    mae = np.mean(np.abs(sa_arr[valid_idx] - gt_arr[valid_idx]))
    print(f"\n---> DeepONet Skin Friction Mean Absolute Error (MAE): {mae:.5f}")

    plt.figure(figsize=(9, 6))

    # Plot Ground Truth first so it sits behind the prediction
    plt.plot(beta_range, gt_f_pp, 'k--', linewidth=2.5, alpha=0.7, label="Numerical Ground Truth")

    # Plot the predicted skin friction
    plt.plot(beta_range, sa_f_pp, 'g-', linewidth=2, label="SA-DeepONet Prediction")

    # Ground truth marker for flow separation
    plt.plot(-0.1988, 0, 'ko', markersize=8, label="Theoretical Separation ($f''(0)=0$)")

    plt.axhline(0, color='black', lw=1)
    plt.axvline(-0.1988, color='gray', lw=1, ls=':')

    plt.xlabel(r'Pressure Gradient Parameter ($\beta$)')
    plt.ylabel(r'Wall Shear Stress $f^{\prime\prime}(0)$')
    plt.title(f'DeepONet Skin Friction Accuracy\nMean Absolute Error: {mae:.4f}')
    plt.legend()

    plt.tight_layout()
    plt.savefig('figures/3_sa_skin_friction.png', dpi=300)
    plt.close()
    print("Saved figures/3_sa_skin_friction.png")


if __name__ == '__main__':
    plot_velocity_profiles()
    plot_lambda_distribution()
    plot_parametric_skin_friction()

    print("\nAll visualisations generated successfully. Check the 'figures' folder.")