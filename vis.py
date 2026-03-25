import torch
import numpy as np
import matplotlib.pyplot as plt
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def plot_stress_test(model):
    # Define the two test cases
    test_betas = [0.5, -0.198838]
    colors = ['blue', 'red']
    labels = ['Accelerating ($\\beta=0.5$)', 'Separation ($\\beta=-0.1988$)']

    eta_vals = np.linspace(0, 10, 100)
    tensor_eta = torch.tensor(eta_vals, dtype=torch.float32).view(-1, 1)

    plt.figure(figsize=(8, 6))

    # Get Numerical Ground Truth
    gt_data = generate_fs_data(test_betas, num_eta_points=100)

    model.eval()
    for i, beta in enumerate(test_betas):
        # Model Prediction
        tensor_beta = torch.full((100, 1), beta, dtype=torch.float32)
        with torch.no_grad():
            # Ensure model is in eval mode and we use no_grad for speed
            pred_u = model(tensor_beta, tensor_eta).detach().cpu().numpy().flatten()

        # Plot GT (Dashed)
        plt.plot(gt_data[i]['eta'], gt_data[i]['u'], '--', color=colors[i], alpha=0.6, label=f"{labels[i]} (Exact)")
        # Plot Prediction (Solid)
        plt.plot(eta_vals, pred_u, '-', color=colors[i], label=f"{labels[i]} (DeepONet)")

    plt.axhline(1.0, color='black', ls=':', alpha=0.5)
    plt.xlabel('$\\eta$ (Similarity Variable)')
    plt.ylabel("$f'(\\eta)$ (Velocity Ratio)")
    plt.title('DeepONet Stress Test: Separation Limit Analysis')
    plt.legend()
    plt.grid(True, ls=':', alpha=0.6)
    plt.savefig('figures/stress_test.png')
    print("Saved stress_test.png")


def plot_skin_friction(model):
    # Sweep beta from separation to accelerating flow
    beta_range = np.linspace(-0.1988, 1.0, 30)
    pred_f_double_prime_0 = []

    model.eval()
    for beta in beta_range:
        # We need eta=0 to calculate the gradient (wall shear)
        # Note: requires_grad=True is essential here even in eval mode
        eta_wall = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
        beta_tensor = torch.tensor([[beta]], dtype=torch.float32)

        u_wall = model(beta_tensor, eta_wall)

        # Calculate du/d_eta at the wall
        f_pp_0 = torch.autograd.grad(u_wall, eta_wall,
                                     grad_outputs=torch.ones_like(u_wall),
                                     create_graph=False)[0]

        pred_f_double_prime_0.append(f_pp_0.item())

    plt.figure(figsize=(8, 5))
    plt.plot(beta_range, pred_f_double_prime_0, 'ro-', markersize=4, label='DeepONet $f\'\'(0)$')

    # Add a horizontal line at 0 - the theoretical separation point
    plt.axhline(0, color='black', lw=1, ls='-')
    plt.axvline(-0.1988, color='gray', lw=1, ls='--', label='Hartree Limit')

    plt.xlabel('Wedge Parameter $\\beta$')
    plt.ylabel('Wall Shear $f\'\'(0)$')
    plt.title('Predicted Skin Friction across Parameter Space')
    plt.grid(True, ls='--', alpha=0.5)
    plt.legend()
    plt.savefig('figures/skin_friction_curve.png')
    print("Saved skin_friction_curve.png")


if __name__ == '__main__':
    model = DeepONet(branch_dim=32, trunk_dim=128, p_dim=10)

    try:
        model.load_state_dict(torch.load('data/pi_deeponet_ansatz.pth', map_location='cpu'))
        print("Model loaded successfully.")
    except FileNotFoundError:
        print("Error: .pth file not found. Check your path.")
        exit()

    plot_stress_test(model)
    plot_skin_friction(model)