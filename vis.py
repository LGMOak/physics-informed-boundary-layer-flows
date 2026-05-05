import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def plot_velocity_comparison(model_soft, model_exact):
    """
    Figure 1: Proves the Exact model fixes the spatial boundary layer
    where the soft-constrained model fails.
    """
    print("Generating Velocity Profile Comparison...")
    betas = [1.0, 0.0, -0.15]
    colors = ['blue', 'green', 'red']
    labels = ['Favourable ($\\beta=1.0$)', 'Blasius ($\\beta=0.0$)', 'Adverse ($\\beta=-0.15$)']

    eta_vals = np.linspace(0, 10, 100)
    tensor_eta = torch.tensor(eta_vals, dtype=torch.float32).view(-1, 1).requires_grad_(True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # 1. Generate Numerical Ground Truth
    gt_data = generate_fs_data(betas)

    for i, beta in enumerate(betas):
        color = colors[i]
        label = labels[i]

        # Plot Ground Truth (Solid Lines)
        eta_gt = gt_data[i]['eta']
        u_gt = gt_data[i]['u']
        axes[0].plot(eta_gt, u_gt, color=color, linestyle='-', linewidth=2, alpha=0.4)
        axes[1].plot(eta_gt, u_gt, color=color, linestyle='-', linewidth=2, alpha=0.4, label=f'Reference: {label}')

        # Prepare Tensor Input
        tensor_beta = torch.full((100, 1), beta, dtype=torch.float32)

        # Plot Soft Model (Dashed Lines)
        u_soft = model_soft(tensor_beta, tensor_eta)
        u_eta_soft = torch.autograd.grad(u_soft, tensor_eta, torch.ones_like(u_soft), create_graph=False)[0]
        axes[0].plot(eta_vals, u_eta_soft.detach().numpy(), color=color, linestyle='--', linewidth=2,
                     label=f'{label}')

        # Plot Exact Model (Dashed Lines)
        u_exact = model_exact(tensor_beta, tensor_eta)
        u_eta_exact = torch.autograd.grad(u_exact, tensor_eta, torch.ones_like(u_exact), create_graph=False)[0]
        axes[1].plot(eta_vals, u_eta_exact.detach().numpy(), color=color, linestyle='--', linewidth=2,
                     label=f'Exact: {label}')

    # Formatting Subplot 1 (Soft)
    axes[0].set_title('Soft-Constrained Baseline')
    axes[0].set_xlabel('$\\eta$ (Similarity Variable)')
    axes[0].set_ylabel("Velocity Ratio $f'(\\eta)$")
    axes[0].axhline(1.0, color='black', ls=':', alpha=0.5)
    axes[0].legend()
    axes[0].grid(True, ls='--')

    # Formatting Subplot 2 (Exact)
    axes[1].set_title('Exact Boundary Enforcement')
    axes[1].set_xlabel('$\\eta$ (Similarity Variable)')
    axes[1].axhline(1.0, color='black', ls=':', alpha=0.5)
    axes[1].legend()
    axes[1].grid(True, ls='--')

    plt.tight_layout()
    plt.savefig('figures/velocity_comparison.png', dpi=300)
    plt.close()

if __name__ == '__main__':

    # 1. Load the Soft-Constrained Model
    print("Loading models...")
    model_soft = DeepONet(ansatz='soft')
    try:
        model_soft.load_state_dict(torch.load('data/pi_deeponet_soft.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Warning: 'pi_deeponet_soft.pth' not found. Ensure you trained the soft model.")

    # 2. Load the Exact-Constrained Model
    model_exact = DeepONet(ansatz='exact')
    try:
        model_exact.load_state_dict(torch.load('data/pi_deeponet_exact.pth', map_location='cpu'))
    except FileNotFoundError:
        print("Warning: 'pi_deeponet_exact.pth' not found. Ensure you trained the exact model.")

    # 3. Generate the two critical figures
    plot_velocity_comparison(model_soft, model_exact)

    print("All visualizations complete. Check the 'figures' folder.")