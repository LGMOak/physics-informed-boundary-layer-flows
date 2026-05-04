import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def compute_separated_ntk(model, tensor_beta, tensor_eta):
    """Computes empirical NTK for Branch and Trunk independently."""
    model.eval()
    branch_params = list(model.branch.parameters())
    trunk_params = list(model.trunk.parameters())
    N = tensor_beta.shape[0]

    J_branch = []
    J_trunk = []

    for i in range(N):
        model.zero_grad()
        b_i = tensor_beta[i:i + 1]
        e_i = tensor_eta[i:i + 1]

        out = model(b_i, e_i)
        out.backward()

        grads_b = torch.cat([p.grad.view(-1) for p in branch_params if p.grad is not None])
        J_branch.append(grads_b.detach().cpu().numpy())

        grads_t = torch.cat([p.grad.view(-1) for p in trunk_params if p.grad is not None])
        J_trunk.append(grads_t.detach().cpu().numpy())

    J_branch = np.array(J_branch)
    J_trunk = np.array(J_trunk)

    K_branch = J_branch @ J_branch.T
    K_trunk = J_trunk @ J_trunk.T

    eig_branch = np.linalg.eigvalsh(K_branch)[::-1]
    eig_trunk = np.linalg.eigvalsh(K_trunk)[::-1]

    return eig_branch, eig_trunk


def plot_loss_history(loss_total, loss_pde, loss_bc):
    """Plots the convergence history of the three loss components."""
    plt.figure(figsize=(9, 6))
    plt.plot(loss_total, label='Total Loss', color='black', linewidth=2)
    plt.plot(loss_pde, label='PDE Loss', color='blue', linewidth=1.5)
    plt.plot(loss_bc, label='BC Loss (Weighted)', color='red', linewidth=1.5)

    plt.yscale('log')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('PI-DeepONet Convergence')
    plt.grid(True, which="both", ls="--", color='gray')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/pi_loss_history.png', dpi=300)
    plt.close()


def plot_velocity_profiles(model):
    """Plots a clean comparison of 3 distinct flow regimes."""
    plt.figure(figsize=(8, 6))

    # Pick exactly 3 representative beta values
    test_betas = [-0.15, 0.0, 1.0]
    data_list = generate_fs_data(test_betas)
    colors = ['red', 'green', 'blue']
    labels = ['Adverse (beta = -0.15)', 'Blasius (beta = 0.0)', 'Forward (beta = 1.0)']

    for i, data in enumerate(data_list):
        beta_val = data['beta']
        eta_exact = data['eta']
        u_exact = data['u']

        b_tensor = torch.tensor([[beta_val]] * len(eta_exact), dtype=torch.float32)
        e_tensor = torch.tensor([[e] for e in eta_exact], dtype=torch.float32, requires_grad=True)

        f_pred = model(b_tensor, e_tensor)
        u_pred_tensor = torch.autograd.grad(f_pred, e_tensor, grad_outputs=torch.ones_like(f_pred))[0]
        u_pred = u_pred_tensor.detach().numpy().flatten()

        # Plot Ground Truth
        plt.plot(eta_exact, u_exact, color=colors[i], linestyle='-', linewidth=2, label=f'Reference: {labels[i]}')
        # Plot Prediction
        plt.plot(eta_exact, u_pred, color=colors[i], linestyle='--', linewidth=2, label=f'PI-DeepONet: {labels[i]}')

    plt.xlabel('Similarity Variable (eta)')
    plt.ylabel('Velocity Ratio (u/U)')
    plt.title('Failure of Soft-Constrained PI-DeepONet')
    plt.grid(True, ls="--")

    # Clean, two-column legend
    plt.legend(ncol=2, loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.savefig('figures/pi_velocity_profiles.png', dpi=300)
    plt.close()


def plot_ntk_spectrum(model):
    """Calculates and plots the NTK eigenvalue spectrum for Branch and Trunk."""
    # Evaluate NTK on a small subset (100 points) to avoid memory errors
    sample_beta = torch.full((100, 1), 0.5, dtype=torch.float32)
    sample_eta = torch.linspace(0, 10, 100).view(-1, 1)

    eig_branch, eig_trunk = compute_separated_ntk(model, sample_beta, sample_eta)

    plt.figure(figsize=(6, 5))
    plt.semilogy(eig_branch, 'g.-', label='Branch NTK Spectrum', linewidth=1.5)
    plt.semilogy(eig_trunk, 'm.-', label='Trunk NTK Spectrum', linewidth=1.5)

    plt.xlabel('Index (i)')
    plt.ylabel('Eigenvalue $\lambda_i$')
    plt.title('Separated NTK Eigenspectrum ($\\beta=0.5$)')
    plt.grid(True, which="both", ls="--", color='gray')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/pi_ntk_spectrum.png', dpi=300)
    plt.close()


def main():
    os.makedirs('figures', exist_ok=True)

    # 1. Initialize architecture and load weights
    model = DeepONet()
    model.load_state_dict(torch.load('data/vanilla_pi_deeponet.pth', map_location='cpu', weights_only=True))

    # 2. Load the loss histories
    loss_total = np.load('data/pi_loss_history_total.npy')
    loss_pde = np.load('data/pi_loss_history_pde.npy')
    loss_bc = np.load('data/pi_loss_history_bc.npy')

    # 3. Generate Visualizations
    print("Generating loss history...")
    plot_loss_history(loss_total, loss_pde, loss_bc)

    print("Generating velocity profiles...")
    plot_velocity_profiles(model)

    print("Generating NTK eigenspectrum...")
    plot_ntk_spectrum(model)

    print("All plots saved to the 'figures/' directory.")


if __name__ == '__main__':
    main()