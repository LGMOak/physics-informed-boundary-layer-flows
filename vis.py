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
    plt.savefig('figures/bestpi_loss_history.png', dpi=300)
    plt.close()


def plot_velocity_profiles(model):
    """Plots velocity profiles split into two categories: Extremes and Wedges."""
    plt.figure(figsize=(14, 6))

    # --- Subplot 1: Extreme Flow Regimes ---
    plt.subplot(1, 2, 1)
    extreme_betas = [-0.15, 0.0, 1.0, 4/3]
    extreme_data = generate_fs_data(extreme_betas)
    extreme_colors = ['red', 'green', 'blue', 'black']
    extreme_labels = ['Separation ($\\beta=-0.15$)', 'Blasius ($\\beta=0.0$)', 'Stagnation ($\\beta=1.0$)',
                      'Backwards ($\\beta=1.333$)']
    print_labels_ext = ['Separation (beta=-0.15)', 'Blasius (beta=0.0)', 'Stagnation (beta=1.0)',
                        'Convergent (beta=1.333)']

    for i, data in enumerate(extreme_data):
        beta_val = data['beta']
        eta_exact = data['eta']
        u_exact = data['u']

        b_tensor = torch.tensor([[beta_val]] * len(eta_exact), dtype=torch.float32)
        e_tensor = torch.tensor([[e] for e in eta_exact], dtype=torch.float32, requires_grad=True)

        f_pred = model(b_tensor, e_tensor)
        u_pred_tensor = torch.autograd.grad(f_pred, e_tensor, grad_outputs=torch.ones_like(f_pred))[0]
        u_pred = u_pred_tensor.detach().numpy().flatten()

        mse_error = np.mean((u_exact - u_pred) ** 2)
        print(f"  {print_labels_ext[i]:<28} | MSE: {mse_error:.4e}")

        plt.plot(eta_exact, u_exact, color=extreme_colors[i], linestyle='-', linewidth=2,
                 label=f'Exact: {extreme_labels[i]}')
        plt.plot(eta_exact, u_pred, color=extreme_colors[i], linestyle='--', linewidth=2,
                 label=f'Pred: {extreme_labels[i]}')

    plt.xlabel('$\\eta$')
    plt.ylabel("$u/U_e$")
    plt.title('Velocity Profiles: Extreme Regimes')
    plt.grid(True, ls="--")
    # Clean legend: only show exact lines to avoid clutter
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[::2], labels[::2], loc='lower right')

    # --- Subplot 2: Standard Wedge Flows ---
    plt.subplot(1, 2, 2)
    wedge_betas = [0.333, 0.5, 0.75]
    wedge_data = generate_fs_data(wedge_betas)
    wedge_colors = ['purple', 'orange', 'blue']
    print_labels_wed = ['30° Wedge (beta=0.333)', '45° Wedge (beta=0.5)', '67.5° Wedge (beta=0.75)']
    wedge_labels = ['30° Wedge ($\\beta=0.333$)', '45° Wedge ($\\beta=0.5$)', '67.5° Wedge ($\\beta=0.8$)']

    for i, data in enumerate(wedge_data):
        beta_val = data['beta']
        eta_exact = data['eta']
        u_exact = data['u']

        b_tensor = torch.tensor([[beta_val]] * len(eta_exact), dtype=torch.float32)
        e_tensor = torch.tensor([[e] for e in eta_exact], dtype=torch.float32, requires_grad=True)

        f_pred = model(b_tensor, e_tensor)
        u_pred_tensor = torch.autograd.grad(f_pred, e_tensor, grad_outputs=torch.ones_like(f_pred))[0]
        u_pred = u_pred_tensor.detach().numpy().flatten()

        mse_error = np.mean((u_exact - u_pred) ** 2)
        print(f"  {print_labels_wed[i]:<28} | MSE: {mse_error:.4e}")

        plt.plot(eta_exact, u_exact, color=wedge_colors[i], linestyle='-', linewidth=2,
                 label=f'Exact: {wedge_labels[i]}')
        plt.plot(eta_exact, u_pred, color=wedge_colors[i], linestyle='--', linewidth=2,
                 label=f'Pred: {wedge_labels[i]}')

    plt.xlabel('$\\eta$')
    plt.ylabel("$u/U_e$")
    plt.title('Velocity Profiles: Standard Wedges')
    plt.grid(True, ls="--")
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[::2], labels[::2], loc='lower right')

    plt.tight_layout()
    plt.savefig('figures/bestpi_velocity_profiles.png', dpi=300)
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
    plt.savefig('figures/bestpi_ntk_spectrum.png', dpi=300)
    plt.close()


def main():
    os.makedirs('figures', exist_ok=True)

    # 1. Initialize architecture and load weights
    model = DeepONet()
    model.load_state_dict(torch.load('data/pi_deeponet_best.pth', map_location='cpu', weights_only=True))

    # 2. Load the loss histories
    loss_total = np.load('data/bestpi_loss_history_total.npy')
    loss_pde = np.load('data/bestpi_loss_history_pde.npy')
    loss_bc = np.load('data/bestpi_loss_history_bc.npy')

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