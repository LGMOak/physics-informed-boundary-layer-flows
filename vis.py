import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from fs_deeponet import DeepONet
from fs_numerical import generate_fs_data


def plot_and_save_results(model, loss_history):
    os.makedirs('figures', exist_ok=True)

    # --- 1. Plot Loss History ---
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, label='Training Loss', color='blue')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Vanilla DeepONet Training Convergence')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.savefig('figures/loss_history.png', dpi=300, bbox_inches='tight')
    plt.close()

    # --- 2. Plot Velocity Profiles ---
    # Test on specific beta values
    test_betas = [-0.15, 0.0, 0.5, 1.0, 4/3]
    test_data = generate_fs_data(test_betas)

    plt.figure(figsize=(10, 6))
    colors = ['red', 'green', 'purple', 'blue', 'black', 'orange', 'yellow']
    labels = ['Separation ($\\beta=-0.15$)', 'Blasius ($\\beta=0.0$)',
               'Wedge ($\\beta=0.5$)', 'Stagnation ($\\beta=1.0$)',
              'Backwards ($\\beta=1.333$)']

    with torch.no_grad():
        for i, data in enumerate(test_data):
            beta_val = data['beta']
            eta_exact = data['eta']
            u_exact = data['u']

            # Format inputs
            b_tensor = torch.tensor([[beta_val]] * len(eta_exact), dtype=torch.float32)
            e_tensor = torch.tensor([[e] for e in eta_exact], dtype=torch.float32)

            # Predict
            u_pred = model(b_tensor, e_tensor).numpy().flatten()

            # Plot
            plt.plot(eta_exact, u_exact, label=f'Exact: {labels[i]}', color=colors[i], linestyle='-')
            plt.plot(eta_exact, u_pred, label=f'DeepONet: {labels[i]}', color=colors[i], linestyle='--', linewidth=2)

    plt.xlabel('$\\eta$ (Similarity Variable)')
    plt.ylabel("$u/U_e = f'(\\eta)$ (Dimensionless Velocity)")
    plt.title('Falkner-Skan Velocity Profiles: DeepONet vs Exact')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figures/velocity_profiles.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Plots saved to figures/ directory.")


if __name__ == '__main__':
    model = DeepONet()

    model.load_state_dict(torch.load('data/vanilla_deeponet.pth',
                                     map_location='cpu', weights_only=True))
    model.eval()

    loss_history = np.load('data/loss_history.npy')
    plot_and_save_results(model, loss_history)